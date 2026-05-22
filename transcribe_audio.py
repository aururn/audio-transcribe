#!/usr/bin/env python
"""Batch audio normalization and transcription."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path


class PipelineError(RuntimeError):
    """A recoverable per-file pipeline failure."""


def eprint(message: str) -> None:
    print(message, file=sys.stderr)


def local_python_executable(name: str) -> str | None:
    scripts_dir = Path(sys.executable).resolve().parent
    for suffix in (".exe", ".cmd", ".bat", ""):
        candidate = scripts_dir / f"{name}{suffix}"
        if candidate.exists():
            return str(candidate)
    return None


def run_command(command: list[str], *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    eprint("+ " + " ".join(command))
    try:
        return subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
    except subprocess.CalledProcessError as exc:
        if exc.stdout:
            eprint(exc.stdout.rstrip())
        if exc.stderr:
            eprint(exc.stderr.rstrip())
        raise PipelineError(f"Command failed with exit code {exc.returncode}") from exc


def require_binary(name: str, install_hint: str) -> str:
    path = shutil.which(name)
    if path:
        return path
    raise PipelineError(f"{name} was not found. {install_hint}")


def tool_or_module(tool_name: str, module_name: str, package_name: str | None = None) -> list[str]:
    executable = local_python_executable(tool_name) or shutil.which(tool_name)
    if executable:
        return [executable]

    try:
        __import__(module_name)
    except ImportError as exc:
        package = package_name or module_name.replace("_", "-")
        raise PipelineError(
            f"{tool_name} was not found. Install it with: "
            f"{sys.executable} -m pip install -U {package}"
        ) from exc

    return [sys.executable, "-m", module_name]



def safe_name(value: str, *, fallback: str = "audio", limit: int = 160) -> str:
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value)
    value = re.sub(r"\s+", " ", value).strip(" .")
    if not value:
        value = fallback
    return value[:limit].rstrip(" .") or fallback


def unique_dir(base_dir: Path, *, reuse: bool = False) -> Path:
    if reuse or not base_dir.exists():
        return base_dir
    for index in range(2, 10_000):
        candidate = base_dir.with_name(f"{base_dir.name}_{index:02d}")
        if not candidate.exists():
            return candidate
    raise PipelineError(f"Could not choose an output directory for {base_dir}")


def collect_files(args: argparse.Namespace) -> list[Path]:
    files: list[Path] = []
    for f in args.files:
        p = Path(f).expanduser().resolve()
        if not p.exists():
            raise PipelineError(f"File not found: {p}")
        files.append(p)
    for file_list in args.files_file:
        path = Path(file_list).expanduser()
        if not path.exists():
            raise PipelineError(f"File list not found: {path}")
        for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if line and not line.startswith("#"):
                p = Path(line).expanduser().resolve()
                if not p.exists():
                    raise PipelineError(f"File not found: {p}")
                files.append(p)

    deduped: list[Path] = []
    seen: set[Path] = set()
    for f in files:
        if f not in seen:
            deduped.append(f)
            seen.add(f)

    if not deduped:
        raise PipelineError("No input files were provided.")
    return deduped


def normalize_audio(
    source_audio: Path,
    output_wav: Path,
    *,
    channels: int,
    sample_rate: int,
    overwrite: bool,
) -> None:
    ffmpeg = require_binary(
        "ffmpeg",
        "Install FFmpeg and add it to PATH: https://ffmpeg.org/download.html",
    )
    command = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-y" if overwrite else "-n",
        "-i",
        str(source_audio),
        "-vn",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    run_command(command)


def resolve_demucs_device(demucs_device: str, whisper_device: str) -> str:
    if demucs_device != "auto":
        return demucs_device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def find_vocals_file(demucs_dir: Path) -> Path:
    candidates = sorted(
        demucs_dir.rglob("vocals.wav"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise PipelineError(f"Demucs vocals.wav was not found under: {demucs_dir}")
    return candidates[0].resolve()


def separate_vocals_with_demucs(
    source_audio: Path,
    run_dir: Path,
    args: argparse.Namespace,
    *,
    whisper_device: str,
) -> Path:
    demucs_dir = run_dir / "demucs"
    demucs_dir.mkdir(parents=True, exist_ok=True)
    demucs_device = resolve_demucs_device(args.demucs_device, whisper_device)
    command = tool_or_module("demucs", "demucs", package_name="demucs")
    command += [
        "--two-stems",
        "vocals",
        "-n",
        args.demucs_model,
        "-d",
        demucs_device,
        "--out",
        str(demucs_dir),
        "--shifts",
        str(args.demucs_shifts),
    ]
    if args.demucs_segment is not None:
        command += ["--segment", str(args.demucs_segment)]
    command.append(str(source_audio))
    run_command(command)
    return find_vocals_file(demucs_dir)


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "cuda" if shutil.which("nvidia-smi") else "cpu"


def default_compute_type(device: str) -> str:
    return "float16" if device == "cuda" else "int8"


def timestamp(seconds: float | None, *, decimal: str) -> str:
    if seconds is None:
        seconds = 0.0
    total_ms = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{decimal}{millis:03d}"


def segment_to_dict(segment: object) -> dict[str, object]:
    words = []
    for word in getattr(segment, "words", None) or []:
        words.append(
            {
                "start": getattr(word, "start", None),
                "end": getattr(word, "end", None),
                "word": getattr(word, "word", ""),
                "probability": getattr(word, "probability", None),
            }
        )

    return {
        "id": getattr(segment, "id", None),
        "start": getattr(segment, "start", None),
        "end": getattr(segment, "end", None),
        "text": getattr(segment, "text", "").strip(),
        "avg_logprob": getattr(segment, "avg_logprob", None),
        "no_speech_prob": getattr(segment, "no_speech_prob", None),
        "words": words,
    }


def write_transcript_files(
    output_stem: Path,
    segments: list[dict[str, object]],
    metadata: dict[str, object],
) -> None:
    text = "\n".join(str(segment["text"]).strip() for segment in segments if segment["text"]).strip()
    output_stem.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")

    srt_blocks = []
    for index, segment in enumerate(segments, start=1):
        srt_blocks.append(
            "\n".join(
                [
                    str(index),
                    f"{timestamp(segment['start'], decimal=',')} --> "
                    f"{timestamp(segment['end'], decimal=',')}",
                    str(segment["text"]).strip(),
                ]
            )
        )
    output_stem.with_suffix(".srt").write_text("\n\n".join(srt_blocks) + "\n", encoding="utf-8")

    vtt_blocks = ["WEBVTT", ""]
    for segment in segments:
        vtt_blocks.append(
            "\n".join(
                [
                    f"{timestamp(segment['start'], decimal='.')} --> "
                    f"{timestamp(segment['end'], decimal='.')}",
                    str(segment["text"]).strip(),
                ]
            )
        )
        vtt_blocks.append("")
    output_stem.with_suffix(".vtt").write_text("\n".join(vtt_blocks), encoding="utf-8")

    output_stem.with_suffix(".json").write_text(
        json.dumps({"metadata": metadata, "segments": segments}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def transcribe_with_faster_whisper(
    audio_wav: Path,
    source_audio: Path,
    output_stem: Path,
    args: argparse.Namespace,
    *,
    device: str,
    compute_type: str,
    vocal_audio: Path | None = None,
) -> None:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise PipelineError(
            "faster-whisper was not found. Install it with: "
            f"{sys.executable} -m pip install -U faster-whisper"
        ) from exc

    eprint(
        f"faster-whisper: model={args.model} device={device} "
        f"compute_type={compute_type} language={args.language or 'auto'}"
    )
    model = WhisperModel(args.model, device=device, compute_type=compute_type)
    segment_iter, info = model.transcribe(
        str(audio_wav),
        beam_size=args.beam_size,
        language=args.language,
        vad_filter=args.vad_filter,
        word_timestamps=args.word_timestamps,
    )
    segments = [segment_to_dict(segment) for segment in segment_iter]
    metadata = {
        "source_audio": str(source_audio),
        "speech_audio": str(audio_wav),
        "vocal_audio": None if vocal_audio is None else str(vocal_audio),
        "separate_vocals": bool(vocal_audio is not None),
        "demucs_model": args.demucs_model if vocal_audio is not None else None,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "device": device,
        "compute_type": compute_type,
        "language": getattr(info, "language", None),
        "language_probability": getattr(info, "language_probability", None),
        "duration": getattr(info, "duration", None),
        "duration_after_vad": getattr(info, "duration_after_vad", None),
    }
    write_transcript_files(output_stem, segments, metadata)


def find_whisperx_command() -> list[str]:
    executable = local_python_executable("whisperx") or shutil.which("whisperx")
    if executable:
        return [executable]
    try:
        __import__("whisperx")
    except ImportError as exc:
        raise PipelineError(
            "whisperx was not found. Install it with: "
            f"{sys.executable} -m pip install -U whisperx"
        ) from exc
    return [sys.executable, "-m", "whisperx"]


def run_whisperx(
    audio_wav: Path,
    whisperx_dir: Path,
    args: argparse.Namespace,
    *,
    device: str,
    compute_type: str,
) -> None:
    whisperx_dir.mkdir(parents=True, exist_ok=True)
    command = find_whisperx_command()
    command += [
        str(audio_wav),
        "--model",
        args.whisperx_model or args.model,
        "--device",
        device,
        "--compute_type",
        compute_type,
        "--batch_size",
        str(args.whisperx_batch_size),
        "--output_dir",
        str(whisperx_dir),
        "--output_format",
        "all",
    ]
    if args.language:
        command += ["--language", args.language]
    if args.highlight_words:
        command += ["--highlight_words", "True"]
    if args.diarize:
        command.append("--diarize")
        if args.hf_token:
            command += ["--hf_token", args.hf_token]
        if args.min_speakers is not None:
            command += ["--min_speakers", str(args.min_speakers)]
        if args.max_speakers is not None:
            command += ["--max_speakers", str(args.max_speakers)]
    run_command(command)


def process_file(args: argparse.Namespace, source_audio: Path, *, index: int, total: int) -> Path:
    print(f"[{index}/{total}] {source_audio}")
    output_root = Path(args.output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    run_name = safe_name(source_audio.stem)
    run_dir = unique_dir(output_root / run_name, reuse=args.force)
    run_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    compute_type = args.compute_type or default_compute_type(device)
    preprocess_input = source_audio
    vocal_audio: Path | None = None
    if args.separate_vocals:
        vocal_audio = separate_vocals_with_demucs(
            source_audio,
            run_dir,
            args,
            whisper_device=device,
        )
        preprocess_input = vocal_audio

    speech_wav = run_dir / "speech_16k_mono.wav"
    normalize_audio(
        preprocess_input,
        speech_wav,
        channels=args.channels,
        sample_rate=args.sample_rate,
        overwrite=args.force,
    )

    transcript_stem = run_dir / "transcript"
    transcribe_with_faster_whisper(
        speech_wav,
        source_audio,
        transcript_stem,
        args,
        device=device,
        compute_type=compute_type,
        vocal_audio=vocal_audio,
    )

    if args.whisperx or args.diarize:
        run_whisperx(
            speech_wav,
            run_dir / "whisperx",
            args,
            device=device,
            compute_type=compute_type,
        )

    print(f"Done: {run_dir}")
    return run_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Normalize audio and transcribe it in batch.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("files", nargs="*", help="Audio file paths")
    parser.add_argument(
        "--files-file",
        action="append",
        default=[],
        help="Text file containing one audio file path per line. Lines starting with # are skipped.",
    )
    parser.add_argument("--output-dir", default="outputs", help="Output directory")
    parser.add_argument("--sample-rate", type=int, default=16_000, help="Speech WAV sample rate")
    parser.add_argument("--channels", type=int, default=1, help="Speech WAV channel count")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output files")
    parser.add_argument("--stop-on-error", action="store_true", help="Stop the batch after first error")
    parser.add_argument(
        "--separate-vocals",
        action="store_true",
        help="Use Demucs to isolate vocals before transcription. Best for BGM-heavy audio.",
    )
    parser.add_argument(
        "--demucs-model",
        default="htdemucs_ft",
        help="Demucs model used when --separate-vocals is enabled. htdemucs_ft is slower but cleaner.",
    )
    parser.add_argument("--demucs-device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--demucs-shifts",
        type=int,
        default=1,
        help="Demucs shift averaging. Larger values can improve quality but are slower.",
    )
    parser.add_argument(
        "--demucs-segment",
        type=int,
        help="Demucs segment seconds. Lower this if CUDA memory runs out.",
    )

    parser.add_argument("--model", default="large-v3", help="faster-whisper model")
    parser.add_argument("--language", help="Language code, e.g. ja. Auto-detect when omitted.")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--compute-type", help="Examples: float16, int8_float16, int8")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument(
        "--vad-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use VAD filtering",
    )
    parser.add_argument("--word-timestamps", action="store_true", help="Save word timestamps to JSON")

    parser.add_argument("--whisperx", action="store_true", help="Also run WhisperX output")
    parser.add_argument("--whisperx-model", help="Use a different model for WhisperX")
    parser.add_argument("--whisperx-batch-size", type=int, default=8)
    parser.add_argument("--highlight-words", action="store_true", help="Highlight words in WhisperX SRT")
    parser.add_argument("--diarize", action="store_true", help="Run WhisperX speaker diarization")
    parser.add_argument(
        "--hf-token",
        default=os.environ.get("HF_TOKEN"),
        help="Hugging Face token for diarization. Defaults to HF_TOKEN.",
    )
    parser.add_argument("--min-speakers", type=int)
    parser.add_argument("--max-speakers", type=int)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        files = collect_files(args)
    except PipelineError as exc:
        raise SystemExit(str(exc)) from exc

    successes: list[Path] = []
    failures: list[tuple[str, str]] = []
    total = len(files)
    for index, source_audio in enumerate(files, start=1):
        try:
            successes.append(process_file(args, source_audio, index=index, total=total))
        except PipelineError as exc:
            eprint(f"Failed: {source_audio}")
            eprint(str(exc))
            failures.append((str(source_audio), str(exc)))
            if args.stop_on_error:
                break

    print("")
    print(f"Succeeded: {len(successes)}")
    for path in successes:
        print(f"  {path}")

    if failures:
        print(f"Failed: {len(failures)}")
        for path, reason in failures:
            print(f"  {path} :: {reason}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
