# Audio Transcribe

Local tool for extracting speech audio from media files and generating transcripts.

It does not download from YouTube. Give it local video/audio files such as `.mp4`, `.webm`, `.m4a`, `.wav`, or `.mp3`.

## Features

- Extracts and normalizes audio with FFmpeg
- Optionally separates vocals from BGM with Demucs
- Transcribes with faster-whisper
- Optionally runs WhisperX alignment / diarization
- Supports batch processing from a file list

## Requirements

- Windows PowerShell
- Python 3.10+
- FFmpeg / ffprobe on PATH
- NVIDIA GPU is optional

## Setup

```powershell
cd C:\path\to\audio-transcribe
.\run.ps1 -Setup -File ".\sample.mp4" -SeparateVocals
```

`-Setup` creates `.venv` and installs:

- `faster-whisper`
- `whisperx`
- `demucs`

## Basic Usage

Transcribe a local file:

```powershell
.\run.ps1 -File ".\sample.mp4"
```

Use BGM reduction / vocal separation:

```powershell
.\run.ps1 -File ".\sample.mp4" -SeparateVocals
```

Quality-oriented BGM reduction:

```powershell
.\run.ps1 -File ".\sample.mp4" -SeparateVocals -DemucsModel htdemucs_ft -DemucsShifts 2
```

CPU-friendly test:

```powershell
.\run.ps1 -File ".\sample.mp4" -SeparateVocals -DemucsDevice cpu -Device cpu -ComputeType int8 -Model small
```

CUDA example:

```powershell
.\run.ps1 -File ".\sample.mp4" -SeparateVocals -DemucsDevice cuda -Device cuda -ComputeType float16 -Model medium
```

If CUDA memory runs out:

```powershell
.\run.ps1 -File ".\sample.mp4" -SeparateVocals -DemucsDevice cuda -DemucsSegment 8 -Device cuda -ComputeType float16
```

## Batch Usage

Create `files.txt` with one file path per line:

```text
C:\path\to\sample1.mp4
C:\path\to\sample2.m4a
```

Run:

```powershell
.\run.ps1 -FilesFile .\files.txt -SeparateVocals
```

## Outputs

Outputs are written to `outputs`.

```text
outputs\
  sample\
    speech_16k_mono.wav
    transcript.txt
    transcript.srt
    transcript.vtt
    transcript.json
    demucs\
      htdemucs_ft\
        sample\
          vocals.wav
          no_vocals.wav
```

## Direct Python Usage

```powershell
.\.venv\Scripts\python.exe .\transcribe_audio.py ".\sample.mp4" --language ja --device cpu --compute-type int8 --separate-vocals
```

## Notes

- FFmpeg extraction alone does not remove BGM. Use `-SeparateVocals` for BGM-heavy media.
- Demucs can reduce BGM, but it cannot perfectly recover speech when voice and music overlap strongly.
- CUDA requires a CUDA-enabled PyTorch install. If you see `Torch not compiled with CUDA enabled`, use CPU options or reinstall PyTorch with a CUDA wheel.
