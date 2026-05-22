param(
    [Parameter(Position = 0)]
    [string[]]$File = @(),
    [string]$FilesFile = "",
    [switch]$Setup,
    [string]$Python = "",
    [string]$Language = "ja",
    [string]$Device = "cpu",
    [string]$ComputeType = "int8",
    [string]$Model = "large-v3",
    [string]$OutputDir = "",
    [switch]$WhisperX,
    [switch]$Diarize,
    [int]$MinSpeakers = 0,
    [int]$MaxSpeakers = 0,
    [switch]$WordTimestamps,
    [switch]$Force,
    [switch]$StopOnError,
    [switch]$SeparateVocals,
    [string]$DemucsModel = "htdemucs_ft",
    [string]$DemucsDevice = "auto",
    [int]$DemucsShifts = 1,
    [int]$DemucsSegment = 0
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $Root ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$ScriptPath = Join-Path $Root "transcribe_audio.py"
$RequirementsPath = Join-Path $Root "requirements.txt"

function Find-BasePython {
    if ($Python) {
        if (Test-Path -LiteralPath $Python) {
            return (Resolve-Path -LiteralPath $Python).Path
        }
        $command = Get-Command $Python -ErrorAction SilentlyContinue
        if ($command) {
            return $command.Source
        }
        throw "Python was not found: $Python"
    }

    $candidates = @("python", "py")

    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
        $command = Get-Command $candidate -ErrorAction SilentlyContinue
        if ($command) {
            return $command.Source
        }
    }

    throw "Python was not found. Install Python 3.10+ or pass -Python C:\path\to\python.exe"
}

if (!(Test-Path -LiteralPath $VenvPython)) {
    $BasePython = Find-BasePython
    Write-Host "Creating venv: $VenvDir"
    & $BasePython -m venv $VenvDir
}

if (
    $Setup -or
    !(Test-Path -LiteralPath (Join-Path $VenvDir "Lib\site-packages\faster_whisper")) -or
    !(Test-Path -LiteralPath (Join-Path $VenvDir "Lib\site-packages\demucs"))
) {
    Write-Host "Installing dependencies..."
    & $VenvPython -m ensurepip --upgrade
    & $VenvPython -m pip install -U pip
    & $VenvPython -m pip install -U -r $RequirementsPath
}

if (!$OutputDir) {
    $OutputDir = Join-Path $Root "outputs"
}

$PythonArgs = @(
    $ScriptPath,
    "--output-dir", $OutputDir,
    "--model", $Model,
    "--device", $Device,
    "--compute-type", $ComputeType
)

if ($Language) {
    $PythonArgs += @("--language", $Language)
}
if ($FilesFile) {
    $PythonArgs += @("--files-file", $FilesFile)
}
if ($WhisperX) {
    $PythonArgs += "--whisperx"
}
if ($Diarize) {
    $PythonArgs += "--diarize"
}
if ($MinSpeakers -gt 0) {
    $PythonArgs += @("--min-speakers", "$MinSpeakers")
}
if ($MaxSpeakers -gt 0) {
    $PythonArgs += @("--max-speakers", "$MaxSpeakers")
}
if ($WordTimestamps) {
    $PythonArgs += "--word-timestamps"
}
if ($Force) {
    $PythonArgs += "--force"
}
if ($StopOnError) {
    $PythonArgs += "--stop-on-error"
}
if ($SeparateVocals) {
    $PythonArgs += "--separate-vocals"
    $PythonArgs += @("--demucs-model", $DemucsModel)
    $PythonArgs += @("--demucs-device", $DemucsDevice)
    $PythonArgs += @("--demucs-shifts", "$DemucsShifts")
    if ($DemucsSegment -gt 0) {
        $PythonArgs += @("--demucs-segment", "$DemucsSegment")
    }
}
foreach ($item in $File) {
    if ($item) {
        $PythonArgs += $item
    }
}

& $VenvPython @PythonArgs
exit $LASTEXITCODE
