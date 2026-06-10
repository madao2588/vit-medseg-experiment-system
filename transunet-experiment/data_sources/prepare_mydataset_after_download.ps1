param(
    [string]$RawRoot = "data/MyDataset/raw",
    [string]$OutputRoot = "data/MyDataset",
    [switch]$Convert
)

$ErrorActionPreference = 'Stop'

$projectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$pythonCandidate = Join-Path $PSScriptRoot "..\..\..\work\venvs\transunet\Scripts\python.exe"
$resolvedPython = Resolve-Path $pythonCandidate -ErrorAction SilentlyContinue
if ($resolvedPython) {
    $PythonExe = $resolvedPython.Path
} else {
    $PythonExe = "python"
}

$imageDir = Join-Path $RawRoot "averaged-training-images"
$labelDir = Join-Path $RawRoot "averaged-training-labels"
$testImageDir = Join-Path $RawRoot "averaged-testing-images"

$argsList = @(
    "scripts/prepare_dataset_from_nifti.py",
    "--image-dir", $imageDir,
    "--label-dir", $labelDir,
    "--test-image-dir", $testImageDir,
    "--out-root", $OutputRoot,
    "--train-cases", "66",
    "--seed", "2026",
    "--normalization", "max",
    "--json"
)

if (-not $Convert) {
    $argsList += "--dry-run"
    Write-Host "Running MyDataset dry-run pairing/split check..."
} else {
    Write-Host "Converting MyDataset NIfTI files to TransUNet npz/h5 format..."
}

Push-Location $projectRoot
try {
    & $PythonExe @argsList
    if ($Convert) {
        & $PythonExe "scripts/inspect_dataset.py" --root $OutputRoot --list-dir (Join-Path $OutputRoot "lists") --json
    }
} finally {
    Pop-Location
}
