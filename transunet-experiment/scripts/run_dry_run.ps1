$ErrorActionPreference = "Stop"
$python = if ($env:PYTHON_EXE) { $env:PYTHON_EXE } else { "python" }
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
Push-Location $root
try {
  & $python train.py --dry_run --dataset MyDataset
  & $python test.py --dry_run --dataset MyDataset
  & $python scripts/create_demo_dataset.py --root work/demo_data/MyDataset --train-cases 2 --val-cases 1 --slices-per-case 2 --image-size 32
  & $python scripts/inspect_dataset.py --root work/demo_data/MyDataset --list-dir work/demo_data/MyDataset/lists
} finally {
  Pop-Location
}
