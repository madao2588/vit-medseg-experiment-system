param(
  [string]$Python = "",
  [ValidateSet("cu126", "cu128", "cu130")]
  [string]$CudaWheel = "cu126",
  [switch]$Install
)

$ErrorActionPreference = "Stop"

$experimentRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$workspaceRoot = Resolve-Path (Join-Path $experimentRoot "..\..")
$defaultPython = Join-Path $workspaceRoot "work\venvs\transunet\Scripts\python.exe"

if ([string]::IsNullOrWhiteSpace($Python)) {
  if (Test-Path -LiteralPath $defaultPython) {
    $Python = $defaultPython
  } else {
    $Python = "python"
  }
}

$indexUrl = "https://download.pytorch.org/whl/$CudaWheel"
$installArgs = @("-m", "pip", "install", "--upgrade", "--force-reinstall", "torch", "torchvision", "torchaudio", "--index-url", $indexUrl)
$checkScript = Join-Path $experimentRoot "scripts\check_cuda.py"

Write-Host "CUDA profile: $CudaWheel"
Write-Host "Python: $Python"
Write-Host "PyTorch index: $indexUrl"
Write-Host ""

if ($Install) {
  Write-Host "Installing CUDA-enabled PyTorch wheels..."
  & $Python @installArgs
} else {
  Write-Host "Dry run only. Add -Install to install CUDA-enabled PyTorch wheels."
  Write-Host "Command:"
  Write-Host "$Python $($installArgs -join ' ')"
}

Write-Host ""
Write-Host "CUDA readiness check:"
& $Python $checkScript --json
