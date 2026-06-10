$ErrorActionPreference = "Stop"

$root = Resolve-Path (Join-Path $PSScriptRoot "..")
$thirdParty = Join-Path $root "third_party"
$repo = Join-Path $thirdParty "TransUNet"

New-Item -ItemType Directory -Force -Path $thirdParty | Out-Null

if (Test-Path -LiteralPath $repo) {
  Write-Host "TransUNet already exists: $repo"
} else {
  git clone --depth 1 https://github.com/Beckschen/TransUNet $repo
}

Write-Host "Next step: copy or link upstream networks/, trainer.py, and test.py into this experiment directory as needed."
