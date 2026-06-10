param(
    [string]$OutputRoot = "..\..\work\datasets\TransUNetDrive",
    [switch]$Extract
)

$ErrorActionPreference = "Stop"

$fileUrl = "https://drive.google.com/uc?id=1BvpY0g9mKkkhdHpAX1HqDw8iTJNbFuwq"
$archiveName = "project_TransUNet.zip"
$archivePath = Join-Path $OutputRoot $archiveName

New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null

if (-not (Test-Path -LiteralPath $archivePath)) {
    Write-Host "Downloading $archiveName via uvx gdown..."
    uvx gdown $fileUrl -O $archivePath
} else {
    Write-Host "Archive already exists: $archivePath"
}

if (-not $Extract) {
    Write-Host "Download stage complete. Add -Extract to prepare the TransUNet data layout."
    exit 0
}

$outputFull = [System.IO.Path]::GetFullPath($OutputRoot)
$tempRoot = Join-Path $OutputRoot "_extract_project_TransUNet"
$tempFull = [System.IO.Path]::GetFullPath($tempRoot)
if (-not $tempFull.StartsWith($outputFull, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to clean extraction path outside OutputRoot: $tempFull"
}

if (Test-Path -LiteralPath $tempRoot) {
    Remove-Item -LiteralPath $tempRoot -Recurse -Force
}

Expand-Archive -LiteralPath $archivePath -DestinationPath $tempRoot -Force

$sourceRoot = Join-Path $tempRoot "project_TransUNet"
$synapseRoot = Join-Path $sourceRoot "data\Synapse"
$listsRoot = Join-Path $sourceRoot "TransUNet\lists\lists_Synapse"
$preparedRoot = Join-Path $OutputRoot "prepared"
$preparedLists = Join-Path $preparedRoot "lists"

if (-not (Test-Path -LiteralPath $synapseRoot)) {
    throw "Cannot find expected data folder: $synapseRoot"
}
if (-not (Test-Path -LiteralPath $listsRoot)) {
    throw "Cannot find expected lists folder: $listsRoot"
}

New-Item -ItemType Directory -Force -Path $preparedRoot | Out-Null
New-Item -ItemType Directory -Force -Path $preparedLists | Out-Null

Copy-Item -LiteralPath (Join-Path $synapseRoot "train_npz") -Destination $preparedRoot -Recurse -Force
Copy-Item -LiteralPath (Join-Path $synapseRoot "test_vol_h5") -Destination $preparedRoot -Recurse -Force
Copy-Item -Path (Join-Path $listsRoot "*") -Destination $preparedLists -Force

Write-Host "Prepared official TransUNet Synapse data at: $preparedRoot"
