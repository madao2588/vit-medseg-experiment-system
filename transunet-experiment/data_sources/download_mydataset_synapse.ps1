param(
    [string]$OutputRoot = "data/MyDataset/raw",
    [string]$SynapseExe = ""
)

$ErrorActionPreference = 'Stop'

if (-not $SynapseExe) {
    $candidate = Join-Path $PSScriptRoot "..\..\..\work\venvs\transunet\Scripts\synapse.exe"
    $resolvedCandidate = Resolve-Path $candidate -ErrorAction SilentlyContinue
    if ($resolvedCandidate) {
        $SynapseExe = $resolvedCandidate.Path
    } else {
        $SynapseExe = "synapse"
    }
}

Write-Host "Using Synapse CLI: $SynapseExe"
Write-Host "Output root: $OutputRoot"

New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null

if ($env:SYNAPSE_AUTH_TOKEN) {
    if ($env:SYNAPSE_USERNAME) {
        & $SynapseExe login -u $env:SYNAPSE_USERNAME -p $env:SYNAPSE_AUTH_TOKEN
    } else {
        & $SynapseExe login -p $env:SYNAPSE_AUTH_TOKEN
    }
} else {
    Write-Host "No SYNAPSE_AUTH_TOKEN env var found. If you are not already logged in, the next command may prompt for a Synapse token."
}

& $SynapseExe get -r syn10285054 --downloadLocation (Join-Path $OutputRoot "averaged-training-images")
& $SynapseExe get -r syn10285076 --downloadLocation (Join-Path $OutputRoot "averaged-training-labels")
& $SynapseExe get -r syn10284975 --downloadLocation (Join-Path $OutputRoot "averaged-testing-images")

Write-Host "Downloaded MyDataset raw folders under $OutputRoot"
