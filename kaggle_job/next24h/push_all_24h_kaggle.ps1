param(
    [ValidateSet("k1", "k2", "k3", "k4", "all")]
    [string]$Job = "all",
    [switch]$Execute
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$JobsMap = [ordered]@{
    k1 = Join-Path $PSScriptRoot "k1_track1_v6_enriched_25ch"
    k2 = Join-Path $PSScriptRoot "k2_track2_v2_hf_backbones_fold0"
    k3 = Join-Path $PSScriptRoot "k3_track2_v2_ablation_dudes_fold0"
    k4 = Join-Path $PSScriptRoot "k4_track2_12fold_e1_fold_worker"
}

$Selected = if ($Job -eq "all") { @($JobsMap.Keys) } else { @($Job) }

Write-Output "WildfireFrontDynamics Next-24h Kaggle Launcher (RepoRoot: $RepoRoot)"
if (-not $Execute) {
    Write-Output "DRY RUN (pass -Execute to actually call 'kaggle kernels push'):"
}

foreach ($Key in $Selected) {
    $Dir = $JobsMap[$Key]
    if (-not (Test-Path (Join-Path $Dir "kernel-metadata.json"))) {
        throw "Missing kernel-metadata.json in $Dir"
    }
    if (-not $Execute) {
        Write-Output "  Push-Location '$Dir'; kaggle kernels push -p .; Pop-Location"
    } else {
        Write-Output "Launching Kaggle kernel [$Key] from $Dir ..."
        Push-Location $Dir
        try {
            kaggle kernels push -p .
            if ($LASTEXITCODE -ne 0) {
                throw "kaggle kernels push failed for $Key with exit code $LASTEXITCODE"
            }
        } finally {
            Pop-Location
        }
    }
}
