<#
.SYNOPSIS
    1-Click downloader for SBi-FAGAT model checkpoints & processed datasets from GitHub Releases.
.DESCRIPTION
    Because GitHub blocks Git pushes over 100 MB per file (and CI forbids tracking .pt/.parquet),
    model weights (376-479 MB) and processed graph features are hosted on GitHub Releases.
    Run this script once after `git clone` on a teammate's / demo laptop.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\download_demo_assets.ps1
    powershell -ExecutionPolicy Bypass -File scripts\download_demo_assets.ps1 -All
    powershell -ExecutionPolicy Bypass -File scripts\download_demo_assets.ps1 -IncludeEN -IncludeTrainDatasets
#>
[CmdletBinding()]
param(
    [switch]$IncludeEN,
    [switch]$IncludeTrainDatasets,
    [switch]$All,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
if ($All) {
    $IncludeEN = $true
    $IncludeTrainDatasets = $true
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$TmpDir = Join-Path $RepoRoot ".tmp_release_downloads"
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

function Get-ReleaseZip {
    param(
        [string]$Url,
        [string]$ZipName,
        [string]$DestDir
    )
    $ZipPath = Join-Path $TmpDir $ZipName
    Write-Host "[DOWNLOAD] $ZipName <- $Url" -ForegroundColor Cyan
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -L --fail --retry 3 --retry-delay 3 --progress-bar -o $ZipPath $Url
        if ($LASTEXITCODE -ne 0) {
            throw "curl.exe failed with exit code $LASTEXITCODE for $Url"
        }
    } else {
        Invoke-WebRequest -Uri $Url -OutFile $ZipPath -UseBasicParsing
    }
    Write-Host "[EXTRACT ] $ZipName -> $DestDir" -ForegroundColor Green
    New-Item -ItemType Directory -Force -Path $DestDir | Out-Null
    Expand-Archive -Path $ZipPath -DestinationPath $DestDir -Force
    Remove-Item -Path $ZipPath -Force -ErrorAction SilentlyContinue
}

# 1. Core VN weights + 10 real VN Test cascades (700.4 MB)
$VnSentinel = Join-Path $RepoRoot "checkpoints\dual_ce_vn\dual_head_weights.pt"
$VnFeat = Join-Path $RepoRoot "data\processed\vn\nlp_features.pt"
if ($Force -or -not (Test-Path $VnSentinel) -or -not (Test-Path $VnFeat)) {
    Get-ReleaseZip `
        -Url "https://github.com/hieu-kiien/gnn-nlp-propagation/releases/download/demo-v1-defense/sbifagat_demo_vn.zip" `
        -ZipName "sbifagat_demo_vn.zip" `
        -DestDir $RepoRoot
} else {
    Write-Host "[SKIP    ] VN demo weights & data already present (pass -Force to overwrite)." -ForegroundColor DarkGray
}

# 2. Tier-2 V2 en_debate parquets (5.0 MB)
$EnDebateSentinel = Join-Path $RepoRoot "data\processed\en_debate\nodes.parquet"
if ($Force -or -not (Test-Path $EnDebateSentinel)) {
    Get-ReleaseZip `
        -Url "https://github.com/hieu-kiien/gnn-nlp-propagation/releases/download/v2-train-datasets/en_debate_parquets.zip" `
        -ZipName "en_debate_parquets.zip" `
        -DestDir $RepoRoot
} else {
    Write-Host "[SKIP    ] en_debate parquets already present." -ForegroundColor DarkGray
}

# 3. Optional EN PHEME weights + data (859.2 MB) — needed for Guardian / HN / VnExpress EN live scoring
if ($IncludeEN) {
    $EnSentinel = Join-Path $RepoRoot "checkpoints\dual_ce_pheme\dual_head_weights.pt"
    if ($Force -or -not (Test-Path $EnSentinel)) {
        Get-ReleaseZip `
            -Url "https://github.com/hieu-kiien/gnn-nlp-propagation/releases/download/demo-v1-defense/sbifagat_demo_en.zip" `
            -ZipName "sbifagat_demo_en.zip" `
            -DestDir $RepoRoot
    } else {
        Write-Host "[SKIP    ] EN PHEME weights & data already present." -ForegroundColor DarkGray
    }
}

# 4. Optional V2 6k VN + 1.5k EN training datasets + human audit splits (2.3 MB)
if ($IncludeTrainDatasets) {
    $TrainOut = Join-Path $RepoRoot "data\interim\v2_release"
    $TrainSentinel = Join-Path $TrainOut "vn_v2_frontier_teacher_train_6k.json"
    if ($Force -or -not (Test-Path $TrainSentinel)) {
        Get-ReleaseZip `
            -Url "https://github.com/hieu-kiien/gnn-nlp-propagation/releases/download/v2-train-datasets/v2_train_datasets.zip" `
            -ZipName "v2_train_datasets.zip" `
            -DestDir $TrainOut
    } else {
        Write-Host "[SKIP    ] V2 training datasets already present." -ForegroundColor DarkGray
    }
}

Remove-Item -Path $TmpDir -Recurse -Force -ErrorAction SilentlyContinue

Write-Host "`n=== ASSET VERIFICATION ===" -ForegroundColor Yellow
$Checks = @(
    "checkpoints\best_sbifagat_vn.pt",
    "checkpoints\best_sbifagat_vn_unc.pt",
    "checkpoints\dual_ce_vn\dual_head_weights.pt",
    "data\processed\vn\nodes.parquet",
    "data\processed\vn\edges.parquet",
    "data\processed\vn\nlp_features.pt",
    "data\processed\en_debate\nodes.parquet"
)
if ($IncludeEN) {
    $Checks += @(
        "checkpoints\best_sbifagat_pheme.pt",
        "checkpoints\dual_ce_pheme\dual_head_weights.pt",
        "data\processed\pheme\nlp_features.pt"
    )
}
if ($IncludeTrainDatasets) {
    $Checks += "data\interim\v2_release\vn_v2_frontier_teacher_train_6k.json"
}

$Missing = 0
foreach ($RelPath in $Checks) {
    $FullPath = Join-Path $RepoRoot $RelPath
    if (Test-Path $FullPath) {
        Write-Host ("  [OK]      " + $RelPath) -ForegroundColor Green
    } else {
        Write-Host ("  [MISSING] " + $RelPath) -ForegroundColor Red
        $Missing++
    }
}

if ($Missing -gt 0) {
    throw "$Missing required file(s) missing after download."
}
Write-Host "`nSan sang khoi dong Demo Web: powershell -ExecutionPolicy Bypass -File scripts\launch_demo_gpu.ps1" -ForegroundColor Cyan
