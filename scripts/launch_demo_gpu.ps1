$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$VenvPython = "D:\sbifagat_cuda_venv\Scripts\python.exe"
if (Test-Path $VenvPython) {
    $PyExe = $VenvPython
} else {
    $PyCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $PyCmd) {
        Write-Error "Khong tim thay Python (ca $VenvPython lan python trong PATH)."
        exit 1
    }
    $PyExe = $PyCmd.Source
}

$env:PYTHONIOENCODING = "utf-8"
$Url = "http://127.0.0.1:8765/"
Write-Host "[SBi-FAGAT Demo] Dang khoi dong bang: $PyExe" -ForegroundColor Cyan
Write-Host "[SBi-FAGAT Demo] Dia chi cuc bo: $Url" -ForegroundColor Green

& $PyExe -m scripts.demo_web_app --host 127.0.0.1 --port 8765
