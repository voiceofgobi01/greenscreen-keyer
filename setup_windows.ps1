# Green-screen keyer: one-time setup on Windows 10/11 with an NVIDIA GPU.
# Run from this folder:  powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
# Installs (only if missing): Python 3.12 and FFmpeg via winget. Then makes the tool's own Python in .\env
# (torch with CUDA, numpy, scipy, OpenCV) and downloads Robust Video Matting (code + weights, GPL-3.0) into .\rvm.
# About 4 GB of downloads. Safe to run again: finished steps are skipped.

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

function Have($cmd) { return [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }
function RefreshPath {
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
}
function Step($t) { Write-Host ""; Write-Host "== $t" -ForegroundColor Cyan }

if (-not (Test-Path "$Root\SKILL.md") -or -not (Test-Path "$Root\gsfix.py")) {
    throw "Run this from the greenscreen-keyer folder (it must contain SKILL.md and gsfix.py)."
}

Step "1/6 NVIDIA driver"
if (Have "nvidia-smi") { nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader }
else { Write-Host "nvidia-smi not found. Install the latest GeForce driver (NVIDIA app), then run this again." -ForegroundColor Yellow }

Step "2/6 Python 3.12"
$PyExe = $null
if (Have "py") {
    try { $PyExe = (& py -3.12 -c "import sys; print(sys.executable)" 2>$null) } catch { $PyExe = $null }
}
if (-not $PyExe) {
    if (-not (Have "winget")) { throw "winget is missing. Install 'App Installer' from the Microsoft Store, then run this again." }
    winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
    RefreshPath
    $PyExe = (& py -3.12 -c "import sys; print(sys.executable)")
}
Write-Host "Python: $PyExe"

Step "3/6 FFmpeg"
if (-not (Have "ffmpeg")) {
    winget install -e --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements
    RefreshPath
}
if (Have "ffmpeg") { (& ffmpeg -version)[0] }
else { Write-Host "FFmpeg installed but not on PATH yet: close this window, open a new PowerShell and run setup again." -ForegroundColor Yellow }

Step "4/6 The tool's own Python (env) with torch for CUDA"
$VPy = "$Root\env\Scripts\python.exe"
if (-not (Test-Path $VPy)) { & $PyExe -m venv "$Root\env" }
& $VPy -m pip install --upgrade pip --quiet
$haveTorch = $false
try { & $VPy -c "import torch" 2>$null; $haveTorch = ($LASTEXITCODE -eq 0) } catch { $haveTorch = $false }
if (-not $haveTorch) {
    $installed = $false
    foreach ($cu in @("cu130", "cu128", "cu126")) {
        Write-Host "Trying the PyTorch $cu build..."
        & $VPy -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$cu"
        if ($LASTEXITCODE -eq 0) { $installed = $true; break }
    }
    if (-not $installed) { throw "Could not install torch with CUDA. Check the internet connection and run again." }
}
& $VPy -m pip install numpy scipy opencv-python-headless --quiet
& $VPy -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"

Step "5/6 Robust Video Matting (AI matte) code and weights"
if (-not (Test-Path "$Root\rvm\model")) {
    $zip = Join-Path $env:TEMP "rvm_master.zip"
    Invoke-WebRequest "https://github.com/PeterL1n/RobustVideoMatting/archive/refs/heads/master.zip" -OutFile $zip
    $tmp = Join-Path $env:TEMP "rvm_unzip"
    if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
    Expand-Archive $zip -DestinationPath $tmp
    Move-Item (Join-Path $tmp "RobustVideoMatting-master") "$Root\rvm"
    Remove-Item $zip -Force
}
$w = "$Root\rvm\weights\rvm_resnet50.pth"
if (-not (Test-Path $w) -or (Get-Item $w).Length -lt 50MB) {
    New-Item -ItemType Directory -Force "$Root\rvm\weights" | Out-Null
    Invoke-WebRequest "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_resnet50.pth" -OutFile $w
}
Write-Host ("Weights: {0:N0} MB" -f ((Get-Item $w).Length / 1MB))

Step "6/6 Doctor"
& $VPy "$Root\gsfix.py" doctor
Write-Host ""
Write-Host "Done. Open Claude and ask it to remove the green screen from a clip." -ForegroundColor Green
