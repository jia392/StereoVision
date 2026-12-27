# Prepare dependencies and frontend output for a local Windows installation.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
if (-not (Test-Path '.venv/Scripts/python.exe')) {
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.12 (64 bit), including the py launcher.' }
}
# OpenCV wheels share the cv2 namespace; remove conflicting base wheels first.
& ./.venv/Scripts/python.exe -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python-headless
& ./.venv/Scripts/python.exe -m pip install -r backend/requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed.' }
# Restore the locked Node dependency versions, then generate browser-ready production assets.
Push-Location frontend
try {
    npm ci --no-audit --no-fund
    if ($LASTEXITCODE -ne 0) { throw 'Node dependency installation failed.' }
    npm run build
    if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
} finally { Pop-Location }
Write-Host 'Ready. Run scripts/start.ps1.'
