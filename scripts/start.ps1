# Start the Python API, which also serves the existing frontend/dist build.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
if (-not (Test-Path '.venv/Scripts/python.exe')) { throw 'Run scripts/setup.ps1 first.' }
if (-not (Test-Path 'frontend/dist/index.html')) { throw 'Run npm run build in frontend first.' }
Write-Host 'Open http://127.0.0.1:8000 ; API docs: http://127.0.0.1:8000/docs ; Ctrl+C to stop.'
# Keep the service attached to this terminal so Ctrl+C requests a normal shutdown.
& ./.venv/Scripts/python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 5
