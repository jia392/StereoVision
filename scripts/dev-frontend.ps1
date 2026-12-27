# Run the Vite development server; API and WebSocket traffic is proxied to Python.
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path (Split-Path $PSScriptRoot -Parent) 'frontend')
npm run dev
