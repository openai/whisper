$ErrorActionPreference = 'Stop'
$runtime = Join-Path $env:LOCALAPPDATA 'WHISPRA'
$venv = Join-Path $runtime '.venv'
New-Item -ItemType Directory -Force $runtime | Out-Null
if (!(Test-Path "$venv\Scripts\python.exe")) { python -m venv $venv }
$python = "$venv\Scripts\python.exe"
& $python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE) { throw 'PyTorch installation failed' }
& $python -m pip install -r (Join-Path $PSScriptRoot '..\requirements.txt')
if ($LASTEXITCODE) { throw 'WHISPRA dependencies failed' }
$ffmpeg = Get-Command ffmpeg -ErrorAction Stop
$ffmpeg.Source | Split-Path | Set-Content -Encoding utf8 "$runtime\ffmpeg-path.txt"
& $python -m pip check
