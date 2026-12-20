param([string]$Python = "python")
$ErrorActionPreference = 'Stop'
$project = Split-Path $PSScriptRoot
$work = Join-Path $env:LOCALAPPDATA 'WHISPRA\build'
New-Item -ItemType Directory -Force -Path $work | Out-Null
Push-Location $project
try {
    & $Python -m PyInstaller --noconfirm --onefile --windowed --name WHISPRA --icon assets/whispra.ico --collect-data tkinterdnd2 --add-data 'assets:assets' --add-data 'app/engines/whisper_worker.py:app/engines' --workpath $work --specpath $project --distpath "$project\dist" app/ui/main.pyw
    if ($LASTEXITCODE) { throw 'Error al compilar WHISPRA' }
} finally {
    Pop-Location
}
