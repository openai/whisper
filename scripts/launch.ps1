$runtime = Join-Path $env:LOCALAPPDATA 'WHISPRA'
$python = Join-Path $runtime '.venv\Scripts\pythonw.exe'
if (!(Test-Path $python)) { throw 'Run scripts/setup.ps1 first' }
$app = Join-Path $PSScriptRoot '..\app\ui\main.pyw'
Start-Process -FilePath $python -ArgumentList ('"' + (Resolve-Path $app).Path + '"')
