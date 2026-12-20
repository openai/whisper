[CmdletBinding()]
param(
    [string]$Runtime = (Join-Path $env:LOCALAPPDATA 'WHISPRA'),
    [string]$Requirements = (Join-Path $PSScriptRoot '..\requirements.txt'),
    [switch]$CpuOnly
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$env:PSModulePath = (Join-Path $PSHOME 'Modules') + ';' + $env:PSModulePath
New-Item -ItemType Directory -Force $Runtime | Out-Null
Start-Transcript -Path (Join-Path $Runtime 'install.log') -Append | Out-Null
$cache = Join-Path $Runtime 'install-cache'
New-Item -ItemType Directory -Force $cache | Out-Null

function Get-VerifiedArchive($Url, $Name, $Hash) {
    $path = Join-Path $cache $Name
    if (!(Test-Path $path) -or (Get-FileHash $path).Hash -ne $Hash) {
        Write-Host "Descargando $Name ..."
        Invoke-WebRequest -UseBasicParsing $Url -OutFile $path
    }
    if ((Get-FileHash $path).Hash -ne $Hash) { throw "Descarga incorrecta: $Name" }
    return $path
}

function Invoke-Checked($Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Error ejecutando $Executable ($LASTEXITCODE)" }
}

function Test-Python($Executable) {
    if (!(Test-Path $Executable)) { return $false }
    try {
        & $Executable -c "import sys,struct; assert sys.version_info[:2]==(3,11) and struct.calcsize('P')==8" 2>$null
        return $LASTEXITCODE -eq 0
    } catch { return $false }
}

function Test-Engine($Executable, $WantGpu) {
    $check = "import torch, whisper; assert torch.__version__.split('+')[0]=='2.10.0'; assert whisper.__version__=='20250625'"
    if ($WantGpu) { $check += "; assert torch.cuda.is_available(); assert (torch.ones(1,device='cuda')+1).item()==2" }
    try {
        & $Executable -c $check 2>$null | Out-Null
        return $LASTEXITCODE -eq 0
    } catch { return $false }
}

try {
    $venv = Join-Path $Runtime '.venv'
    $python = Join-Path $venv 'Scripts\python.exe'
    if (!(Test-Python $python)) {
        Write-Host 'Preparando Python privado...'
        $base = Join-Path $Runtime 'python\tools\python.exe'
        if (!(Test-Python $base)) {
            $package = Get-VerifiedArchive 'https://api.nuget.org/v3-flatcontainer/python/3.11.9/python.3.11.9.nupkg' 'python-3.11.9.zip' '9283876D58C017E0E846F95B490DA3BCA0FC0A6EE1134B2870677CFB7EEC3C67'
            Expand-Archive -LiteralPath $package -DestinationPath (Join-Path $Runtime 'python') -Force
        }
        Invoke-Checked $base @('-m','venv',$venv)
    }
    if (!(Test-Python $python)) { throw 'Python privado no disponible' }

    $ffmpegFolder = Join-Path $Runtime 'ffmpeg\ffmpeg-9.1-essentials_build\bin'
    $ffmpeg = Join-Path $ffmpegFolder 'ffmpeg.exe'
    if (!(Test-Path $ffmpeg)) {
        $zip = Get-VerifiedArchive 'https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-essentials_build.zip' 'ffmpeg-9.1.zip' 'B9BBBB3ACECE000CBEEC994F856649354E52C773807841E78908374B24D658FD'
        Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $Runtime 'ffmpeg') -Force
    }
    Invoke-Checked $ffmpeg @('-version')
    [IO.File]::WriteAllText((Join-Path $Runtime 'ffmpeg-path.txt'), $ffmpegFolder, [Text.UTF8Encoding]::new($false))

    $vcCheck = "import ctypes; ctypes.WinDLL('msvcp140.dll'); ctypes.WinDLL('vcruntime140_1.dll')"
    $hasVc = $false
    try {
        & $python -c $vcCheck 2>$null
        $hasVc = $LASTEXITCODE -eq 0
    } catch {}
    if (!$hasVc) {
        Write-Host 'Preparando Microsoft Visual C++ Runtime...'
        $vc = Join-Path $cache 'vc_redist.x64.exe'
        Invoke-WebRequest -UseBasicParsing 'https://aka.ms/vc14/vc_redist.x64.exe' -OutFile $vc
        $signature = Get-AuthenticodeSignature $vc
        if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'CN=Microsoft Corporation(,|$)') {
            throw 'Firma de Microsoft Visual C++ no válida'
        }
        $process = Start-Process $vc -ArgumentList '/install','/passive','/norestart' -Verb RunAs -Wait -PassThru
        if ($process.ExitCode -notin @(0,1638,3010)) { throw "Visual C++ falló ($($process.ExitCode))" }
        Invoke-Checked $python @('-c',$vcCheck)
    }
    $wantGpu = $false
    if (!$CpuOnly -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
        & nvidia-smi -L | Out-Null
        $wantGpu = $LASTEXITCODE -eq 0
    }
    if (!(Test-Engine $python $wantGpu)) {
        $variant = if ($wantGpu) { 'cu128' } else { 'cpu' }
        Write-Host "Instalando PyTorch ($variant). Puede tardar varios minutos..."
        Invoke-Checked $python @('-m','pip','install','--disable-pip-version-check','--upgrade',"torch==2.10.0+$variant",'--index-url',"https://download.pytorch.org/whl/$variant")
        Invoke-Checked $python @('-m','pip','install','--disable-pip-version-check','-r',$Requirements)
        if ($wantGpu -and !(Test-Engine $python $true)) {
            Write-Host 'CUDA no disponible en este equipo. Preparando CPU...'
            Invoke-Checked $python @('-m','pip','install','--disable-pip-version-check','--force-reinstall','--no-deps','torch==2.10.0+cpu','--index-url','https://download.pytorch.org/whl/cpu')
        }
    }
    if (!(Test-Engine $python $false)) { throw 'El motor no pasó la comprobación final' }
    Invoke-Checked $python @('-m','pip','check')
    Write-Host 'WHISPRA está listo.'
} catch {
    Write-Host $_.Exception.Message
    exit 1
} finally {
    Stop-Transcript | Out-Null
}
