#define Version "0.2.0"
[Setup]
AppId={{E2B76758-54E4-4B66-A315-A8D20D8F5CA8}
AppName=WHISPRA
AppVersion={#Version}
AppPublisher=Muriciod
AppPublisherURL=https://github.com/Muriciod/WHISPRA
AppSupportURL=https://github.com/Muriciod/WHISPRA/issues
DefaultDirName={localappdata}\Programs\WHISPRA
DefaultGroupName=WHISPRA
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir=..\dist
OutputBaseFilename=WHISPRA-Setup-{#Version}-win64
SetupIconFile=..\assets\whispra.ico
UninstallDisplayIcon={app}\WHISPRA.exe
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes

[Languages]
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Crear acceso directo en el escritorio"

[Files]
Source: "..\dist\WHISPRA.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\THIRD_PARTY_NOTICES.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\licenses\*.txt"; DestDir: "{app}\licenses"; Flags: ignoreversion
Source: "provision.ps1"; Flags: dontcopy
Source: "..\requirements.txt"; Flags: dontcopy

[Icons]
Name: "{autoprograms}\WHISPRA"; Filename: "{app}\WHISPRA.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\WHISPRA"; Filename: "{app}\WHISPRA.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\WHISPRA.exe"; Description: "Abrir WHISPRA"; Flags: nowait postinstall skipifsilent

[Code]
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Params: String;
  ResultCode: Integer;
begin
  Result := '';
  ExtractTemporaryFile('provision.ps1');
  ExtractTemporaryFile('requirements.txt');
  Params := '-NoProfile -ExecutionPolicy Bypass -File "' +
    ExpandConstant('{tmp}\provision.ps1') + '" -Runtime "' +
    ExpandConstant('{localappdata}\WHISPRA') + '" -Requirements "' +
    ExpandConstant('{tmp}\requirements.txt') + '"';
  WizardForm.PreparingLabel.Caption :=
    'Preparando dependencias. Se abrirá una ventana que muestra el progreso. Puede tardar varios minutos.';
  if not Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
    Params, '', SW_SHOW, ewWaitUntilTerminated, ResultCode) then
    Result := 'No se pudo iniciar la preparación de WHISPRA.'
  else if ResultCode <> 0 then
    Result := 'No se completó la preparación. Consulta el registro en ' +
      ExpandConstant('{localappdata}\WHISPRA\install.log');
end;
