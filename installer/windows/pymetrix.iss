; PyMetrix's setup for Windows (pymetrix-setup-<version>.exe), built with Inno Setup 6 by
; .github/workflows/windows-installer.yml, which passes the defines below and pins Inno Setup and the Python it names.
;
; For people without Python: it installs, for this Windows account only and without administrator rights,
;   <folder>\python   a private, standalone CPython (python-build-standalone, downloaded at install time and checked
;                     against its SHA-256), which no other program sees: nothing is added to PATH or the registry's
;                     Python entries;
;   <folder>\env      a virtual environment made from it, holding pip install "pymetrix[all,qt]==<version>" (from PyPI,
;                     at install time, so the setup itself stays small);
;   shortcuts         in the Start menu (and on the desktop if asked) that start the app with the environment's
;                     pythonw.exe -m pymetrix_app (no console window);
; and an entry in Settings > Apps (HKCU) whose uninstaller removes the folder and the shortcuts.
; <folder> is %LOCALAPPDATA%\Programs\pymetrix unless changed on the first install.
;
; Running a newer setup over an older one upgrades in place: the same folder, Python kept if it is the version this
; setup names (else replaced, and the environment with it), then pip installs this setup's pymetrix version.
; The work is done in PrepareToInstall, before anything is registered, so a failure (no internet, a proxy, PyMetrix
; still open) shows the reason on the setup's own error page and leaves no half-installed entry in Apps.
;
; Add-ins: a page lists every first-party plugin published on PyPI with what it does, what it brings in and its size,
; all ticked on a first install, with a running list of the libraries the ticked ones add and the estimated download
; and disk space. pymetrix[qt] and the libraries of pymetrix[all] that are not plugins are always installed. Run again,
; the page shows the plugins installed in the environment (and ticks any published since the last setup); unticking
; one uninstalls it and the libraries only it needed. The data is worked out when the setup is built
; (installer/windows/plugins.py: plugins.inc, requirements-base.txt, constraints.txt in DataDir), so the page needs no
; network, and the setup installs exactly the versions measured (constraints.txt).
; Silently: /PLUGINS=all, /PLUGINS=none or /PLUGINS=pymetrix-finance,pymetrix-macro,... (the full set wanted);
; without it, the same choice the page would start from.
;
; Defines (iscc /D...): AppVersion (pymetrix's version on PyPI), PythonUrl, PythonSha256, PythonTag (the build, as
; 3.13.18+20261215: written beside the private Python so that a later setup knows whether to replace it), DataDir
; (plugins.py's output folder, relative to this file; "build" by default), PythonDownloadKB and PythonInstalledKB
; (the Python archive's size and its files', for the page's estimate).

#ifndef AppVersion
  #error Pass /DAppVersion=<pymetrix version>
#endif
#ifndef PythonUrl
  #error Pass /DPythonUrl=<python-build-standalone install_only archive>
#endif
#ifndef PythonSha256
  #error Pass /DPythonSha256=<its SHA-256>
#endif
#ifndef PythonTag
  #error Pass /DPythonTag=<its version and build date, as 3.13.18+20261215>
#endif

#ifndef DataDir
  #define DataDir "build"
#endif
#ifndef PythonDownloadKB
  #define PythonDownloadKB "0"
#endif
#ifndef PythonInstalledKB
  #define PythonInstalledKB "0"
#endif

[Setup]
; the same AppId in every release, so that a newer setup upgrades the installed one; never change it
AppId={{6E0C7B52-3F1A-4C8D-9B2E-5A7D1F04C3B9}
AppName=PyMetrix
AppVersion={#AppVersion}
AppVerName=PyMetrix {#AppVersion}
AppPublisher=PyMetrix
AppPublisherURL=https://pymetrix.org
AppSupportURL=https://github.com/GeoffHeenan/pymetrix/issues
AppUpdatesURL=https://pymetrix.org/install/
DefaultDirName={localappdata}\Programs\pymetrix
DisableDirPage=auto
DisableProgramGroupPage=yes
DisableWelcomePage=no
; per user, no administrator rights, and no way to ask for them: everything goes under the account's own folders
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; Windows 10 1809 or later: tar.exe (to unpack Python) ships with Windows from 1803
MinVersion=10.0.17763
LicenseFile=..\..\LICENSE
SetupIconFile=..\..\src\pymetrix_app\icons\pymetrix.ico
UninstallDisplayIcon={app}\pymetrix.ico
UninstallDisplayName=PyMetrix
OutputBaseFilename=pymetrix-setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
SetupLogging=yes
UninstallLogging=yes
; PrepareToInstall checks for a running PyMetrix itself: Restart Manager knows only the files [Files] installs
CloseApplications=no

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\..\src\pymetrix_app\icons\pymetrix.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#DataDir}\requirements-base.txt"; Flags: dontcopy
Source: "{#DataDir}\constraints.txt"; Flags: dontcopy

[Icons]
; the app ID is the one pymetrix_app.identify sets, so a pinned taskbar button and the running app are one entry
Name: "{autoprograms}\PyMetrix"; Filename: "{app}\env\Scripts\pythonw.exe"; Parameters: "-m pymetrix_app"; \
  WorkingDir: "{userdocs}"; IconFilename: "{app}\pymetrix.ico"; AppUserModelID: "PyMetrix.Desktop"; \
  Comment: "Applied macroeconometrics, from data to forecast report"
Name: "{autodesktop}\PyMetrix"; Filename: "{app}\env\Scripts\pythonw.exe"; Parameters: "-m pymetrix_app"; \
  WorkingDir: "{userdocs}"; IconFilename: "{app}\pymetrix.ico"; AppUserModelID: "PyMetrix.Desktop"; \
  Comment: "Applied macroeconometrics, from data to forecast report"; Tasks: desktopicon

[Run]
Filename: "{app}\env\Scripts\pythonw.exe"; Parameters: "-m pymetrix_app"; WorkingDir: "{userdocs}"; \
  Description: "{cm:LaunchProgram,PyMetrix}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; the folder is the setup's own: Python, the environment (with anything pip added to it later) and the logs
Type: filesandordirs; Name: "{app}\env"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}"

[Code]
const
  PythonUrl = '{#PythonUrl}';
  PythonSha256 = '{#PythonSha256}';
  PythonTag = '{#PythonTag}';
  PythonMarker = 'pymetrix-python.txt';   { beside python.exe: the build this setup unpacked }
  SetupMarker = 'pymetrix-setup.txt';     { in the environment: pymetrix_app and pymetrix.updates read it }
  TailLines = 25;

type
  TPackage = record
    Name, Version: String;
    DownloadKB, InstalledKB: Int64;
  end;
  TPlugin = record
    Name, Version, Summary: String;
    Packages: String;  { ',name,dependency,...,': what it adds to the base, itself first }
    InstalledKB: Int64;
  end;

var
  Progress: TOutputMarqueeProgressWizardPage;
  Phase: String;
  Tail: TStringList;
  LogPath: String;
  Packages: array of TPackage;
  Plugins: array of TPlugin;
  BaseDownloadKB, BaseInstalledKB: Int64;
  Chosen: array of Boolean;
  ChosenFor: String;  { the folder the choice was made for ('' until it is) }
  AddInsPage: TWizardPage;
  AddInsList: TNewCheckListBox;
  AddInsBrings: TNewMemo;
  AddInsTotal: TNewStaticText;

#include DataDir + "\plugins.inc"

function SetEnvironmentVariable(lpName, lpValue: String): Boolean;
  external 'SetEnvironmentVariableW@kernel32.dll stdcall';

{ A PYTHONHOME or PYTHONPATH set for another Python would send the private one to that Python's library;
  Python treats an empty variable as unset. Child processes inherit setup's environment. }
procedure IsolateFromOtherPythons;
begin
  SetEnvironmentVariable('PYTHONHOME', '');
  SetEnvironmentVariable('PYTHONPATH', '');
  SetEnvironmentVariable('PYTHONSTARTUP', '');
  SetEnvironmentVariable('PYTHONUSERBASE', '');
  SetEnvironmentVariable('PIP_USER', '');
  SetEnvironmentVariable('PIP_TARGET', '');
  SetEnvironmentVariable('PIP_PREFIX', '');
  SetEnvironmentVariable('PIP_REQUIRE_VIRTUALENV', '');
  SetEnvironmentVariable('PIP_DISABLE_PIP_VERSION_CHECK', '1');
  SetEnvironmentVariable('PYTHONUTF8', '1');
end;

procedure Remember(const S: String);
begin
  Log(S);
  Tail.Add(S);
  while Tail.Count > TailLines do
    Tail.Delete(0);
  SaveStringToFile(LogPath, S + #13#10, True);
end;

procedure OnOutput(const S: String; const Error, FirstLine: Boolean);
begin
  Remember(S);
  if Progress <> nil then begin
    Progress.SetText(Phase, S);
    Progress.Animate;
  end;
end;

function OnDownload(const Url, FileName: String; const Progress_, ProgressMax: Int64): Boolean;
begin
  if Progress <> nil then begin
    if ProgressMax > 0 then
      Progress.SetText(Phase, Format('%d of %d MB', [Progress_ div 1048576, ProgressMax div 1048576]))
    else
      Progress.SetText(Phase, Format('%d MB', [Progress_ div 1048576]));
    Progress.Animate;
  end;
  Result := True;
end;

{ Run a program, its output shown on the progress page and logged; an exception if it fails. }
procedure Run(const What, Filename, Params: String);
var
  Code: Integer;
begin
  Phase := What;
  Remember('> "' + Filename + '" ' + Params);
  if Progress <> nil then
    Progress.SetText(Phase, '');
  if not ExecAndLogOutput(Filename, Params, ExpandConstant('{app}'), SW_HIDE, ewWaitUntilTerminated, Code, @OnOutput) then
    RaiseException(What + ': could not start ' + Filename + ' (' + SysErrorMessage(Code) + ')');
  if Code <> 0 then
    RaiseException(What + ' failed (exit code ' + IntToStr(Code) + ')');
end;

function WqlLike(const S: String): String;
begin
  Result := S;
  StringChangeEx(Result, '[', '[[]', True);
  StringChangeEx(Result, '_', '[_]', True);
  StringChangeEx(Result, '%', '[%]', True);
  StringChangeEx(Result, '\', '\\', True);
  StringChangeEx(Result, '''', '\''', True);
end;

{ Whether a Python from the folder is running (PyMetrix, or a script run with its Python). }
function AppRunning(const Dir: String): Boolean;
var
  Locator, Service, Found: Variant;
begin
  Result := False;
  try
    Locator := CreateOleObject('WbemScripting.SWbemLocator');
    Service := Locator.ConnectServer('.', 'root\CIMV2');
    { python.exe and pythonw.exe only: the uninstaller's first phase runs from the folder too }
    Found := Service.ExecQuery('SELECT ProcessId FROM Win32_Process WHERE Name LIKE ''python%'' AND ExecutablePath LIKE ''' +
      WqlLike(AddBackslash(Dir)) + '%''');
    Result := Found.Count > 0;
  except
    Log('Could not list the running programs: ' + GetExceptionMessage);
  end;
end;

function WaitForAppToClose(const Dir: String): Boolean;
begin
  Result := True;
  while AppRunning(Dir) do
    if SuppressibleMsgBox('PyMetrix is running (or a Python program from its folder is). Close it, then click Retry.',
        mbError, MB_RETRYCANCEL, IDCANCEL) = IDCANCEL then begin
      Result := False;
      Exit;
    end;
end;

function PythonIsCurrent(const Dir: String): Boolean;
var
  Tag: AnsiString;
begin
  Result := FileExists(Dir + '\python\python.exe') and LoadStringFromFile(Dir + '\python\' + PythonMarker, Tag) and
    (Trim(String(Tag)) = PythonTag);
end;

function Size(const KB: Int64): String;
begin
  if KB >= 10 * 1024 * 1024 then
    Result := Format('%.1f GB', [KB / 1048576.0])
  else if KB >= 1024 then
    Result := Format('%d MB', [(KB + 512) div 1024])
  else
    Result := Format('%d KB', [KB]);
end;

{ The environment's site-packages holds <name>-<version>.dist-info for an installed distribution. }
function PluginInstalled(const Dir, Name: String): Boolean;
var
  Find: TFindRec;
  Dist: String;
begin
  Dist := Name;
  StringChangeEx(Dist, '-', '_', True);
  Result := FindFirst(Dir + '\env\Lib\site-packages\' + Dist + '-*.dist-info', Find);
  if Result then
    FindClose(Find);
end;

function InList(const Name, List: String): Boolean;
begin
  Result := Pos(',' + Lowercase(Name) + ',', ',' + Lowercase(List) + ',') > 0;
end;

{ The plugins ticked to start with, for the folder Dir: /PLUGINS= if given; else, in an existing environment, those
  installed in it and any this setup offers that the last one did not; else all. }
procedure ChooseFor(const Dir: String);
var
  Given, Known: String;
  I: Integer;
  Existing: Boolean;
begin
  SetArrayLength(Chosen, GetArrayLength(Plugins));
  Given := Lowercase(Trim(ExpandConstant('{param:PLUGINS|*}')));
  StringChangeEx(Given, ' ', '', True);
  Existing := FileExists(Dir + '\env\Scripts\python.exe');
  Known := GetPreviousData('KnownPlugins', '');
  for I := 0 to GetArrayLength(Plugins) - 1 do
    if Given = 'all' then Chosen[I] := True
    else if Given = 'none' then Chosen[I] := False
    else if Given <> '*' then Chosen[I] := InList(Plugins[I].Name, Given)
    else if Existing then
      Chosen[I] := PluginInstalled(Dir, Plugins[I].Name) or not InList(Plugins[I].Name, Known)
    else Chosen[I] := True;
  ChosenFor := Dir;
end;

{ Whether a chosen plugin needs the package. }
function Needed(const Name: String): Boolean;
var
  I: Integer;
begin
  Result := False;
  for I := 0 to GetArrayLength(Plugins) - 1 do
    if Chosen[I] and InList(Name, Plugins[I].Packages) then begin
      Result := True;
      Exit;
    end;
end;

function IsPlugin(const Name: String): Boolean;
var
  I: Integer;
begin
  Result := False;
  for I := 0 to GetArrayLength(Plugins) - 1 do
    if CompareText(Plugins[I].Name, Name) = 0 then
      Result := True;
end;

{ What the chosen plugins bring in, one library to a line, and the estimated totals (Total). The page shows them;
  setup's log has them too, silent or not. }
function SelectionText(var Total: String): String;
var
  I: Integer;
  Download, Installed: Int64;
  Brings: String;
begin
  Download := BaseDownloadKB + {#PythonDownloadKB};
  Installed := BaseInstalledKB + {#PythonInstalledKB};
  Brings := '';
  for I := 0 to GetArrayLength(Packages) - 1 do
    if Needed(Packages[I].Name) then begin
      Download := Download + Packages[I].DownloadKB;
      Installed := Installed + Packages[I].InstalledKB;
      if not IsPlugin(Packages[I].Name) then
        Brings := Brings + Packages[I].Name + ' ' + Packages[I].Version + ' (' + Size(Packages[I].InstalledKB) + ')' + #13#10;
    end;
  if Brings = '' then
    Brings := '(nothing beyond what PyMetrix itself needs)';
  Result := Brings;
  Total := 'Estimated: about ' + Size(Download) + ' to download, ' + Size(Installed) +
    ' on disk with PyMetrix and Python itself.';
end;

procedure ShowSelection;
var
  I: Integer;
  Total: String;
begin
  for I := 0 to GetArrayLength(Plugins) - 1 do
    Chosen[I] := AddInsList.Checked[I + 1];
  AddInsBrings.Text := SelectionText(Total);
  AddInsTotal.Caption := Total;
end;

procedure AddInsClicked(Sender: TObject);
begin
  ShowSelection;
end;

procedure CreateAddInsPage;
var
  Label1: TNewStaticText;
  I, Top: Integer;
begin
  AddInsPage := CreateCustomPage(wpSelectTasks, 'Add-ins',
    'Choose the plugins to install. You can add or remove them later by running setup again.');
  AddInsList := TNewCheckListBox.Create(AddInsPage);
  AddInsList.Parent := AddInsPage.Surface;
  AddInsList.Left := 0;
  AddInsList.Top := 0;
  AddInsList.Width := AddInsPage.SurfaceWidth;
  AddInsList.Height := AddInsPage.SurfaceHeight * 52 div 100;
  AddInsList.Offset := 2;
  AddInsList.AddCheckBox('PyMetrix, the desktop app and Python (always installed)', Size(BaseInstalledKB + {#PythonInstalledKB}), 0, True, False, False, False, nil);
  for I := 0 to GetArrayLength(Plugins) - 1 do
    AddInsList.AddCheckBox(Plugins[I].Name + ': ' + Plugins[I].Summary, Size(Plugins[I].InstalledKB), 0, True, True, False, False, nil);
  AddInsList.OnClickCheck := @AddInsClicked;
  Top := AddInsList.Top + AddInsList.Height + ScaleY(6);
  Label1 := TNewStaticText.Create(AddInsPage);
  Label1.Parent := AddInsPage.Surface;
  Label1.Top := Top;
  Label1.Caption := 'The ticked plugins also bring in (sizes on disk, estimated):';
  Top := Top + Label1.Height + ScaleY(3);
  AddInsBrings := TNewMemo.Create(AddInsPage);
  AddInsBrings.Parent := AddInsPage.Surface;
  AddInsBrings.Top := Top;
  AddInsBrings.Width := AddInsPage.SurfaceWidth;
  AddInsBrings.Height := AddInsPage.SurfaceHeight - Top - ScaleY(24);
  AddInsBrings.ReadOnly := True;
  AddInsBrings.ScrollBars := ssVertical;
  AddInsTotal := TNewStaticText.Create(AddInsPage);
  AddInsTotal.Parent := AddInsPage.Surface;
  AddInsTotal.Top := AddInsPage.SurfaceHeight - ScaleY(18);
  AddInsTotal.Width := AddInsPage.SurfaceWidth;
  AddInsTotal.Font.Style := [fsBold];
end;

procedure CurPageChanged(CurPageID: Integer);
var
  I: Integer;
begin
  if (CurPageID = AddInsPage.ID) and (ChosenFor <> ExpandConstant('{app}')) then begin
    ChooseFor(ExpandConstant('{app}'));
    for I := 0 to GetArrayLength(Plugins) - 1 do
      AddInsList.Checked[I + 1] := Chosen[I];
    ShowSelection;
  end;
end;

function ChosenNames: String;
var
  I: Integer;
begin
  Result := '';
  for I := 0 to GetArrayLength(Plugins) - 1 do
    if Chosen[I] then begin
      if Result <> '' then Result := Result + ',';
      Result := Result + Plugins[I].Name;
    end;
end;

function AllNames: String;
var
  I: Integer;
begin
  Result := '';
  for I := 0 to GetArrayLength(Plugins) - 1 do begin
    if Result <> '' then Result := Result + ',';
    Result := Result + Plugins[I].Name;
  end;
end;

procedure RegisterPreviousData(PreviousDataKey: Integer);
begin
  SetPreviousData(PreviousDataKey, 'KnownPlugins', AllNames);
  SetPreviousData(PreviousDataKey, 'Plugins', ChosenNames);
end;

function InitializeSetup: Boolean;
begin
  Tail := TStringList.Create;
  LogPath := ExpandConstant('{%TEMP}\pymetrix-setup-log.txt');
  DeleteFile(LogPath);
  LoadData;
  Result := True;
end;

procedure InitializeWizard;
begin
  CreateAddInsPage;
  Progress := CreateOutputMarqueeProgressPage('Installing PyMetrix',
    'Setup is downloading Python and PyMetrix''s libraries. This takes a few minutes and needs the internet.');
end;

{ The libraries of plugins that are installed but no longer chosen, which no chosen plugin needs: to uninstall. }
function NoLongerNeeded(const Dir: String): String;
var
  I: Integer;
  Names: TStringList;
  Name, List: String;
begin
  Result := '';
  Names := TStringList.Create;
  try
    for I := 0 to GetArrayLength(Plugins) - 1 do
      if (not Chosen[I]) and PluginInstalled(Dir, Plugins[I].Name) then begin
        List := Plugins[I].Packages;
        while Length(List) > 1 do begin
          Delete(List, 1, 1);
          Name := Copy(List, 1, Pos(',', List) - 1);
          Delete(List, 1, Length(Name));
          if (Name <> '') and (not Needed(Name)) and (Names.IndexOf(Name) < 0) then
            Names.Add(Name);
        end;
      end;
    for I := 0 to Names.Count - 1 do
      Result := Result + ' ' + Names[I];
  finally
    Names.Free;
  end;
end;

function EstimatedKB: Int64;
var
  I: Integer;
begin
  Result := BaseInstalledKB + {#PythonInstalledKB};
  for I := 0 to GetArrayLength(Packages) - 1 do
    if Needed(Packages[I].Name) then
      Result := Result + Packages[I].InstalledKB;
end;

procedure WriteRequirements(const Path: String);
var
  Lines: TStringList;
  I: Integer;
begin
  Lines := TStringList.Create;
  try
    ExtractTemporaryFile('requirements-base.txt');
    Lines.LoadFromFile(ExpandConstant('{tmp}\requirements-base.txt'));
    for I := 0 to GetArrayLength(Plugins) - 1 do
      if Chosen[I] then
        Lines.Add(Plugins[I].Name + '==' + Plugins[I].Version);
    Lines.SaveToFile(Path);
    Remember('Requirements: ' + Lines.CommaText);
  finally
    Lines.Free;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Dir, Archive, Python, Remove, Total, Brings: String;
  Fresh: Boolean;
begin
  Result := '';
  Dir := ExpandConstant('{app}');
  Fresh := not FileExists(Dir + '\unins000.exe');
  IsolateFromOtherPythons;
  if not WaitForAppToClose(Dir) then begin
    Result := 'PyMetrix is still running, so it was not updated. Close it and run setup again.';
    Exit;
  end;
  if ChosenFor <> Dir then  { silent, or the page was not shown }
    ChooseFor(Dir);
  Remove := NoLongerNeeded(Dir);  { before a new Python replaces the environment }
  Remember('PyMetrix {#AppVersion} into ' + Dir + ' (Python ' + PythonTag + ')');
  Remember('Plugins: ' + ChosenNames);
  Remember('Estimated installed size: ' + IntToStr(EstimatedKB) + ' KB');
  Brings := SelectionText(Total);
  StringChangeEx(Brings, #13#10, '; ', True);
  Remember('Add-ins bring in: ' + Brings);
  Remember(Total);
  Progress.Show;
  try
    try
      ForceDirectories(Dir);
      if not PythonIsCurrent(Dir) then begin
        { a new Python: the old one and the environment made from it go }
        DelTree(Dir + '\env', True, True, True);
        DelTree(Dir + '\python', True, True, True);
        if DirExists(Dir + '\python') then
          RaiseException('Could not remove the previous Python in ' + Dir + '\python (is a program using it?)');
        Phase := 'Downloading Python ' + PythonTag + '...';
        Remember(Phase + ' ' + PythonUrl);
        Progress.SetText(Phase, '');
        try
          DownloadTemporaryFile(PythonUrl, 'python.tar.gz', PythonSha256, @OnDownload);
        except
          RaiseException('Downloading Python failed: ' + GetExceptionMessage);
        end;
        Archive := ExpandConstant('{tmp}\python.tar.gz');
        Run('Unpacking Python', ExpandConstant('{sys}\tar.exe'), '-xzf "' + Archive + '" -C "' + Dir + '"');
        DeleteFile(Archive);
        if not FileExists(Dir + '\python\python.exe') then
          RaiseException('The Python archive did not hold python\python.exe');
        SaveStringToFile(Dir + '\python\' + PythonMarker, PythonTag, False);
      end;
      Python := Dir + '\env\Scripts\python.exe';
      if not FileExists(Python) then
        Run('Making PyMetrix''s environment', Dir + '\python\python.exe', '-I -m venv "' + Dir + '\env"');
      if Remove <> '' then
        Run('Removing the add-ins no longer chosen', Python, '-m pip uninstall --no-input --yes' + Remove);
      WriteRequirements(ExpandConstant('{tmp}\requirements.txt'));
      ExtractTemporaryFile('constraints.txt');
      Run('Installing PyMetrix {#AppVersion} and its libraries (a few minutes)', Python,
        '-m pip install --no-input --no-warn-script-location --upgrade -r "' + ExpandConstant('{tmp}\requirements.txt') +
        '" -c "' + ExpandConstant('{tmp}\constraints.txt') + '"');
      Run('Checking PyMetrix', Python,
        '-c "import pymetrix, pymetrix_app; assert pymetrix.__version__ == ''{#AppVersion}'', pymetrix.__version__; print(''PyMetrix'', pymetrix.__version__)"');
      SaveStringToFile(Dir + '\env\' + SetupMarker, '{#AppVersion}', False);
    except
      Remember(GetExceptionMessage);
      Result := GetExceptionMessage + #13#10#13#10 +
        'Setup downloads Python (from github.com) and PyMetrix''s libraries (from pypi.org and files.pythonhosted.org). ' +
        'Check the internet connection (and any proxy or firewall), then run setup again.' + #13#10#13#10 +
        'The last lines it wrote:' + #13#10 + Tail.Text + #13#10 + 'All of it is in ' + LogPath;
      if Fresh then begin  { nothing left behind by a first install that did not finish }
        DelTree(Dir + '\env', True, True, True);
        DelTree(Dir + '\python', True, True, True);
        RemoveDir(Dir);
      end;
    end;
  finally
    Progress.Hide;
  end;
end;

{ The folder's size in KB, for the Apps entry: Inno Setup counts only the files it installed itself (the icon). }
function FolderKB(const Dir: String): Int64;
var
  Find: TFindRec;
begin
  Result := 0;
  if FindFirst(Dir + '\*', Find) then
    try
      repeat
        if (Find.Name <> '.') and (Find.Name <> '..') then
          if Find.Attributes and FILE_ATTRIBUTE_DIRECTORY <> 0 then
            Result := Result + FolderKB(Dir + '\' + Find.Name)
          else
            Result := Result + (Int64(Find.SizeHigh) * 4294967296 + Find.SizeLow) div 1024;
      until not FindNext(Find);
    finally
      FindClose(Find);
    end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Key: String;
begin
  if CurStep = ssDone then begin
    Key := 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#StringChange(SetupSetting("AppId"), "{{", "{")}_is1';
    if RegValueExists(HKCU, Key, 'EstimatedSize') then
      RegWriteDWordValue(HKCU, Key, 'EstimatedSize', Cardinal(FolderKB(ExpandConstant('{app}'))));
  end;
end;

function InitializeUninstall: Boolean;
begin
  Result := WaitForAppToClose(ExpandConstant('{app}'));
end;
