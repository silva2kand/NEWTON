@echo off
REM Build the Newton desktop app: newtond plus the Tauri window.
REM Tauri needs the MSVC linker, so load the Visual Studio environment first.
setlocal
cd /d "%~dp0"

call "%~dp0build.cmd" build --release -p newton-cli
if errorlevel 1 exit /b %errorlevel%

call "%~dp0build.cmd" build --release -p newton-app --features custom-protocol
if errorlevel 1 exit /b %errorlevel%

set "EXE=%~dp0target\release\Newton.exe"
set "ENGINE=%~dp0target\release\newtond.exe"
if not exist "%EXE%" (
    echo [newton] Build output was not found: %EXE%
    exit /b 1
)
if not exist "%ENGINE%" (
    echo [newton] Engine was not found: %ENGINE%
    exit /b 1
)

REM Files built inside this workspace can inherit a Low integrity label.
REM Raise the app to Medium so WebView2 can write its profile.
icacls "%EXE%" /setintegritylevel Medium >nul
echo [newton] Built %EXE%

REM Shortcuts start the app from the project folder, so it finds newtond,
REM tools\llama.cpp and data\newton.db without copying them.
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$w=New-Object -ComObject WScript.Shell; $t='%EXE%'; $d='%~dp0'; foreach($f in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) { if(-not (Test-Path $f)) { New-Item -ItemType Directory -Force -Path $f | Out-Null }; $s=$w.CreateShortcut((Join-Path $f 'Newton.lnk')); $s.TargetPath=$t; $s.WorkingDirectory=$d; $s.IconLocation=$t+',0'; $s.Description='Newton local AI runtime'; $s.Save() }"
if errorlevel 1 (
    echo [newton] Warning: the Desktop and Start Menu shortcuts were not updated.
)
echo [newton] Close and reopen Newton to use the new build.
exit /b 0
