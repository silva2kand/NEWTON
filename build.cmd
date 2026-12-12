@echo off
setlocal
cd /d "%~dp0"

set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

if not exist "%VCVARS%" (
    echo [newton] vcvars64.bat was not found.
    echo [newton] Edit build.cmd and set VCVARS to your Visual Studio path.
    exit /b 1
)

call "%VCVARS%" >nul
if errorlevel 1 (
    echo [newton] Visual Studio environment setup failed.
    exit /b 1
)

cargo %*

set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" goto failed

REM Files built inside this workspace inherit the Low label of the folder, and
REM WebView2 cannot start from a Low app. Label the exe this build wrote, in
REM debug or release, whatever the arguments. icacls is idempotent, and a
REM profile folder that is not there costs nothing.
call :medium "%~dp0target\debug\Newton.exe"
if errorlevel 1 exit /b 1
call :medium "%~dp0target\release\Newton.exe"
if errorlevel 1 exit /b 1
exit /b 0

:medium
if not exist "%~1" exit /b 0
icacls "%~1" /setintegritylevel Medium >nul 2>&1
if errorlevel 1 (
    echo [newton] Could not set the Medium integrity label on %~1
    echo [newton] WebView2 needs Medium. Run this by hand:
    echo [newton]   icacls "%~1" /setintegritylevel Medium
    exit /b 1
)
echo [newton] Set the Medium integrity label on %~1
exit /b 0

:failed
REM An open app holds its own exe, so a link cannot replace it. Say so only
REM when the app runs, and let cargo's own error stand above it: the failure
REM can have another cause, such as a compile error.
tasklist /fi "imagename eq Newton.exe" /nh 2>nul | "%SystemRoot%\System32\findstr.exe" /i /c:"Newton.exe" >nul
if not errorlevel 1 echo [newton] Newton is open. If the error above is "Access is denied", close the Newton window, then build again.
exit /b %RESULT%
