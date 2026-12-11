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
