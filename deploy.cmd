@echo off
setlocal
cd /d "%~dp0"

REM Deploy: build, restart, and smoke-probe the stack in one command, in the
REM one order that works. The Tauri window holds the release binary, so the
REM deploy refuses while it is open instead of failing halfway through the
REM build - the way "the fix landed but the running binary is old" happened.

tasklist /FI "IMAGENAME eq Newton.exe" 2>nul | find /I "Newton.exe" >nul
if not errorlevel 1 (
    echo [deploy] Newton.exe is running - close the Newton window first, then run deploy again.
    exit /b 1
)

for /f %%h in ('git rev-parse --short HEAD') do set "SHA=%%h"
for /f "delims=" %%s in ('git log -1 --format^=%%s') do set "SUBJECT=%%s"
echo [deploy] deploying %SHA% - %SUBJECT%

REM The API can outlive the window as a bare n.exe. Stop the old stack so the
REM new binary is the one that answers; the job object takes llama-server with
REM it, and the explicit kill below is the belt to that suspenders.
curl -s -o nul --max-time 2 http://127.0.0.1:8422/health
if not errorlevel 1 (
    echo [deploy] stopping the old API stack...
    taskkill /IM n.exe /F /T >nul 2>&1
    taskkill /IM llama-server.exe /F >nul 2>&1
    timeout /t 2 /nobreak >nul
)

echo [deploy] building the release binaries...
call build.cmd build --release -p newton-cli -p newton-api
if errorlevel 1 goto failed
echo [deploy] building the desktop shell...
call build-desktop.cmd
if errorlevel 1 goto failed

echo [deploy] starting the API...
start "newton-api" /min /d "%~dp0" cmd /c "build.cmd run --release -p newton-cli -- --llama-server tools\llama.cpp\b12977\llama-server.exe"

set /a tries=0
:wait
set /a tries+=1
if %tries% gtr 60 goto failed_start
timeout /t 1 /nobreak >nul
curl -s -o nul --max-time 2 http://127.0.0.1:8422/health
if errorlevel 1 goto wait

REM Smoke: the engine endpoint answers with a state, and the model list is a
REM real list. A chat is deliberately not part of the smoke - loading a model
REM is minutes, and a deploy must not silently do that.
curl -s --max-time 5 http://127.0.0.1:8422/v1/newton/engine | find /I "state" >nul
if errorlevel 1 (
    echo [deploy] smoke probe failed: /v1/newton/engine did not answer.
    goto failed
)
curl -s --max-time 5 http://127.0.0.1:8422/v1/models | find /I "\"object\":\"list\"" >nul
if errorlevel 1 (
    echo [deploy] smoke probe failed: /v1/models did not answer with a list.
    goto failed
)

echo [deploy] smoke probe passed: engine endpoint and model list answer.
echo [deploy] deployed %SHA% - %SUBJECT%
echo [deploy] open the Newton window with launch-desktop.cmd when you want the UI.
exit /b 0

:failed_start
echo [deploy] the API did not come up within 60 s; check data\n.log.
exit /b 1

:failed
echo [deploy] build failed; the old stack is stopped. Fix the build and run deploy again.
exit /b 1
