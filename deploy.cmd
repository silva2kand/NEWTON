@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

REM Deploy: test, build, restart, and smoke-probe the stack in one command,
REM in the one order that works. The rules this script exists to enforce:
REM   * fail-close BEFORE the old stack is touched (tests run first);
REM   * the window holds the release binary, so refuse while it is open;
REM   * the deployed claim is the git SHA plus the binary hashes, one line;
REM   * the previous binaries are backed up and the rollback is one command.

tasklist /FI "IMAGENAME eq Newton.exe" 2>nul | find /I "Newton.exe" >nul
if not errorlevel 1 (
    echo [deploy] Newton.exe is running - close the Newton window first, then run deploy again.
    exit /b 1
)

for /f %%h in ('git rev-parse --short HEAD') do set "SHA=%%h"
for /f "delims=" %%s in ('git log -1 --format^=%%s') do set "SUBJECT=%%s"
echo [deploy] deploying %SHA% - %SUBJECT%

REM ---- 1. Tests first: a red suite must never cost the running engine. ----
echo [deploy] running the workspace test suite before anything is touched...
call build.cmd test
if errorlevel 1 (
    echo [deploy] tests failed - the old stack was NOT stopped. Fix the tests first.
    exit /b 1
)

REM ---- 2. Stop the old stack, backing up the binaries that were serving. ----
if not exist "data\rollback" mkdir "data\rollback"
set "ROLLBACK_DIR=data\rollback\%SHA%"
curl -s -o nul --max-time 2 http://127.0.0.1:8422/health
if not errorlevel 1 (
    echo [deploy] stopping the old API stack and backing up its binaries...
    if exist "target\release\n.exe" copy /y "target\release\n.exe" "%ROLLBACK_DIR%-n.exe" >nul
    if exist "target\release\Newton.exe" copy /y "target\release\Newton.exe" "%ROLLBACK_DIR%-Newton.exe" >nul
    taskkill /IM n.exe /F /T >nul 2>&1
    taskkill /IM llama-server.exe /F >nul 2>&1
    timeout /t 2 /nobreak >nul
)

REM ---- 3. Build. ----
echo [deploy] building the release binaries...
call build.cmd build --release -p newton-cli -p newton-api
if errorlevel 1 goto build_failed
echo [deploy] building the desktop shell...
call build-desktop.cmd
if errorlevel 1 goto build_failed

REM ---- 4. Hash what was built; the report carries these, not just the SHA. ----
set "N_HASH="
set "APP_HASH="
for /f "skip=1 delims=" %%h in ('certutil -hashfile "target\release\n.exe" SHA256') do if not defined N_HASH set "N_HASH=%%h"
for /f "skip=1 delims=" %%h in ('certutil -hashfile "target\release\Newton.exe" SHA256') do if not defined APP_HASH set "APP_HASH=%%h"
set "N_HASH=!N_HASH: =!"
set "APP_HASH=!APP_HASH: =!"

REM ---- 5. Restart and smoke-probe. The smoke loads the smallest model and
REM chats once: that verifies the count gate (a short prompt must say
REM estimated and never call /tokenize), the outcome row, and a clean engine
REM after the run. A deploy must not silently do a minutes-long 35B load.
echo [deploy] starting the API...
start "newton-api" /min /d "%~dp0" cmd /c "build.cmd run --release -p newton-cli -- --llama-server tools\llama.cpp\b12977\llama-server.exe"

set /a tries=0
:wait
set /a tries+=1
if %tries% gtr 60 goto start_failed
timeout /t 1 /nobreak >nul
curl -s -o nul --max-time 2 http://127.0.0.1:8422/health
if errorlevel 1 goto wait

curl -s --max-time 5 http://127.0.0.1:8422/v1/newton/engine | find /I "state" >nul
if errorlevel 1 (
    echo [deploy] smoke failed: /v1/newton/engine did not answer.
    type data\n.log 2>nul | findstr /C:"ERROR" & goto smoke_failed
)
curl -s --max-time 5 http://127.0.0.1:8422/v1/models | find /I "\"object\":\"list\"" >nul
if errorlevel 1 (
    echo [deploy] smoke failed: /v1/models did not answer with a list.
    goto smoke_failed
)

echo [deploy] smoke: loading qwen2.5-3b-instruct and chatting once...
curl -s --max-time 180 -X POST http://127.0.0.1:8422/v1/newton/load -H "Content-Type: application/json" -d "{\"model_id\":4,\"profile\":\"performance\"}" | find /I "error" >nul
if not errorlevel 1 (
    echo [deploy] smoke failed: the smallest model did not load.
    goto smoke_failed
)
curl -s --max-time 60 -X POST http://127.0.0.1:8422/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"qwen2.5-3b-instruct\",\"messages\":[{\"role\":\"user\",\"content\":\"Say OK\"}],\"max_tokens\":4,\"stream\":false}" | find /I "\"finish_reason\"" >nul
if errorlevel 1 (
    echo [deploy] smoke failed: the chat did not finish.
    goto smoke_failed
)
curl -s --max-time 5 "http://127.0.0.1:8422/v1/newton/plan-outcomes" | find /C "\"count_method\":\"estimated\"" >nul
if errorlevel 1 (
    echo [deploy] smoke failed: the short-prompt row must say count_method estimated.
    goto smoke_failed
)
curl -s --max-time 5 http://127.0.0.1:8422/v1/newton/engine | find /C "\"active_runs\":0" >nul
if errorlevel 1 (
    echo [deploy] smoke failed: a run is still active after the chat.
    goto smoke_failed
)

echo [deploy] smoke passed: engine up, model loads and chats, row says estimated, engine clean.
echo [deploy] DEPLOYED git=%SHA% n.exe=%N_HASH% Newton.exe=%APP_HASH% - %SUBJECT%
echo [deploy] rollback (if ever needed): stop the API, then
echo [deploy]   copy /y "%ROLLBACK_DIR%-n.exe" "target\release\n.exe" ^& copy /y "%ROLLBACK_DIR%-Newton.exe" "target\release\Newton.exe" ^& start "newton-api" /min cmd /c "build.cmd run --release -p newton-cli -- --llama-server tools\llama.cpp\b12977\llama-server.exe"
exit /b 0

:smoke_failed
echo [deploy] smoke failed. Rollback if needed:
echo [deploy]   copy /y "%ROLLBACK_DIR%-n.exe" "target\release\n.exe" ^& copy /y "%ROLLBACK_DIR%-Newton.exe" "target\release\Newton.exe" ^& start "newton-api" /min cmd /c "build.cmd run --release -p newton-cli -- --llama-server tools\llama.cpp\b12977\llama-server.exe"
exit /b 1

:start_failed
echo [deploy] the API did not come up within 60 s; check data\n.log. Rollback:
echo [deploy]   copy /y "%ROLLBACK_DIR%-n.exe" "target\release\n.exe" ^& start "newton-api" /min cmd /c "build.cmd run --release -p newton-cli -- --llama-server tools\llama.cpp\b12977\llama-server.exe"
exit /b 1

:build_failed
echo [deploy] build failed; the old stack is stopped. Fix the build and run deploy again.
exit /b 1
