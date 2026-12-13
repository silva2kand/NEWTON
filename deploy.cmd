@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

REM Deploy: test, build, restart, and smoke-probe the stack in one command,
REM in the one order that works. The rules this script exists to enforce:
REM   * fail-close BEFORE the old stack is touched (tests run first);
REM   * the window holds the release binary, so refuse while it is open;
REM   * the deployed claim is the git SHA plus the binary hashes, one line;
REM   * the previous binaries are backed up and the rollback is one command.
REM Every Windows tool is pinned by absolute path: a shell whose PATH carries
REM Git's usr/bin shadows timeout and find with Unix tools that exit 1 here.

set "TS=%SystemRoot%\System32\tasklist.exe"
set "TK=%SystemRoot%\System32\taskkill.exe"
set "FIND=%SystemRoot%\System32\findstr.exe"
set "WAIT1=%SystemRoot%\System32\timeout.exe /t 1 /nobreak"
set "WAIT2=%SystemRoot%\System32\timeout.exe /t 2 /nobreak"

%TS% /FI "IMAGENAME eq Newton.exe" 2>nul | %FIND% /C:"Newton.exe" >nul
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
    if exist "target\release\newtond.exe" copy /y "target\release\newtond.exe" "%ROLLBACK_DIR%-newtond.exe" >nul
    if exist "target\release\Newton.exe" copy /y "target\release\Newton.exe" "%ROLLBACK_DIR%-Newton.exe" >nul
    %TK% /IM newtond.exe /F /T >nul 2>&1
    %TK% /IM llama-server.exe /F >nul 2>&1
    %WAIT2% >nul
)

REM ---- 3. Build. ----
echo [deploy] building the release binaries...
call build.cmd build --release -p newton-cli -p newton-api
if errorlevel 1 goto build_failed
echo [deploy] building the desktop shell...
call build-desktop.cmd
if errorlevel 1 goto build_failed

REM ---- 4. Hash what was built; the report carries these, not just the SHA. ----
set "ND_HASH="
set "APP_HASH="
for /f "skip=1 delims=" %%h in ('certutil -hashfile "target\release\newtond.exe" SHA256') do if not defined ND_HASH set "ND_HASH=%%h"
for /f "skip=1 delims=" %%h in ('certutil -hashfile "target\release\Newton.exe" SHA256') do if not defined APP_HASH set "APP_HASH=%%h"
set "ND_HASH=!ND_HASH: =!"
set "APP_HASH=!APP_HASH: =!"

REM ---- 5. Restart and smoke-probe. The smoke loads the smallest model and
REM chats once: that verifies the count gate (a short prompt must say
REM estimated and never call /tokenize), the outcome row, and a clean engine
REM after the run. A deploy must not silently do a minutes-long 35B load.
echo [deploy] starting the API...
start "newton-api" /min /d "%~dp0" cmd /c build.cmd run --release -p newton-cli -- --llama-server tools\llama.cpp\b12977-cuda-12.4\llama-server.exe --llama-cuda ^< NUL ^> data\launcher.log 2^>^&1

set /a tries=0
:wait
set /a tries+=1
if %tries% gtr 90 goto start_failed
%WAIT1% >nul
curl -s -o nul --max-time 2 http://127.0.0.1:8422/health
if errorlevel 1 goto wait

curl -s --max-time 5 http://127.0.0.1:8422/v1/newton/engine | %FIND% /C:"state" >nul
if errorlevel 1 (
    echo [deploy] smoke failed: /v1/newton/engine did not answer.
    goto smoke_failed
)
curl -s --max-time 5 http://127.0.0.1:8422/v1/models | %FIND% /C:"object" >nul
if errorlevel 1 (
    echo [deploy] smoke failed: /v1/models did not answer with a list.
    goto smoke_failed
)

echo [deploy] smoke: loading qwen2.5-3b-instruct by name and chatting once...
REM The chat names the model, so the load cannot rot with a hardcoded id.
curl -s --max-time 90 -X POST http://127.0.0.1:8422/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"qwen2.5-3b-instruct\",\"messages\":[{\"role\":\"user\",\"content\":\"Say OK\"}],\"max_tokens\":4,\"stream\":false}" >"%TEMP%\deploy-chat.json"
%FIND% /C:"finish_reason" "%TEMP%\deploy-chat.json" >nul
if errorlevel 1 (
    echo [deploy] smoke failed: the chat did not finish.
    type "%TEMP%\deploy-chat.json"
    goto smoke_failed
)
REM The outcomes response is one long JSON line; findstr silently misses
REM matches on lines over ~8 KB. Ask the newest row directly instead.
powershell -NoProfile -Command "$r = Invoke-RestMethod 'http://127.0.0.1:8422/v1/newton/plan-outcomes'; if ($r[0].count_method -eq 'estimated') { exit 0 } else { exit 1 }"
if errorlevel 1 (
    echo [deploy] smoke failed: the short-prompt row must say count_method estimated.
    goto smoke_failed
)
REM The outcome row closes a beat after the HTTP answer: poll, never race.
set /a etries=0
:engine_clean
set /a etries+=1
powershell -NoProfile -Command "$e = Invoke-RestMethod 'http://127.0.0.1:8422/v1/newton/engine'; if ($e.active_runs -eq 0) { exit 0 } else { exit 1 }"
if not errorlevel 1 goto engine_clean_ok
if %etries% lss 10 (
    %WAIT1% >nul
    goto engine_clean
)
echo [deploy] smoke failed: a run is still active after the chat.
curl -s --max-time 5 http://127.0.0.1:8422/v1/newton/engine
echo.
goto smoke_failed
:engine_clean_ok

echo [deploy] smoke passed: engine up, model loads and chats, row says estimated, engine clean.
echo [deploy] DEPLOYED git=%SHA% newtond.exe=%ND_HASH% Newton.exe=%APP_HASH% - %SUBJECT%
echo [deploy] rollback if ever needed: stop the API, then
echo [deploy]   copy /y "%ROLLBACK_DIR%-newtond.exe" "target\release\newtond.exe"
echo [deploy]   copy /y "%ROLLBACK_DIR%-Newton.exe" "target\release\Newton.exe"
echo [deploy]   start "newton-api" /min cmd /c "build.cmd run --release -p newton-cli -- --llama-server tools\llama.cpp\b12977-cuda-12.4\llama-server.exe --llama-cuda"
exit /b 0

:smoke_failed
echo [deploy] smoke failed. Rollback if needed:
echo [deploy]   copy /y "%ROLLBACK_DIR%-newtond.exe" "target\release\newtond.exe"
echo [deploy]   copy /y "%ROLLBACK_DIR%-Newton.exe" "target\release\Newton.exe"
echo [deploy]   start "newton-api" /min cmd /c "build.cmd run --release -p newton-cli -- --llama-server tools\llama.cpp\b12977-cuda-12.4\llama-server.exe --llama-cuda"
exit /b 1

:start_failed
echo [deploy] the API did not come up within 90 s; check data\n.log. Rollback:
echo [deploy]   copy /y "%ROLLBACK_DIR%-newtond.exe" "target\release\newtond.exe"
echo [deploy]   start "newton-api" /min cmd /c "build.cmd run --release -p newton-cli -- --llama-server tools\llama.cpp\b12977-cuda-12.4\llama-server.exe --llama-cuda"
exit /b 1

:build_failed
echo [deploy] build failed; the old stack is stopped. Fix the build and run deploy again.
exit /b 1
