@echo off
setlocal
set "URL=http://127.0.0.1:8422/"
curl -s -o nul --max-time 2 %URL%health
if not errorlevel 1 goto open
start "Newton" /min /d "%~dp0" cmd /c "build.cmd run -p newton-cli -- --llama-server tools\llama.cpp\b12977\llama-server.exe"
set /a tries=0
:wait
set /a tries+=1
if %tries% gtr 90 goto open
timeout /t 1 /nobreak >nul
curl -s -o nul --max-time 2 %URL%health
if errorlevel 1 goto wait
:open
start "" %URL%
