@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PYTHON_EXE=python"
if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
)

netstat -ano -p tcp | findstr /R /C:":8765 .*LISTENING" >nul
if errorlevel 1 (
    echo vid2formation サーバーを起動しています...
    start "vid2formation" "%PYTHON_EXE%" app\server.py
    timeout /t 2 /nobreak >nul
) else (
    echo ポート 8765 で既にサーバーが起動しています。
)

start "" "http://127.0.0.1:8765/web/index.html"
