@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PYTHON_EXE=python"
if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
)

echo LAN 公開モードで vid2formation サーバーを起動します...
echo iPad 等からはこのウィンドウに表示される LAN URL にアクセスしてください。
echo.
start "" "http://127.0.0.1:8765/web/index.html"
"%PYTHON_EXE%" app\server.py --lan
if errorlevel 1 (
    echo.
    echo [エラー] サーバーが異常終了しました。
    pause
    exit /b 1
)
