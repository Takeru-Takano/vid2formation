@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] 仮想環境 .venv を作成しています...
    python -m venv .venv
    if errorlevel 1 (
        echo [エラー] Python 仮想環境の作成に失敗しました。Python 3.10 以降が PATH にあるか確認してください。
        pause
        exit /b 1
    )
) else (
    echo [1/4] 既存の仮想環境 .venv を使用します。
)

echo [2/4] pip を更新しています...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 (
    echo [エラー] pip の更新に失敗しました。
    pause
    exit /b 1
)

echo [3/4] 依存パッケージをインストールしています...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [エラー] requirements.txt のインストールに失敗しました。
    pause
    exit /b 1
)

echo [4/4] 標準モデルのセットアップと環境確認を実行しています...
".venv\Scripts\python.exe" scripts\setup_models.py
if errorlevel 1 (
    echo [エラー] モデルのセットアップに失敗しました。
    pause
    exit /b 1
)

echo.
echo セットアップが完了しました。start_windows.bat でアプリを起動できます。
pause
