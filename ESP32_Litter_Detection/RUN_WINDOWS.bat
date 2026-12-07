@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo The application is not installed yet. Run INSTALL_WINDOWS.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" pc_app\main.py
if errorlevel 1 (
    echo.
    echo The application stopped with an error. Log file: %LOCALAPPDATA%\ESP32LitterDetection\pc_app.log
    pause
)
