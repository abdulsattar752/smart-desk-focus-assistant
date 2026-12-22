@echo off
rem Smart Desk Focus Assistant - double-click this file to start the dashboard.
rem The camera switches on by itself once the page has loaded (about 15 seconds).
rem Close this window, or press Ctrl+C in it, to stop the app.

cd /d "%~dp0"
title Smart Desk Focus Assistant

if not exist ".venv\Scripts\python.exe" (
    echo The Python environment ".venv" was not found next to this file.
    echo Create it once, then run this file again:
    echo     python -m venv .venv
    echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

echo Starting the dashboard. Your browser opens by itself when it is ready.
echo If it does not, open  http://127.0.0.1:8501
echo Everything stays on this computer. Press Ctrl+C here to stop.
echo.

".venv\Scripts\python.exe" -m streamlit run app/dashboard.py
if errorlevel 1 (
    echo.
    echo The dashboard stopped with an error. The message above says why.
    pause
)
