@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
) else (
    set "PYTHON_EXE=python"
)

"%PYTHON_EXE%" -m streamlit run app.py

if errorlevel 1 (
    echo.
    echo The app could not be started.
    echo If this is the first run on this computer, run setup_windows.bat first.
    pause
)
