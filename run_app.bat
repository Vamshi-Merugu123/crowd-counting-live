@echo off
cd /d "%~dp0"
call setup_env.bat
if errorlevel 1 goto :end
echo.
echo Live video:  http://127.0.0.1:5000/live/
echo Photos:      http://127.0.0.1:5000
echo Open one of these in your browser. Press Ctrl+C here to stop.
echo.
.venv\Scripts\python.exe app.py
:end
pause
