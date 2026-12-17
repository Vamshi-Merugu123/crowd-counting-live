@echo off
cd /d "%~dp0"
call setup_env.bat
if errorlevel 1 goto :end
.venv\Scripts\python.exe -m pytest -q
if errorlevel 1 goto :end
.venv\Scripts\python.exe collect_evidence.py
if errorlevel 1 goto :end
.venv\Scripts\python.exe build_report.py
:end
pause
