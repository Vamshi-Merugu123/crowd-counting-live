@echo off
if not exist ".venv\Scripts\python.exe" (
  echo Creating the virtual environment...
  py -3 -m venv .venv 2>nul || python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
  echo Python was not found. Install Python 3.10 or later from python.org, then try again.
  exit /b 1
)
.venv\Scripts\python.exe -c "import flask, torch, torchvision, docx, pytest" 2>nul && exit /b 0
echo Installing packages. The first time takes several minutes...
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
