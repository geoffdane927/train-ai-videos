@echo off
cd /d "%~dp0"
title Lumen Vale - Setup
py -3.11 --version >nul 2>&1
if errorlevel 1 (
  py -3.10 --version >nul 2>&1
  if errorlevel 1 (
    echo Python 3.10 or 3.11 64-bit is required.
    echo Install it from https://www.python.org/downloads/windows/
    pause
    exit /b 1
  )
  set PY=py -3.10
) else (
  set PY=py -3.11
)
if not exist .venv\Scripts\python.exe %PY% -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision
if errorlevel 1 python -m pip install torch torchvision
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo Setup failed. See the error above.
  pause
  exit /b 1
)
echo.
echo Setup complete. Run train.bat, then play.bat.
pause
