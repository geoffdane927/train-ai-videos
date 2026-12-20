@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run install.bat first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe train.py --samples 800 --epochs 20 --resume
if errorlevel 1 (
  echo Training failed. See the error above.
  pause
  exit /b 1
)
echo Training complete. Run play.bat.
pause
