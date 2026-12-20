@echo off
cd /d "%~dp0"
title Train Hybrid Graphics Model
if not exist .venv\Scripts\python.exe (
  echo Run install.bat first.
  pause
  exit /b 1
)
if not exist workspace\dataset\input\*.png (
  echo No training pairs found.
  echo First run prepare_hypersim.bat and select your extracted Hypersim folder.
  pause
  exit /b 1
)
.venv\Scripts\python.exe train.py --epochs 25 --batch 8 --resume
if errorlevel 1 (
  echo Training failed. See the error above.
  pause
  exit /b 1
)
echo Training complete. Run play.bat.
pause
