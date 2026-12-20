@echo off
cd /d "%~dp0"
title Prepare Hypersim Training Pairs
if not exist .venv\Scripts\python.exe (
  echo Run install.bat first.
  pause
  exit /b 1
)
set "SOURCE=%~1"
if "%SOURCE%"=="" (
  echo Enter the folder containing the extracted Hypersim dataset.
  set /p SOURCE=Dataset folder:
)
if "%SOURCE%"=="" (
  echo No folder supplied.
  pause
  exit /b 1
)
.venv\Scripts\python.exe prepare_dataset.py --source "%SOURCE%" --limit 3000
if errorlevel 1 (
  echo Dataset preparation failed.
  pause
  exit /b 1
)
echo.
echo Dataset preparation complete. Run train.bat.
pause
