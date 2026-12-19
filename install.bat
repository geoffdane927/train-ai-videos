@echo off
setlocal
py -3.11 -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
if errorlevel 1 (
  echo CUDA install failed; installing CPU PyTorch instead.
  python -m pip install torch torchvision
)
python -m pip install -r requirements.txt
echo.
echo Installation complete. Run start.bat
pause
