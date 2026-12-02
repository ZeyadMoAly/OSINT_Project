@echo off
setlocal
cd /d "%~dp0"
set "PY=.runtime\venv\Scripts\python.exe"
if not exist "%PY%" goto setup
if not exist ".runtime\model\model.safetensors" goto setup
if exist ".runtime\ready" goto run
:setup
echo First launch needs internet. Preparing the local CPU model...
if not exist "%PY%" py -3.11 -m venv ".runtime\venv"
if not exist "%PY%" goto needpython
"%PY%" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto fail
"%PY%" -m pip install transformers==4.49.0 huggingface-hub==0.29.3 Pillow==11.3.0 imageio-ffmpeg==0.6.0 numpy==1.26.4
if errorlevel 1 goto fail
"%PY%" FrameFind.py --prepare
if errorlevel 1 goto fail
"%PY%" FrameFind.py --check
if errorlevel 1 goto fail
echo ready>".runtime\ready"
:run
"%PY%" FrameFind.py
if errorlevel 1 goto fail
exit /b 0
:needpython
echo Install Python 3.11 64-bit with the Python launcher and Tcl/Tk.
:fail
echo Read the message above before closing this window.
pause
exit /b 1
