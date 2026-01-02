@echo off
setlocal enabledelayedexpansion

echo ===============================================
echo PyTorch ROCm Installation for LangRag
echo AMD Ryzen AI Max+ 395 (gfx1151) Support
echo ===============================================
echo.

REM Check if virtual environment exists
if not exist "venv_rag" (
    echo ERROR: Virtual environment venv_rag not found!
    echo Please create it first with: python -m venv venv_rag
    pause
    exit /b 1
)

echo Virtual environment found: venv_rag
echo.

echo Step 1: Activating virtual environment...
call venv_rag\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment
    pause
    exit /b 1
)

echo.
echo Step 2: Upgrading pip...
python -m pip install --upgrade pip
if errorlevel 1 (
    echo ERROR: Failed to upgrade pip
    pause
    exit /b 1
)

echo.
echo Step 3: Uninstalling existing PyTorch (CPU version)...
pip uninstall -y torch torchvision torchaudio
echo Existing PyTorch removed (if any).

echo.
echo Step 4: Installing ROCm libraries for gfx1151 (Ryzen AI Max+ 395)...
pip install --index-url https://rocm.nightlies.amd.com/v2/gfx1151/ "rocm[libraries,devel]"
if errorlevel 1 (
    echo ERROR: Failed to install ROCm libraries
    pause
    exit /b 1
)

echo.
echo Step 5: Installing PyTorch with ROCm support...
pip install --index-url https://rocm.nightlies.amd.com/v2/gfx1151/ --pre torch torchvision torchaudio
if errorlevel 1 (
    echo ERROR: Failed to install PyTorch with ROCm
    pause
    exit /b 1
)

echo.
echo Step 6: Reinstalling sentence-transformers and dependencies...
pip install --upgrade sentence-transformers einops
if errorlevel 1 (
    echo WARNING: Failed to upgrade sentence-transformers
)

echo.
echo ===============================================
echo Installation completed successfully!
echo ===============================================
echo.
echo Testing PyTorch ROCm installation...
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'ROCm available: {torch.cuda.is_available()}'); print(f'ROCm device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
echo.

echo.
echo Next steps:
echo 1. Update config/config.py: EMBEDDING_DEVICE = "cuda"
echo 2. Restart your application
echo 3. Verify GPU usage with rocm-smi or Task Manager
echo.

pause
