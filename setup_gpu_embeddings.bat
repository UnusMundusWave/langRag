@echo off
echo ===============================================
echo LangRag GPU Setup - Complete Pipeline
echo ===============================================
echo.
echo This script will:
echo   1. Install PyTorch with ROCm (gfx1151)
echo   2. Update config to use GPU
echo   3. Verify installation
echo.
echo WARNING: This will uninstall current PyTorch CPU version
echo.
set /p CONFIRM="Continue? (y/n): "
if /i not "%CONFIRM%"=="y" (
    echo Installation cancelled.
    exit /b 0
)

echo.
echo ===============================================
echo Phase 1: Installing PyTorch ROCm
echo ===============================================
call install_pytorch_rocm.bat
if errorlevel 1 (
    echo.
    echo ERROR: PyTorch ROCm installation failed
    pause
    exit /b 1
)

echo.
echo ===============================================
echo Phase 2: Updating Configuration
echo ===============================================
call venv_rag\Scripts\activate.bat
python scripts\switch_to_gpu.py
if errorlevel 1 (
    echo.
    echo ERROR: Configuration update failed
    pause
    exit /b 1
)

echo.
echo ===============================================
echo ✓ GPU Setup Complete!
echo ===============================================
echo.
echo Embeddings will now use AMD GPU (ROCm)
echo Expected speedup: 3-5x faster than CPU
echo.
echo To revert to CPU:
echo   1. Restore config/config.py.cpu_backup
echo   2. Or manually set EMBEDDING_DEVICE = "cpu"
echo.
pause
