@echo off
REM Configuration Performance - 32 Threads Ryzen AI Max+ 395
REM À exécuter avant ingestion pour maximiser utilisation CPU

echo ========================================
echo  ACTIVATION MODE PERFORMANCE 32 THREADS
echo ========================================
echo.

REM === Variables Environnement PyTorch ===
REM Force PyTorch à utiliser 32 threads logiques
set OMP_NUM_THREADS=32
set MKL_NUM_THREADS=32
set OPENBLAS_NUM_THREADS=32
set VECLIB_MAXIMUM_THREADS=32
set NUMEXPR_NUM_THREADS=32

REM PyTorch CPU backend
set PYTORCH_NUM_THREADS=32

REM Désactiver limitation automatique
set OMP_DYNAMIC=FALSE
set MKL_DYNAMIC=FALSE

echo [OK] Variables environnement configurées:
echo   - OMP_NUM_THREADS=32
echo   - MKL_NUM_THREADS=32
echo   - OPENBLAS_NUM_THREADS=32
echo   - PYTORCH_NUM_THREADS=32
echo.
echo [INFO] Activation venv...
call venv_rag\Scripts\activate.bat

echo.
echo ========================================
echo  MODE PERFORMANCE ACTIVÉ
echo  Utilisation: 32 threads logiques
echo ========================================
echo.
echo Lancez maintenant votre script d'ingestion.
echo.
