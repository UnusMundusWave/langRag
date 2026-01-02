@echo off
color 1E
title LangRag - Query RAG Interactif
echo ========================================
echo   LangRag - Query RAG Interactif
echo ========================================
echo.

REM Vérifier si venv existe
if not exist "venv_rag\Scripts\activate.bat" (
    echo [ERREUR] Environnement virtuel non trouve
    echo.
    echo Lancez d'abord: setup\install_dependencies.bat
    pause
    exit /b 1
)

REM Activation venv
cd /d F:\AI-GPU-DEV\DEV\langRag
call venv_rag\Scripts\activate.bat

REM Lancement query RAG
python scripts\query_rag.py --profile generic

pause
