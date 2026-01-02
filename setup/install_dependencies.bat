@echo off
color 0A
setlocal EnableDelayedExpansion
TITLE Installation LangRag - Systeme RAG Local
echo ========================================
echo Installation LangRag - Systeme RAG Local
echo GMKtec EVO X2 - Windows 11
echo ========================================
echo.

REM === 1. Verification Python 3.11 ===
echo [1/7] Verification Python 3.11...
set PYTHON_PATH=C:\Users\flamingo\AppData\Local\Programs\Python\Python311\python.exe

if not exist "%PYTHON_PATH%" (
    echo [ERREUR] Python 3.11 non trouve a l'emplacement :
    echo %PYTHON_PATH%
    echo.
    echo Verifiez l'installation de Python 3.11
    pause
    exit /b 1
)

"%PYTHON_PATH%" --version
echo [OK] Python 3.11 detecte
echo.

REM === 2. Verification Visual Studio Build Tools ===
echo [2/7] Verification Visual Studio Build Tools...
where cl.exe >nul 2>&1
if ERRORLEVEL 1 (
    echo [ATTENTION] Visual Studio Build Tools non detecte
    echo.
    echo ChromaDB necessite la compilation C++ de hnswlib.
    echo.
    echo SOLUTION : Installer Visual Studio Build Tools 2022
    echo URL : https://visualstudio.microsoft.com/visual-cpp-build-tools/
    echo.
    echo Workload requis : "Desktop development with C++"
    echo Composants : MSVC v143, Windows 11 SDK
    echo.
    echo Voulez-vous continuer quand meme ? (O/N)
    set /p CONTINUE=
    if /i not "%CONTINUE%"=="O" (
        echo Installation annulee. Installez Build Tools et relancez.
        pause
        exit /b 1
    )
    echo [WARNING] Installation continue sans Build Tools (risque d'echec ChromaDB)
) else (
    echo [OK] Build Tools detecte
)
echo.

REM === 3. Creation environnement virtuel ===
echo [3/7] Creation environnement virtuel...
cd /d F:\AI-GPU-DEV\DEV\langRag
if exist venv_rag (
    echo [INFO] venv_rag existe deja, suppression...
    rmdir /s /q venv_rag
)

"%PYTHON_PATH%" -m venv venv_rag
if ERRORLEVEL 1 (
    echo [ERREUR] Echec creation venv
    pause
    exit /b 1
)

call venv_rag\Scripts\activate.bat
echo [OK] venv_rag cree et active
echo.

REM === 4. Mise a jour pip ===
echo [4/7] Mise a jour pip, setuptools, wheel...
python -m pip install --upgrade pip setuptools wheel
if ERRORLEVEL 1 (
    echo [WARNING] Erreur mise a jour pip (continue quand meme)
)
echo [OK] pip mis a jour
echo.

REM === 5. Installation dependances Python ===
echo [5/7] Installation dependances Python...
echo [INFO] Cela peut prendre 5-10 minutes...
echo.

pip install -r setup\requirements.txt

if ERRORLEVEL 1 (
    echo.
    echo [ERREUR] Installation dependances echouee
    echo.
    echo CAUSE PROBABLE : ChromaDB compilation C++ failed
    echo.
    echo SOLUTIONS :
    echo 1. Installer Visual Studio Build Tools 2022
    echo    https://visualstudio.microsoft.com/visual-cpp-build-tools/
    echo.
    echo 2. Tester wheels precompiles :
    echo    pip install --only-binary=:all: chromadb
    echo.
    echo 3. Utiliser Python 3.11 (pas 3.12/3.13)
    echo.
    pause
    exit /b 1
)
echo [OK] Toutes dependances installees
echo.

REM === 6. Test imports critiques ===
echo [6/7] Test imports critiques...
python -c "import chromadb; print('[OK] chromadb')"
if ERRORLEVEL 1 (
    echo [ERREUR] chromadb import failed
    pause
    exit /b 1
)

python -c "import langchain; print('[OK] langchain')"
if ERRORLEVEL 1 (
    echo [ERREUR] langchain import failed
    pause
    exit /b 1
)

python -c "import langgraph; print('[OK] langgraph')"
if ERRORLEVEL 1 (
    echo [ERREUR] langgraph import failed
    pause
    exit /b 1
)

python -c "import sentence_transformers; print('[OK] sentence-transformers')"
if ERRORLEVEL 1 (
    echo [ERREUR] sentence-transformers import failed
    pause
    exit /b 1
)
echo.

REM === 7. Telechargement modele nomic-embed ===
echo [7/7] Telechargement modele nomic-embed-text-v1.5...
echo [INFO] Premier telechargement ~500MB, cela peut prendre quelques minutes...
echo.

python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('nomic-ai/nomic-embed-text-v1.5', cache_folder='data/model_cache', trust_remote_code=True); print('[OK] Modele charge et cache')"

if ERRORLEVEL 1 (
    echo [WARNING] Echec telechargement modele (verifier connexion internet)
) else (
    echo [OK] Modele nomic-embed pret
)
echo.

echo ========================================
echo Installation TERMINEE avec SUCCES
echo ========================================
echo.
echo PROCHAINES ETAPES :
echo.
echo 1. Verifier LM Studio lance (serveur local actif)
echo    URL : http://localhost:1234
echo.
echo 2. Generer donnees test (optionnel) :
echo    python setup\generate_test_data.py
echo.
echo 3. Ingerer documents demo :
echo    python scripts\ingest_documents.py --input data\raw\demo --profile generic
echo.
echo 4. Lancer query RAG interactif :
echo    python scripts\query_rag.py --profile generic
echo.
echo OU utiliser le lancement rapide : run_demo.bat
echo.
pause
