@echo off
REM Ingestion corpus astrologique - Lancement rapide
REM Usage: Modifier le chemin INPUT_PATH ci-dessous puis exécuter

echo ========================================
echo  INGESTION CORPUS ASTROLOGIQUE
echo ========================================
echo.

REM === CONFIGURATION ===
REM Modifier ce chemin selon votre corpus
set INPUT_PATH=d:\Resultats\astro

REM Options
set RESET=--reset
REM Pour ajout incrémental (sans reset), commentez la ligne ci-dessus:
REM set RESET=

echo Corpus:       %INPUT_PATH%
echo Reset:        %RESET%
echo.

REM === ACTIVATION PERFORMANCE MODE ===
echo [1/2] Activation mode performance (32 threads)...
call setup\activate_performance.bat

REM === INGESTION ===
echo.
echo [2/2] Lancement ingestion...
echo.

python scripts\ingest_astrology_corpus.py --input "%INPUT_PATH%" %RESET%

echo.
echo ========================================
echo  INGESTION TERMINÉE
echo ========================================
echo.
echo Prochaine étape: Analyser un thème
echo   python scripts\analyze_astrology_chart.py --interactive
echo.
pause
