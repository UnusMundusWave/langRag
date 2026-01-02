@echo off
REM Installation support EPUB pour profil Astrologue
REM Installation packages: ebooklib, unstructured

echo ========================================
echo  INSTALLATION SUPPORT EPUB
echo ========================================
echo.

echo [1/2] Activation venv...
call venv_rag\Scripts\activate.bat

echo.
echo [2/2] Installation packages EPUB...
echo.

REM ebooklib pour lire fichiers EPUB
pip install ebooklib==0.18

echo.

REM unstructured requis par UnstructuredEPubLoader
pip install "unstructured>=0.10.0"

echo.
echo ========================================
echo  INSTALLATION TERMINEE
echo ========================================
echo.
echo Support EPUB active - Formats disponibles:
echo   - PDF (.pdf)
echo   - EPUB (.epub)  <- NOUVEAU
echo   - Texte (.txt)
echo   - Markdown (.md)
echo.
echo Vous pouvez maintenant ingerer des EPUBs astrologiques:
echo   python scripts\ingest_astrology_corpus.py --input "d:\Resultats\astro" --reset
echo.
pause
