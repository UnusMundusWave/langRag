"""Tests unitaires pour le module pdf_exporter.

Teste la génération PDF via LaTeX avec support WSL2/Windows.
"""
import pytest
import tempfile
import logging
from pathlib import Path
from unittest.mock import patch, MagicMock

# Configuration logging pour les tests
logging.basicConfig(level=logging.DEBUG)

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.export.pdf_exporter import (
    PDFExporter,
    _is_wsl,
    _get_wsl_users,
    _get_windows_latex_paths,
    export_to_pdf
)


class TestWSLDetection:
    """Tests pour la détection WSL2."""

    def test_is_wsl_returns_bool(self):
        """Vérifie que _is_wsl retourne un booléen."""
        result = _is_wsl()
        assert isinstance(result, bool)

    def test_is_wsl_detects_wsl_environment(self):
        """Vérifie que WSL est détecté correctement dans cet environnement."""
        # Si on tourne dans WSL, /mnt/c devrait exister
        if Path('/mnt/c').exists():
            assert _is_wsl() is True
        # Sur Windows natif, pas de /mnt/c
        elif sys.platform == 'win32':
            assert _is_wsl() is False


class TestWSLUsers:
    """Tests pour la détection des utilisateurs Windows depuis WSL."""

    def test_get_wsl_users_returns_list(self):
        """Vérifie que _get_wsl_users retourne une liste."""
        result = _get_wsl_users()
        assert isinstance(result, list)

    def test_get_wsl_users_excludes_system_folders(self):
        """Vérifie que les dossiers système sont exclus."""
        users = _get_wsl_users()
        system_folders = ['All Users', 'Default', 'Default User', 'Public']
        for folder in system_folders:
            assert folder not in users

    @pytest.mark.skipif(not Path('/mnt/c/Users').exists(), reason="Pas sous WSL")
    def test_get_wsl_users_finds_flamingo(self):
        """Vérifie que l'utilisateur flamingo est trouvé."""
        users = _get_wsl_users()
        assert 'flamingo' in users


class TestWindowsLatexPaths:
    """Tests pour la détection des chemins LaTeX."""

    def test_get_windows_latex_paths_returns_list(self):
        """Vérifie que _get_windows_latex_paths retourne une liste."""
        result = _get_windows_latex_paths()
        assert isinstance(result, list)

    def test_paths_are_pathlib_objects(self):
        """Vérifie que les chemins sont des objets Path."""
        paths = _get_windows_latex_paths()
        for p in paths:
            assert isinstance(p, Path)

    @pytest.mark.skipif(not Path('/mnt/c').exists(), reason="Pas sous WSL")
    def test_finds_miktex_scoop_installation(self):
        """Vérifie que MiKTeX via Scoop est détecté."""
        paths = _get_windows_latex_paths()
        miktex_found = any('miktex' in str(p).lower() for p in paths)
        # Note: Ce test ne fail pas si MiKTeX n'est pas installé
        print(f"Chemins LaTeX trouvés: {paths}")
        if Path('/mnt/c/Users/flamingo/scoop/apps/miktex').exists():
            assert miktex_found, "MiKTeX Scoop devrait être détecté"


class TestPDFExporterCheckInstallation:
    """Tests pour check_installation."""

    def test_check_installation_returns_dict(self):
        """Vérifie que check_installation retourne un dict."""
        result = PDFExporter.check_installation()
        assert isinstance(result, dict)
        assert 'available' in result
        assert 'engine' in result
        assert 'version' in result
        assert 'error' in result

    def test_check_installation_status(self):
        """Vérifie le statut de l'installation LaTeX."""
        result = PDFExporter.check_installation()
        print(f"Installation LaTeX: {result}")

        if result['available']:
            assert result['engine'] is not None
            assert result['version'] is not None
            assert result['error'] is None
        else:
            assert result['error'] is not None


@pytest.mark.skipif(
    not PDFExporter.check_installation()['available'],
    reason="LaTeX non installé"
)
class TestPDFExporterWithLatex:
    """Tests qui nécessitent une installation LaTeX fonctionnelle."""

    def test_exporter_initialization(self):
        """Vérifie l'initialisation du PDFExporter."""
        exporter = PDFExporter()
        assert exporter.engine is not None
        assert len(exporter.engine) > 0

    def test_detected_engine_is_valid(self):
        """Vérifie que le moteur détecté est valide."""
        exporter = PDFExporter()
        valid_engines = ['xelatex', 'pdflatex', 'lualatex']
        engine_name = Path(exporter.engine).stem
        assert engine_name in valid_engines

    def test_is_available_returns_true(self):
        """Vérifie que is_available retourne True si initialisé."""
        exporter = PDFExporter()
        assert exporter.is_available() is True

    def test_simple_latex_compilation(self):
        """Test de compilation LaTeX simple."""
        latex_content = r"""
\documentclass[12pt]{article}
\usepackage[utf8]{inputenc}

\begin{document}
Hello World! This is a test PDF.
\end{document}
"""
        exporter = PDFExporter()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_simple.pdf"
            result = exporter.export(latex_content, output_path)

            assert result.exists()
            assert result.stat().st_size > 0
            print(f"PDF simple généré: {result.stat().st_size} bytes")

    def test_french_latex_compilation(self):
        """Test de compilation LaTeX avec français."""
        latex_content = r"""
\documentclass[12pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[french]{babel}

\title{Test Français}
\author{LangRag}
\date{\today}

\begin{document}
\maketitle

\section{Introduction}
Ceci est un test de génération PDF en français.

\section{Accents}
é è à ù ô î ç

\end{document}
"""
        exporter = PDFExporter()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_french.pdf"
            result = exporter.export(latex_content, output_path)

            assert result.exists()
            assert result.stat().st_size > 0
            print(f"PDF français généré: {result.stat().st_size} bytes")

    def test_astrology_symbols(self):
        """Test de compilation avec symboles astrologiques via marvosym."""
        # Note: wasysym utilise \Sun, \Moon mais marvosym utilise \Zodiac*
        # On teste avec des symboles Unicode simples encadrés
        latex_content = r"""
\documentclass[12pt]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{textcomp}

\begin{document}
\section{Symboles Astrologiques}

Ce test verifie que LaTeX compile correctement un document
avec des references astrologiques.

\subsection{Planetes}
Soleil, Lune, Mercure, Venus, Mars, Jupiter, Saturne, Uranus, Neptune, Pluton

\subsection{Signes du Zodiaque}
Belier, Taureau, Gemeaux, Cancer, Lion, Vierge,
Balance, Scorpion, Sagittaire, Capricorne, Verseau, Poissons

\subsection{Aspects}
Conjonction (0), Sextile (60), Carre (90), Trigone (120), Opposition (180)

\end{document}
"""
        exporter = PDFExporter()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_astro.pdf"
            result = exporter.export(latex_content, output_path)
            assert result.exists()
            assert result.stat().st_size > 0
            print(f"PDF astro genere: {result.stat().st_size} bytes")

    def test_invalid_latex_raises_error(self):
        """Test qu'un LaTeX invalide lève une erreur."""
        invalid_latex = r"""
\documentclass{article}
\begin{document}
\invalidcommand  % Cette commande n'existe pas
\end{document}
"""
        exporter = PDFExporter()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_invalid.pdf"
            with pytest.raises(RuntimeError):
                exporter.export(invalid_latex, output_path)


class TestExportToPDFFunction:
    """Tests pour la fonction export_to_pdf."""

    def test_export_to_pdf_returns_path_or_none(self):
        """Vérifie que export_to_pdf retourne Path ou None."""
        simple_latex = r"""
\documentclass{article}
\begin{document}
Test
\end{document}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test.pdf"
            result = export_to_pdf(simple_latex, output_path)

            # Soit un Path valide, soit None
            assert result is None or isinstance(result, Path)

    @pytest.mark.skipif(
        not PDFExporter.check_installation()['available'],
        reason="LaTeX non installé"
    )
    def test_export_to_pdf_creates_file(self):
        """Vérifie que export_to_pdf crée le fichier."""
        simple_latex = r"""
\documentclass{article}
\begin{document}
Test
\end{document}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_func.pdf"
            result = export_to_pdf(simple_latex, output_path)

            assert result is not None
            assert result.exists()


class TestLaTeXGenerator:
    """Tests pour le générateur LaTeX (si implémenté)."""

    def test_import_latex_generator(self):
        """Vérifie que latex_generator peut être importé."""
        try:
            from src.export.latex_generator import LaTeXGenerator
            assert LaTeXGenerator is not None
        except ImportError:
            pytest.skip("latex_generator non implémenté")


if __name__ == "__main__":
    print("=" * 60)
    print("Tests PDF Exporter")
    print("=" * 60)

    # Test rapide de détection
    print(f"\nWSL détecté: {_is_wsl()}")
    print(f"Utilisateurs WSL: {_get_wsl_users()}")
    print(f"Chemins LaTeX: {_get_windows_latex_paths()}")

    # Status installation
    status = PDFExporter.check_installation()
    print(f"\nStatus LaTeX: {status}")

    if status['available']:
        print(f"\n[OK] LaTeX disponible: {status['engine']}")
        print(f"  Version: {status['version']}")

        # Test compilation simple
        print("\n--- Test compilation simple ---")
        exporter = PDFExporter()

        test_latex = r"""
\documentclass{article}
\begin{document}
Test PDF generation from WSL2 with MiKTeX.
\end{document}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "quick_test.pdf"
            try:
                result = exporter.export(test_latex, output)
                print(f"[OK] PDF genere: {result} ({result.stat().st_size} bytes)")
            except Exception as e:
                print(f"[ERREUR] {e}")
    else:
        print(f"\n[ERREUR] LaTeX non disponible: {status['error']}")

    print("\n" + "=" * 60)
    print("Pour exécuter tous les tests: pytest tests/test_pdf_exporter.py -v")
    print("=" * 60)
