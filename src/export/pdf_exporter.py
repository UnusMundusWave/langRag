"""Export PDF via compilation LaTeX.

Compile un document LaTeX en PDF professionnel.
Requiert une installation LaTeX (TeX Live ou MiKTeX).

Usage:
    from src.export.pdf_exporter import PDFExporter

    exporter = PDFExporter()
    pdf_path = exporter.export(latex_content, Path("output/report.pdf"))
"""
import subprocess
import tempfile
import shutil
from pathlib import Path
from typing import Optional, List
import logging
import os
import sys

logger = logging.getLogger(__name__)


def _is_wsl() -> bool:
    """Détecte si on tourne sous WSL (Windows Subsystem for Linux)."""
    # Méthode 1: Vérifier /proc/version
    try:
        with open('/proc/version', 'r') as f:
            version = f.read().lower()
            if 'microsoft' in version or 'wsl' in version:
                return True
    except (FileNotFoundError, PermissionError):
        pass

    # Méthode 2: Vérifier que /mnt/c existe
    if Path('/mnt/c').exists():
        return True

    return False


def _get_wsl_users() -> List[str]:
    """Retourne les noms d'utilisateurs Windows depuis WSL."""
    users = []
    users_dir = Path('/mnt/c/Users')

    if users_dir.exists():
        for user_dir in users_dir.iterdir():
            if user_dir.is_dir() and user_dir.name not in [
                'All Users', 'Default', 'Default User', 'Public', 'desktop.ini'
            ]:
                users.append(user_dir.name)

    return users


def _get_windows_latex_paths() -> List[Path]:
    """Retourne les chemins Windows où LaTeX peut être installé.

    Supporte à la fois Windows natif et WSL2.
    """
    paths = []
    is_wsl = _is_wsl()

    if is_wsl:
        # === Mode WSL2 ===
        logger.debug("Détection WSL2 - utilisation des chemins /mnt/c/...")

        # MiKTeX via Scoop pour chaque utilisateur
        for username in _get_wsl_users():
            scoop_miktex = Path(f'/mnt/c/Users/{username}/scoop/apps/miktex/current/texmfs/install/miktex/bin/x64')
            if scoop_miktex.exists():
                logger.debug(f"MiKTeX Scoop trouvé: {scoop_miktex}")
                paths.append(scoop_miktex)

        # MiKTeX standard installation
        miktex_standard = Path('/mnt/c/Program Files/MiKTeX/miktex/bin/x64')
        if miktex_standard.exists():
            paths.append(miktex_standard)

        # TeX Live
        texlive_base = Path('/mnt/c/texlive')
        if texlive_base.exists():
            years = sorted([d for d in texlive_base.iterdir() if d.is_dir() and d.name.isdigit()], reverse=True)
            if years:
                texlive_bin = years[0] / 'bin' / 'win64'
                if texlive_bin.exists():
                    paths.append(texlive_bin)
                # Essayer aussi win32
                texlive_bin32 = years[0] / 'bin' / 'win32'
                if texlive_bin32.exists():
                    paths.append(texlive_bin32)
    else:
        # === Mode Windows natif ===
        # MiKTeX via Scoop
        user_home = os.environ.get('USERPROFILE', '')
        if user_home:
            scoop_miktex = Path(user_home) / "scoop" / "apps" / "miktex" / "current" / "texmfs" / "install" / "miktex" / "bin" / "x64"
            if scoop_miktex.exists():
                paths.append(scoop_miktex)

        # MiKTeX standard installation
        program_files = os.environ.get('ProgramFiles', 'C:\\Program Files')
        miktex_standard = Path(program_files) / "MiKTeX" / "miktex" / "bin" / "x64"
        if miktex_standard.exists():
            paths.append(miktex_standard)

        # TeX Live
        texlive_base = Path("C:/texlive")
        if texlive_base.exists():
            years = sorted([d for d in texlive_base.iterdir() if d.is_dir() and d.name.isdigit()], reverse=True)
            if years:
                texlive_bin = years[0] / "bin" / "win32"
                if texlive_bin.exists():
                    paths.append(texlive_bin)

    return paths


class PDFExporter:
    """Compile LaTeX en PDF."""

    # Moteurs LaTeX supportés (par ordre de préférence)
    SUPPORTED_ENGINES = ["xelatex", "pdflatex", "lualatex"]

    def __init__(self, latex_engine: Optional[str] = None):
        """Initialise l'exporteur PDF.

        Args:
            latex_engine: Moteur LaTeX à utiliser (xelatex, pdflatex, lualatex)
                         Si None, détecte automatiquement

        Raises:
            RuntimeError: Si aucun moteur LaTeX n'est trouvé
        """
        self.engine = latex_engine or self._detect_engine()
        self._verify_installation()

        logger.info(f"PDFExporter initialisé avec {self.engine}")

    def _detect_engine(self) -> str:
        """Détecte le moteur LaTeX disponible.

        Returns:
            Nom du moteur trouvé (peut être un chemin complet sur Windows)

        Raises:
            RuntimeError: Si aucun moteur n'est installé
        """
        # D'abord, essayer les commandes dans le PATH
        for engine in self.SUPPORTED_ENGINES:
            try:
                result = subprocess.run(
                    [engine, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=10
                )
                if result.returncode == 0:
                    logger.debug(f"Moteur détecté dans PATH: {engine}")
                    return engine
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue

        # Sur Windows ou WSL2, chercher dans les chemins d'installation courants
        if sys.platform == "win32" or _is_wsl():
            windows_paths = _get_windows_latex_paths()
            logger.debug(f"Chemins LaTeX détectés: {windows_paths}")
            for latex_dir in windows_paths:
                for engine in self.SUPPORTED_ENGINES:
                    engine_path = latex_dir / f"{engine}.exe"
                    if engine_path.exists():
                        try:
                            result = subprocess.run(
                                [str(engine_path), "--version"],
                                capture_output=True,
                                text=True,
                                timeout=10
                            )
                            if result.returncode == 0:
                                logger.debug(f"Moteur détecté: {engine_path}")
                                return str(engine_path)
                        except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as e:
                            logger.debug(f"Échec test {engine_path}: {e}")
                            continue

        raise RuntimeError(
            "LaTeX non installé. Installez TeX Live:\n"
            "  Ubuntu/WSL: sudo apt-get install texlive-latex-recommended "
            "texlive-fonts-recommended texlive-lang-french texlive-xetex\n"
            "  Windows: scoop install miktex ou https://miktex.org/"
        )

    def _verify_installation(self) -> None:
        """Vérifie que le moteur LaTeX fonctionne."""
        try:
            result = subprocess.run(
                [self.engine, "--version"],
                capture_output=True,
                text=True,
                timeout=10
            )
            if result.returncode != 0:
                raise RuntimeError(f"{self.engine} ne fonctionne pas correctement")

            # Extraire version
            version_line = result.stdout.split('\n')[0] if result.stdout else "unknown"
            logger.info(f"LaTeX vérifié: {version_line}")

        except FileNotFoundError:
            raise RuntimeError(f"Moteur LaTeX '{self.engine}' non trouvé")
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"Timeout lors de la vérification de {self.engine}")

    def export(
        self,
        latex_content: str,
        output_path: Path,
        keep_temp: bool = False,
        chart_files: list = None
    ) -> Path:
        """Compile LaTeX en PDF.

        Args:
            latex_content: Code LaTeX complet
            output_path: Chemin du PDF de sortie
            keep_temp: Garder les fichiers temporaires (debug)
            chart_files: Liste de chemins vers les fichiers graphiques (SVG/PNG)

        Returns:
            Chemin du PDF généré

        Raises:
            RuntimeError: Si la compilation échoue
        """
        output_path = Path(output_path)

        # Créer répertoire temporaire
        tmpdir_obj = tempfile.TemporaryDirectory()
        tmpdir = Path(tmpdir_obj.name)

        try:
            # Copier les graphiques dans le répertoire temporaire
            # Note: XeLaTeX ne peut pas inclure les SVG directement, seulement PNG/PDF/JPG
            if chart_files:
                charts_dir = tmpdir / "charts"
                charts_dir.mkdir(exist_ok=True)
                included_charts = 0
                skipped_svg = 0
                for chart_path in chart_files:
                    chart_path = Path(chart_path)
                    if chart_path.exists():
                        # Vérifier si c'est un SVG (non supporté par XeLaTeX)
                        if chart_path.suffix.lower() == '.svg':
                            skipped_svg += 1
                            logger.warning(f"Chart SVG ignoré (non supporté): {chart_path.name}")
                            continue
                        dest = charts_dir / chart_path.name
                        shutil.copy(chart_path, dest)
                        included_charts += 1
                        logger.debug(f"Chart copié: {chart_path.name}")

                if skipped_svg > 0:
                    logger.warning(
                        f"{skipped_svg} chart(s) SVG ignoré(s). "
                        "Installez Cairo pour la conversion: "
                        "pip install cairosvg && sudo apt install libcairo2-dev"
                    )

            # Écrire fichier .tex
            tex_file = tmpdir / "report.tex"
            tex_file.write_text(latex_content, encoding="utf-8")
            logger.debug(f"Fichier TeX écrit: {tex_file}")

            # Compiler (2 passes pour TOC et références)
            for pass_num in range(2):
                logger.info(f"Compilation LaTeX - passe {pass_num + 1}/2...")

                result = subprocess.run(
                    [
                        self.engine,
                        "-interaction=nonstopmode",
                        "-halt-on-error",
                        "-output-directory", str(tmpdir),
                        str(tex_file)
                    ],
                    capture_output=True,
                    text=True,
                    cwd=str(tmpdir),
                    timeout=120  # 2 minutes max par passe
                )

                if result.returncode != 0 and pass_num == 1:
                    # Erreur à la deuxième passe = échec réel
                    log_file = tmpdir / "report.log"
                    log_content = ""
                    if log_file.exists():
                        log_content = log_file.read_text(encoding="utf-8", errors="replace")
                        # Extraire les erreurs
                        error_lines = [
                            line for line in log_content.split('\n')
                            if line.startswith('!') or 'Error' in line
                        ]
                        error_summary = '\n'.join(error_lines[-10:])  # 10 dernières erreurs
                    else:
                        error_summary = result.stderr or result.stdout

                    logger.error(f"Compilation LaTeX échouée:\n{error_summary}")

                    if keep_temp:
                        # Copier les fichiers temp pour debug
                        debug_dir = output_path.parent / "latex_debug"
                        debug_dir.mkdir(parents=True, exist_ok=True)
                        for f in tmpdir.iterdir():
                            shutil.copy(f, debug_dir)
                        logger.info(f"Fichiers debug copiés dans {debug_dir}")

                    raise RuntimeError(
                        f"Compilation LaTeX échouée. Erreurs:\n{error_summary[:1000]}"
                    )

            # Vérifier que le PDF a été généré
            pdf_file = tmpdir / "report.pdf"
            if not pdf_file.exists():
                raise RuntimeError("PDF non généré (fichier report.pdf manquant)")

            # Copier PDF vers destination
            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(pdf_file, output_path)

            # Obtenir taille du fichier
            pdf_size = output_path.stat().st_size
            logger.info(f"PDF généré: {output_path} ({pdf_size / 1024:.1f} KB)")

            return output_path

        except subprocess.TimeoutExpired:
            raise RuntimeError("Timeout lors de la compilation LaTeX (>2 min)")

        finally:
            if not keep_temp:
                tmpdir_obj.cleanup()

    def is_available(self) -> bool:
        """Vérifie si l'export PDF est disponible.

        Returns:
            True si LaTeX est installé et fonctionnel
        """
        try:
            self._verify_installation()
            return True
        except RuntimeError:
            return False

    @classmethod
    def check_installation(cls) -> dict:
        """Vérifie l'installation LaTeX et retourne un diagnostic.

        Returns:
            Dict avec status et détails
        """
        result = {
            "available": False,
            "engine": None,
            "version": None,
            "error": None
        }

        # Chercher dans le PATH
        for engine in cls.SUPPORTED_ENGINES:
            try:
                proc = subprocess.run(
                    [engine, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=10
                )
                if proc.returncode == 0:
                    result["available"] = True
                    result["engine"] = engine
                    result["version"] = proc.stdout.split('\n')[0]
                    return result
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue

        # Sur Windows ou WSL2, chercher dans les chemins d'installation courants
        if sys.platform == "win32" or _is_wsl():
            windows_paths = _get_windows_latex_paths()
            for latex_dir in windows_paths:
                for engine in cls.SUPPORTED_ENGINES:
                    engine_path = latex_dir / f"{engine}.exe"
                    if engine_path.exists():
                        try:
                            proc = subprocess.run(
                                [str(engine_path), "--version"],
                                capture_output=True,
                                text=True,
                                timeout=10
                            )
                            if proc.returncode == 0:
                                result["available"] = True
                                result["engine"] = str(engine_path)
                                result["version"] = proc.stdout.split('\n')[0]
                                return result
                        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
                            continue

        result["error"] = (
            "LaTeX non installé. Instructions:\n"
            "  Ubuntu/WSL: sudo apt-get install texlive-latex-recommended "
            "texlive-fonts-recommended texlive-lang-french texlive-xetex\n"
            "  Windows: scoop install miktex ou https://miktex.org/"
        )
        return result


# ============================================================================
# Fonction utilitaire pour export simple
# ============================================================================

def export_to_pdf(
    latex_content: str,
    output_path: Path,
    engine: Optional[str] = None
) -> Optional[Path]:
    """Export simple vers PDF.

    Args:
        latex_content: Code LaTeX
        output_path: Chemin de sortie
        engine: Moteur LaTeX (optionnel)

    Returns:
        Chemin du PDF ou None si échec
    """
    try:
        exporter = PDFExporter(latex_engine=engine)
        return exporter.export(latex_content, output_path)
    except RuntimeError as e:
        logger.error(f"Export PDF échoué: {e}")
        return None


# ============================================================================
# Test Module
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=== Test PDFExporter ===\n")

    # Vérifier installation
    status = PDFExporter.check_installation()
    print(f"Status LaTeX: {status}")

    if not status["available"]:
        print(f"\nErreur: {status['error']}")
        print("\n=== Test interrompu (LaTeX non disponible) ===")
        exit(1)

    # Test simple
    exporter = PDFExporter()

    # Document LaTeX minimal
    latex_test = r"""
\documentclass[12pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[french]{babel}

\title{Test PDF Export}
\author{LangRag}
\date{\today}

\begin{document}
\maketitle

\section{Introduction}
Ceci est un test de génération PDF.

\section{Contenu}
Le système fonctionne correctement.

\end{document}
"""

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "test_output.pdf"

        try:
            result = exporter.export(latex_test, output_path)
            print(f"\nPDF généré avec succès: {result}")
            print(f"Taille: {result.stat().st_size / 1024:.1f} KB")
        except RuntimeError as e:
            print(f"\nErreur: {e}")

    print("\n=== Test terminé ===")
