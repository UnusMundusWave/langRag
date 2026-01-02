"""Convertisseur SVG vers PNG/PDF.

Supporte deux backends:
1. CairoSVG (requiert Cairo)
2. Inkscape (fallback, plus lent mais fiable sur Windows)

Priorité: CairoSVG > Inkscape
"""

from pathlib import Path
from typing import Optional
import logging
import subprocess
import shutil

logger = logging.getLogger(__name__)

# Import conditionnel de cairosvg
CAIROSVG_AVAILABLE = False
try:
    import cairosvg
    CAIROSVG_AVAILABLE = True
except (ImportError, OSError) as e:
    logger.debug(f"cairosvg non disponible: {e}")

# Vérifier Inkscape comme fallback
INKSCAPE_PATH = shutil.which("inkscape")
INKSCAPE_AVAILABLE = INKSCAPE_PATH is not None
if INKSCAPE_AVAILABLE:
    logger.debug(f"Inkscape disponible: {INKSCAPE_PATH}")
else:
    logger.debug("Inkscape non trouvé dans PATH")

# Au moins un convertisseur disponible?
if not CAIROSVG_AVAILABLE and not INKSCAPE_AVAILABLE:
    logger.warning("Aucun convertisseur SVG disponible (ni CairoSVG ni Inkscape)")


def svg_to_png(
    svg_path: Path,
    png_path: Optional[Path] = None,
    dpi: int = 150,
    width: Optional[int] = None,
    height: Optional[int] = None
) -> Path:
    """Convertit un fichier SVG en PNG.

    Utilise CairoSVG si disponible, sinon Inkscape.

    Args:
        svg_path: Chemin du fichier SVG source
        png_path: Chemin de sortie PNG (défaut: même nom avec .png)
        dpi: Résolution en DPI (défaut: 150)
        width: Largeur en pixels (optionnel)
        height: Hauteur en pixels (optionnel)

    Returns:
        Chemin du fichier PNG généré

    Raises:
        RuntimeError: Si aucun convertisseur n'est disponible
        FileNotFoundError: Si le SVG n'existe pas
    """
    svg_path = Path(svg_path)
    if not svg_path.exists():
        raise FileNotFoundError(f"SVG introuvable: {svg_path}")

    if png_path is None:
        png_path = svg_path.with_suffix(".png")
    png_path = Path(png_path)

    # Créer le répertoire si nécessaire
    png_path.parent.mkdir(parents=True, exist_ok=True)

    # Essayer CairoSVG d'abord
    if CAIROSVG_AVAILABLE:
        kwargs = {
            "url": str(svg_path),
            "write_to": str(png_path),
            "dpi": dpi,
        }
        if width:
            kwargs["output_width"] = width
        if height:
            kwargs["output_height"] = height

        cairosvg.svg2png(**kwargs)
        logger.debug(f"SVG converti via CairoSVG: {svg_path} -> {png_path}")
        return png_path

    # Fallback Inkscape
    if INKSCAPE_AVAILABLE:
        return _svg_to_png_inkscape(svg_path, png_path, dpi, width, height)

    raise RuntimeError(
        "Aucun convertisseur SVG disponible. Options:\n"
        "  1. Installer CairoSVG + Cairo:\n"
        "     pip install cairosvg\n"
        "     Ubuntu: sudo apt install libcairo2-dev\n"
        "  2. Installer Inkscape:\n"
        "     Windows: scoop install inkscape\n"
        "     Ubuntu: sudo apt install inkscape"
    )


def _svg_to_png_inkscape(
    svg_path: Path,
    png_path: Path,
    dpi: int = 150,
    width: Optional[int] = None,
    height: Optional[int] = None
) -> Path:
    """Convertit SVG en PNG via Inkscape CLI.

    Args:
        svg_path: Chemin du fichier SVG
        png_path: Chemin de sortie PNG
        dpi: Résolution
        width/height: Dimensions optionnelles

    Returns:
        Chemin du PNG généré
    """
    cmd = [
        INKSCAPE_PATH,
        str(svg_path),
        "--export-type=png",
        f"--export-filename={png_path}",
        f"--export-dpi={dpi}",
    ]

    if width:
        cmd.append(f"--export-width={width}")
    if height:
        cmd.append(f"--export-height={height}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60
        )
        if result.returncode != 0:
            logger.error(f"Inkscape error: {result.stderr}")
            raise RuntimeError(f"Inkscape conversion failed: {result.stderr}")

        logger.debug(f"SVG converti via Inkscape: {svg_path} -> {png_path}")
        return png_path

    except subprocess.TimeoutExpired:
        raise RuntimeError("Inkscape timeout (>60s)")


def svg_to_pdf(
    svg_path: Path,
    pdf_path: Optional[Path] = None,
    dpi: int = 150
) -> Path:
    """Convertit un fichier SVG en PDF.

    Utilise CairoSVG si disponible, sinon Inkscape.

    Args:
        svg_path: Chemin du fichier SVG source
        pdf_path: Chemin de sortie PDF (défaut: même nom avec .pdf)
        dpi: Résolution en DPI

    Returns:
        Chemin du fichier PDF généré
    """
    svg_path = Path(svg_path)
    if not svg_path.exists():
        raise FileNotFoundError(f"SVG introuvable: {svg_path}")

    if pdf_path is None:
        pdf_path = svg_path.with_suffix(".pdf")
    pdf_path = Path(pdf_path)

    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    # Essayer CairoSVG d'abord
    if CAIROSVG_AVAILABLE:
        cairosvg.svg2pdf(
            url=str(svg_path),
            write_to=str(pdf_path),
            dpi=dpi
        )
        logger.debug(f"SVG converti en PDF via CairoSVG: {svg_path} -> {pdf_path}")
        return pdf_path

    # Fallback Inkscape
    if INKSCAPE_AVAILABLE:
        return _svg_to_pdf_inkscape(svg_path, pdf_path, dpi)

    raise RuntimeError("Aucun convertisseur SVG disponible")


def _svg_to_pdf_inkscape(
    svg_path: Path,
    pdf_path: Path,
    dpi: int = 150
) -> Path:
    """Convertit SVG en PDF via Inkscape CLI."""
    cmd = [
        INKSCAPE_PATH,
        str(svg_path),
        "--export-type=pdf",
        f"--export-filename={pdf_path}",
        f"--export-dpi={dpi}",
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60
        )
        if result.returncode != 0:
            raise RuntimeError(f"Inkscape PDF conversion failed: {result.stderr}")

        logger.debug(f"SVG converti en PDF via Inkscape: {svg_path} -> {pdf_path}")
        return pdf_path

    except subprocess.TimeoutExpired:
        raise RuntimeError("Inkscape timeout (>60s)")


def is_available() -> bool:
    """Vérifie si la conversion SVG est disponible."""
    return CAIROSVG_AVAILABLE or INKSCAPE_AVAILABLE


def get_backend() -> str:
    """Retourne le nom du backend de conversion actif."""
    if CAIROSVG_AVAILABLE:
        return "cairosvg"
    elif INKSCAPE_AVAILABLE:
        return "inkscape"
    else:
        return "none"


def check_cairo_installation() -> dict:
    """Diagnostic de l'installation Cairo.

    Returns:
        Dict avec status et détails
    """
    result = {
        "cairosvg_available": CAIROSVG_AVAILABLE,
        "cairo_version": None,
        "error": None
    }

    if CAIROSVG_AVAILABLE:
        try:
            import cairo
            result["cairo_version"] = cairo.cairo_version_string()
        except ImportError:
            result["cairo_version"] = "unknown (pycairo not installed)"
    else:
        result["error"] = (
            "cairosvg non installé. Instructions:\n"
            "  pip install cairosvg\n"
            "  Ubuntu/WSL: sudo apt-get install libcairo2-dev\n"
            "  Windows: GTK+ runtime"
        )

    return result


# ============================================================================
# Test Module
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)

    print("=== Test SVG Converter ===\n")

    status = check_cairo_installation()
    print(f"Status: {status}")

    if not status["cairosvg_available"]:
        print(f"\nErreur: {status['error']}")
    else:
        print(f"Cairo version: {status['cairo_version']}")

        # Test avec un SVG simple
        test_svg = """<?xml version="1.0" encoding="UTF-8"?>
<svg width="100" height="100" xmlns="http://www.w3.org/2000/svg">
  <circle cx="50" cy="50" r="40" fill="blue"/>
  <text x="50" y="55" text-anchor="middle" fill="white">Test</text>
</svg>"""

        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            svg_path = Path(tmpdir) / "test.svg"
            svg_path.write_text(test_svg)

            png_path = svg_to_png(svg_path)
            print(f"\nPNG généré: {png_path}")
            print(f"Taille: {png_path.stat().st_size} bytes")

    print("\n=== Test terminé ===")
