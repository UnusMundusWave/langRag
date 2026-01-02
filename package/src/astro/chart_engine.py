"""Moteur de graphiques astrologiques pour LangRag.

Point d'entrée principal pour générer des charts Western et Vedic.
Appelable depuis n'importe quel flow LangGraph.

Usage:
    from src.astro import AstrologyChartEngine, Granularity

    engine = AstrologyChartEngine()
    charts = engine.generate(
        name="Marie Dupont",
        birth_datetime=datetime(1990, 4, 15, 14, 30),
        latitude=48.8566,
        longitude=2.3522,
        timezone="Europe/Paris",
        granularity=Granularity.STANDARD
    )
"""

from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any
import logging

from src.astro.models.chart_data import (
    Granularity,
    ChartRequest,
    GeneratedChart,
    ChartType,
)

logger = logging.getLogger(__name__)


class AstrologyChartEngine:
    """Moteur principal de génération de graphiques astrologiques.

    Supporte Western (Kerykeion) et Vedic (Swiss Ephemeris).
    Génère des fichiers SVG et PNG pour intégration LaTeX.
    """

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        convert_to_png: bool = True,
        png_dpi: int = 150
    ):
        """Initialise le moteur de charts.

        Args:
            output_dir: Répertoire de sortie (défaut: data/charts)
            convert_to_png: Convertir automatiquement en PNG
            png_dpi: Résolution PNG (défaut: 150)
        """
        self.output_dir = Path(output_dir) if output_dir else Path("data/charts")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.convert_to_png = convert_to_png
        self.png_dpi = png_dpi

        # Vérifier disponibilité des backends
        self._check_backends()

        logger.info(f"AstrologyChartEngine initialisé (output: {self.output_dir})")

    def _check_backends(self) -> None:
        """Vérifie les backends disponibles."""
        from src.astro.western.kerykeion_charts import is_available as kerykeion_ok
        from src.astro.vedic.south_indian import is_available as vedic_ok
        from src.astro.converters.svg_converter import is_available as cairo_ok

        self._kerykeion_available = kerykeion_ok()
        self._vedic_available = vedic_ok()
        self._cairo_available = cairo_ok()

        if not self._kerykeion_available:
            logger.warning("Kerykeion non disponible - charts Western désactivés")
        if not self._vedic_available:
            logger.warning("SwissEph non disponible - charts Vedic désactivés")
        if not self._cairo_available:
            logger.warning("CairoSVG non disponible - conversion PNG désactivée")

    def generate(
        self,
        name: str,
        birth_datetime: datetime,
        latitude: float,
        longitude: float,
        timezone: str = "UTC",
        granularity: Granularity = Granularity.STANDARD
    ) -> List[GeneratedChart]:
        """Génère les graphiques astrologiques selon le niveau de granularité.

        Point d'entrée principal - appelable depuis LangGraph.

        Args:
            name: Nom du sujet
            birth_datetime: Date et heure de naissance
            latitude: Latitude de naissance
            longitude: Longitude de naissance
            timezone: Fuseau horaire (ex: "Europe/Paris")
            granularity: Niveau de détail souhaité

        Returns:
            Liste de GeneratedChart avec chemins SVG/PNG
        """
        request = ChartRequest(
            name=name,
            birth_datetime=birth_datetime,
            latitude=latitude,
            longitude=longitude,
            timezone=timezone,
            granularity=granularity
        )

        charts: List[GeneratedChart] = []

        # Générer selon la granularité
        if granularity in [Granularity.MINIMAL, Granularity.STANDARD, Granularity.COMPLETE]:
            charts.extend(self._generate_western(request))

        if granularity in [Granularity.VEDIC_BASIC, Granularity.VEDIC_FULL]:
            charts.extend(self._generate_vedic(request))

        # Convertir SVG en PNG si demandé
        if self.convert_to_png and self._cairo_available:
            self._convert_charts_to_png(charts)

        logger.info(f"Génération terminée: {len(charts)} charts")
        return charts

    def _generate_western(self, request: ChartRequest) -> List[GeneratedChart]:
        """Génère les charts Western selon la granularité."""
        if not self._kerykeion_available:
            logger.warning("Kerykeion non disponible - skip charts Western")
            return []

        from src.astro.western.kerykeion_charts import (
            generate_natal_wheel,
            generate_aspect_grid,
        )

        charts = []

        # Toujours: roue natale
        try:
            natal = generate_natal_wheel(request, self.output_dir)
            charts.append(natal)
        except Exception as e:
            logger.error(f"Erreur roue natale: {e}")

        # STANDARD et COMPLETE: grille aspects
        if request.granularity in [Granularity.STANDARD, Granularity.COMPLETE]:
            try:
                aspects = generate_aspect_grid(request, self.output_dir)
                charts.append(aspects)
            except Exception as e:
                logger.error(f"Erreur grille aspects: {e}")

        return charts

    def _generate_vedic(self, request: ChartRequest) -> List[GeneratedChart]:
        """Génère les charts Vedic selon la granularité."""
        if not self._vedic_available:
            logger.warning("SwissEph non disponible - skip charts Vedic")
            return []

        from src.astro.vedic.south_indian import (
            generate_rasi_chart,
            generate_navamsa_chart,
        )

        charts = []

        # Toujours: Rasi
        try:
            rasi = generate_rasi_chart(request, self.output_dir)
            charts.append(rasi)
        except Exception as e:
            logger.error(f"Erreur chart Rasi: {e}")

        # Toujours: Navamsa
        try:
            navamsa = generate_navamsa_chart(request, self.output_dir)
            charts.append(navamsa)
        except Exception as e:
            logger.error(f"Erreur chart Navamsa: {e}")

        # VEDIC_FULL: charts additionnels (à implémenter)
        if request.granularity == Granularity.VEDIC_FULL:
            # TODO: Ajouter Vargas (D2, D3, D10) et Dasha timeline
            pass

        return charts

    def _convert_charts_to_png(self, charts: List[GeneratedChart]) -> None:
        """Convertit tous les charts SVG en PNG."""
        from src.astro.converters.svg_converter import svg_to_png

        for chart in charts:
            if chart.svg_path and chart.svg_path.exists():
                try:
                    png_path = svg_to_png(
                        chart.svg_path,
                        dpi=self.png_dpi
                    )
                    chart.png_path = png_path
                    logger.debug(f"Converti: {chart.svg_path.name} -> {png_path.name}")
                except Exception as e:
                    logger.error(f"Erreur conversion PNG {chart.svg_path}: {e}")

    def generate_for_latex(
        self,
        name: str,
        birth_datetime: datetime,
        latitude: float,
        longitude: float,
        timezone: str = "UTC",
        granularity: Granularity = Granularity.STANDARD
    ) -> List[Dict[str, Any]]:
        """Génère des charts et retourne un format pour LaTeX.

        Args:
            Mêmes paramètres que generate()

        Returns:
            Liste de dicts avec png_path, caption, width_cm
        """
        charts = self.generate(
            name=name,
            birth_datetime=birth_datetime,
            latitude=latitude,
            longitude=longitude,
            timezone=timezone,
            granularity=granularity
        )

        latex_data = []
        for chart in charts:
            # Préférer PNG si disponible
            image_path = chart.png_path if chart.png_path else chart.svg_path
            if image_path and image_path.exists():
                latex_data.append({
                    "path": image_path,
                    "filename": image_path.name,
                    "caption": chart.caption,
                    "width_cm": chart.width_cm,
                    "chart_type": chart.chart_type.value
                })

        return latex_data

    @classmethod
    def check_installation(cls) -> Dict[str, Any]:
        """Vérifie l'installation et retourne un diagnostic.

        Returns:
            Dict avec status des backends
        """
        from src.astro.western.kerykeion_charts import is_available as kerykeion_ok
        from src.astro.vedic.south_indian import is_available as vedic_ok
        from src.astro.converters.svg_converter import check_cairo_installation

        cairo_status = check_cairo_installation()

        return {
            "kerykeion": kerykeion_ok(),
            "swisseph": vedic_ok(),
            "cairosvg": cairo_status["cairosvg_available"],
            "cairo_version": cairo_status.get("cairo_version"),
            "ready": kerykeion_ok() or vedic_ok(),
            "full_ready": kerykeion_ok() and vedic_ok() and cairo_status["cairosvg_available"]
        }


# ============================================================================
# Fonctions utilitaires
# ============================================================================

def generate_charts_simple(
    name: str,
    year: int,
    month: int,
    day: int,
    hour: int,
    minute: int,
    latitude: float,
    longitude: float,
    timezone: str = "UTC",
    western: bool = True,
    vedic: bool = False,
    output_dir: Optional[Path] = None
) -> List[GeneratedChart]:
    """Interface simplifiée pour génération de charts.

    Args:
        name: Nom du sujet
        year, month, day, hour, minute: Date/heure de naissance
        latitude, longitude: Coordonnées
        timezone: Fuseau horaire
        western: Générer charts Western
        vedic: Générer charts Vedic
        output_dir: Répertoire de sortie

    Returns:
        Liste de GeneratedChart
    """
    engine = AstrologyChartEngine(output_dir=output_dir)

    birth_dt = datetime(year, month, day, hour, minute)

    if western and vedic:
        granularity = Granularity.STANDARD  # Les deux
    elif vedic:
        granularity = Granularity.VEDIC_BASIC
    else:
        granularity = Granularity.STANDARD

    return engine.generate(
        name=name,
        birth_datetime=birth_dt,
        latitude=latitude,
        longitude=longitude,
        timezone=timezone,
        granularity=granularity
    )


# ============================================================================
# Test Module
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import tempfile

    print("=== Test AstrologyChartEngine ===\n")

    # Diagnostic installation
    status = AstrologyChartEngine.check_installation()
    print("Status backends:")
    for key, value in status.items():
        print(f"  {key}: {value}")

    if not status["ready"]:
        print("\nAUCUN backend disponible!")
        exit(1)

    print("\n--- Test génération ---\n")

    with tempfile.TemporaryDirectory() as tmpdir:
        engine = AstrologyChartEngine(output_dir=Path(tmpdir))

        # Test Western
        if status["kerykeion"]:
            print("Test Western (STANDARD):")
            charts = engine.generate(
                name="Test",
                birth_datetime=datetime(1990, 4, 15, 14, 30),
                latitude=48.8566,
                longitude=2.3522,
                timezone="Europe/Paris",
                granularity=Granularity.STANDARD
            )
            for c in charts:
                print(f"  - {c.chart_type.value}: {c.caption}")
                print(f"    SVG: {c.svg_path.exists() if c.svg_path else 'N/A'}")
                print(f"    PNG: {c.png_path.exists() if c.png_path else 'N/A'}")

        # Test Vedic
        if status["swisseph"]:
            print("\nTest Vedic (VEDIC_BASIC):")
            charts_v = engine.generate(
                name="Test",
                birth_datetime=datetime(1990, 4, 15, 14, 30),
                latitude=48.8566,
                longitude=2.3522,
                timezone="Europe/Paris",
                granularity=Granularity.VEDIC_BASIC
            )
            for c in charts_v:
                print(f"  - {c.chart_type.value}: {c.caption}")
                print(f"    SVG: {c.svg_path.exists() if c.svg_path else 'N/A'}")

        # Test format LaTeX
        print("\nTest format LaTeX:")
        latex_data = engine.generate_for_latex(
            name="Test",
            birth_datetime=datetime(1990, 4, 15, 14, 30),
            latitude=48.8566,
            longitude=2.3522,
            timezone="Europe/Paris"
        )
        for item in latex_data:
            print(f"  - {item['filename']}: {item['caption']} ({item['width_cm']}cm)")

    print("\n=== Test terminé ===")
