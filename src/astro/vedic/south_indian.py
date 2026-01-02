"""Génération de charts Vedic style Sud Indien (SVG).

Le style Sud Indien utilise une grille 3x3 où chaque case représente
un signe zodiacal fixe. Les planètes sont placées dans leurs signes.

Layout Sud Indien (signes fixes):
    ┌────┬────┬────┐
    │ Pi │ Ar │ Ta │
    ├────┼────┼────┤
    │ Aq │    │ Ge │
    ├────┼────┼────┤
    │ Ca │ Sa │ Sc │  Li  Vi  Le  Ca
    └────┴────┴────┘
"""

from pathlib import Path
from typing import Optional, List, Dict
from datetime import datetime
import logging

from src.astro.models.chart_data import (
    ChartRequest,
    GeneratedChart,
    ChartType,
)
from src.astro.vedic.calculations import (
    calculate_vedic_positions,
    get_planets_in_house,
    VedicChartData,
    PLANET_ABBREV,
    is_available as vedic_available,
)

logger = logging.getLogger(__name__)


# Position des signes dans la grille Sud Indien (row, col)
# Le signe du Bélier (index 0) est toujours en position (0, 1)
SOUTH_INDIAN_LAYOUT = {
    0: (0, 1),   # Bélier
    1: (0, 2),   # Taureau
    2: (1, 2),   # Gémeaux
    3: (2, 2),   # Cancer
    4: (2, 1),   # Lion
    5: (2, 0),   # Vierge
    6: (1, 0),   # Balance (case centrale gauche)
    7: (0, 0),   # Scorpion
    8: (3, 0),   # Sagittaire (rangée externe)
    9: (3, 1),   # Capricorne
    10: (3, 2),  # Verseau
    11: (3, 3),  # Poissons
}

# Layout simplifié 4x4 pour meilleure lisibilité
SOUTH_INDIAN_4X4 = {
    # (row, col) pour chaque signe (index 0-11)
    11: (0, 0),  # Poissons
    0: (0, 1),   # Bélier
    1: (0, 2),   # Taureau
    2: (0, 3),   # Gémeaux
    10: (1, 0),  # Verseau
    3: (1, 3),   # Cancer
    9: (2, 0),   # Capricorne
    4: (2, 3),   # Lion
    8: (3, 0),   # Sagittaire
    7: (3, 1),   # Scorpion
    6: (3, 2),   # Balance
    5: (3, 3),   # Vierge
}

# Noms abrégés des signes
SIGN_ABBREV = [
    "Ar", "Ta", "Ge", "Ca", "Le", "Vi",
    "Li", "Sc", "Sa", "Ca", "Aq", "Pi"
]


def _get_timezone_offset(timezone_str: str) -> float:
    """Calcule le décalage UTC pour un fuseau horaire."""
    try:
        import pytz
        from datetime import datetime as dt
        tz = pytz.timezone(timezone_str)
        offset = tz.utcoffset(dt.now()).total_seconds() / 3600.0
        return offset
    except Exception:
        # Fallback: extraire de la string si possible
        if "Paris" in timezone_str or "Europe" in timezone_str:
            return 1.0  # CET
        return 0.0


def generate_rasi_chart(
    request: ChartRequest,
    output_dir: Path
) -> GeneratedChart:
    """Génère un chart Rasi (D1) style Sud Indien.

    Args:
        request: Paramètres de naissance
        output_dir: Répertoire de sortie

    Returns:
        GeneratedChart avec chemin SVG
    """
    if not vedic_available():
        raise RuntimeError("swisseph non installé pour calculs Vedic")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Calculer le thème
    tz_offset = _get_timezone_offset(request.timezone)
    chart_data = calculate_vedic_positions(
        name=request.name,
        birth_datetime=request.birth_datetime,
        latitude=request.latitude,
        longitude=request.longitude,
        timezone_offset=tz_offset
    )

    # Générer SVG
    svg_content = _create_south_indian_svg(chart_data, "Rasi (D1)")

    # Nom fichier
    dt = request.birth_datetime
    date_str = f"{dt.year}-{dt.month:02d}-{dt.day:02d}"
    svg_path = output_dir / f"{request.name}_{date_str}_rasi.svg"
    svg_path.write_text(svg_content, encoding="utf-8")

    logger.info(f"Chart Rasi généré: {svg_path}")

    return GeneratedChart(
        chart_type=ChartType.RASI_SOUTH,
        svg_path=svg_path,
        width_cm=8.0,
        caption="Rasi - Thème Vedic (Sud Indien)",
        metadata={
            "ayanamsa": round(chart_data.ayanamsa, 4),
            "lagna": chart_data.lagna.sign
        }
    )


def generate_navamsa_chart(
    request: ChartRequest,
    output_dir: Path
) -> GeneratedChart:
    """Génère un chart Navamsa (D9) style Sud Indien.

    Args:
        request: Paramètres de naissance
        output_dir: Répertoire de sortie

    Returns:
        GeneratedChart avec chemin SVG
    """
    if not vedic_available():
        raise RuntimeError("swisseph non installé pour calculs Vedic")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Calculer le thème
    tz_offset = _get_timezone_offset(request.timezone)
    chart_data = calculate_vedic_positions(
        name=request.name,
        birth_datetime=request.birth_datetime,
        latitude=request.latitude,
        longitude=request.longitude,
        timezone_offset=tz_offset
    )

    # Calculer positions Navamsa (D9)
    navamsa_data = _calculate_navamsa(chart_data)

    # Générer SVG
    svg_content = _create_south_indian_svg(navamsa_data, "Navamsa (D9)")

    # Nom fichier
    dt = request.birth_datetime
    date_str = f"{dt.year}-{dt.month:02d}-{dt.day:02d}"
    svg_path = output_dir / f"{request.name}_{date_str}_navamsa.svg"
    svg_path.write_text(svg_content, encoding="utf-8")

    logger.info(f"Chart Navamsa généré: {svg_path}")

    return GeneratedChart(
        chart_type=ChartType.NAVAMSA,
        svg_path=svg_path,
        width_cm=8.0,
        caption="Navamsa (D9) - Carte des Mariages",
        metadata={"type": "D9"}
    )


def _calculate_navamsa(rasi_data: VedicChartData) -> VedicChartData:
    """Calcule les positions Navamsa à partir du Rasi.

    Le Navamsa divise chaque signe en 9 parties (3.333° chacune).
    La position Navamsa dépend du pada du nakshatra.
    """
    from copy import deepcopy

    navamsa = deepcopy(rasi_data)

    # Pour chaque planète, calculer son signe Navamsa
    for name, planet in navamsa.planets.items():
        # Navamsa = (longitude * 9) / 30, modulo 12
        navamsa_sign_idx = int((planet.longitude * 9 / 30)) % 12
        planet.sign_index = navamsa_sign_idx
        planet.sign = [
            "Bélier", "Taureau", "Gémeaux", "Cancer",
            "Lion", "Vierge", "Balance", "Scorpion",
            "Sagittaire", "Capricorne", "Verseau", "Poissons"
        ][navamsa_sign_idx]

    # Lagna Navamsa
    navamsa_lagna_idx = int((navamsa.lagna.longitude * 9 / 30)) % 12
    navamsa.lagna.sign_index = navamsa_lagna_idx
    navamsa.lagna.sign = [
        "Bélier", "Taureau", "Gémeaux", "Cancer",
        "Lion", "Vierge", "Balance", "Scorpion",
        "Sagittaire", "Capricorne", "Verseau", "Poissons"
    ][navamsa_lagna_idx]

    # Recalculer maisons based on Navamsa Lagna
    for i in range(12):
        house_sign_idx = (navamsa_lagna_idx + i) % 12
        navamsa.houses[i + 1] = [
            "Bélier", "Taureau", "Gémeaux", "Cancer",
            "Lion", "Vierge", "Balance", "Scorpion",
            "Sagittaire", "Capricorne", "Verseau", "Poissons"
        ][house_sign_idx]

    return navamsa


def _create_south_indian_svg(
    chart: VedicChartData,
    title: str = "Rasi"
) -> str:
    """Crée un SVG de chart Sud Indien.

    Args:
        chart: Données du thème Vedic
        title: Titre du chart

    Returns:
        Contenu SVG
    """
    # Dimensions
    cell_size = 80
    margin = 40
    title_height = 30
    width = 4 * cell_size + 2 * margin
    height = 4 * cell_size + 2 * margin + title_height

    # Couleurs
    bg_color = "#FDF5E6"  # Vieux papier
    line_color = "#8B4513"  # Brun
    text_color = "#2F4F4F"  # Gris foncé
    planet_color = "#8B0000"  # Rouge foncé
    lagna_color = "#006400"  # Vert foncé

    # Construire lookup planètes par signe
    planets_by_sign = {}
    for i in range(12):
        planets_by_sign[i] = []

    # Ajouter Lagna
    planets_by_sign[chart.lagna.sign_index].append(("As", True))

    # Ajouter planètes
    for planet in chart.planets.values():
        abbrev = PLANET_ABBREV.get(planet.name, planet.name[:2])
        planets_by_sign[planet.sign_index].append((abbrev, False))

    # Début SVG
    svg_lines = [
        f'<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">',
        f'  <rect width="100%" height="100%" fill="{bg_color}"/>',
        f'  <style>',
        f'    .title {{ font: bold 16px serif; fill: {line_color}; }}',
        f'    .sign {{ font: 10px serif; fill: {text_color}; }}',
        f'    .planet {{ font: bold 11px sans-serif; fill: {planet_color}; }}',
        f'    .lagna {{ font: bold 12px sans-serif; fill: {lagna_color}; }}',
        f'  </style>',
        f'  <text x="{width/2}" y="25" class="title" text-anchor="middle">{title}</text>',
    ]

    # Dessiner grille 4x4
    for row in range(4):
        for col in range(4):
            # Cases centrales vides (1,1), (1,2), (2,1), (2,2)
            if row in [1, 2] and col in [1, 2]:
                continue

            x = margin + col * cell_size
            y = margin + title_height + row * cell_size

            # Rectangle de la case
            svg_lines.append(
                f'  <rect x="{x}" y="{y}" width="{cell_size}" height="{cell_size}" '
                f'fill="none" stroke="{line_color}" stroke-width="1.5"/>'
            )

    # Zone centrale (pour le nom)
    center_x = margin + cell_size
    center_y = margin + title_height + cell_size
    svg_lines.append(
        f'  <rect x="{center_x}" y="{center_y}" width="{2*cell_size}" height="{2*cell_size}" '
        f'fill="none" stroke="{line_color}" stroke-width="1.5"/>'
    )
    # Nom au centre
    svg_lines.append(
        f'  <text x="{center_x + cell_size}" y="{center_y + cell_size}" '
        f'class="sign" text-anchor="middle">{chart.name}</text>'
    )

    # Placer signes et planètes
    for sign_idx, (row, col) in SOUTH_INDIAN_4X4.items():
        x = margin + col * cell_size
        y = margin + title_height + row * cell_size

        # Nom du signe (coin supérieur gauche)
        sign_abbrev = SIGN_ABBREV[sign_idx]
        svg_lines.append(
            f'  <text x="{x + 5}" y="{y + 12}" class="sign">{sign_abbrev}</text>'
        )

        # Planètes dans ce signe
        planets = planets_by_sign.get(sign_idx, [])
        if planets:
            # Disposer les planètes
            for i, (abbrev, is_lagna) in enumerate(planets):
                px = x + 10 + (i % 3) * 25
                py = y + 35 + (i // 3) * 18
                css_class = "lagna" if is_lagna else "planet"
                svg_lines.append(
                    f'  <text x="{px}" y="{py}" class="{css_class}">{abbrev}</text>'
                )

    svg_lines.append('</svg>')
    return '\n'.join(svg_lines)


def is_available() -> bool:
    """Vérifie si la génération Vedic est disponible."""
    return vedic_available()


# ============================================================================
# Test Module
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from datetime import datetime
    import tempfile

    print("=== Test South Indian Charts ===\n")

    if not vedic_available():
        print("ERREUR: swisseph non installé")
        exit(1)

    request = ChartRequest(
        name="Test",
        birth_datetime=datetime(1990, 4, 15, 14, 30),
        latitude=48.8566,
        longitude=2.3522,
        timezone="Europe/Paris"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Test Rasi
        rasi = generate_rasi_chart(request, tmpdir)
        print(f"Rasi: {rasi.svg_path}")
        print(f"  Existe: {rasi.svg_path.exists()}")
        print(f"  Taille: {rasi.svg_path.stat().st_size} bytes")

        # Test Navamsa
        navamsa = generate_navamsa_chart(request, tmpdir)
        print(f"\nNavamsa: {navamsa.svg_path}")
        print(f"  Existe: {navamsa.svg_path.exists()}")

    print("\n=== Test terminé ===")
