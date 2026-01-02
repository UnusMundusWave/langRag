"""Génération de charts Western via Kerykeion.

Utilise la bibliothèque Kerykeion pour générer des charts SVG
avec roue natale, grille d'aspects, etc.
"""

from pathlib import Path
from typing import Optional, List, Dict, Any
import logging

from src.astro.models.chart_data import (
    ChartRequest,
    GeneratedChart,
    ChartType,
    PlanetPosition,
    AspectData,
    ChartData,
)

logger = logging.getLogger(__name__)

# Import conditionnel de Kerykeion
try:
    from kerykeion import AstrologicalSubjectFactory
    from kerykeion.chart_data_factory import ChartDataFactory
    from kerykeion.charts.chart_drawer import ChartDrawer
    KERYKEION_AVAILABLE = True
except ImportError:
    KERYKEION_AVAILABLE = False
    logger.warning("Kerykeion non disponible - charts Western désactivés")


# Traductions français
PLANET_FR = {
    "Sun": "Soleil", "Moon": "Lune", "Mercury": "Mercure",
    "Venus": "Vénus", "Mars": "Mars", "Jupiter": "Jupiter",
    "Saturn": "Saturne", "Uranus": "Uranus", "Neptune": "Neptune",
    "Pluto": "Pluton", "North Node": "Noeud Nord", "Chiron": "Chiron"
}

SIGN_FR = {
    "Ari": "Bélier", "Tau": "Taureau", "Gem": "Gémeaux",
    "Can": "Cancer", "Leo": "Lion", "Vir": "Vierge",
    "Lib": "Balance", "Sco": "Scorpion", "Sag": "Sagittaire",
    "Cap": "Capricorne", "Aqu": "Verseau", "Pis": "Poissons"
}

ASPECT_FR = {
    "conjunction": "conjonction",
    "opposition": "opposition",
    "trine": "trigone",
    "square": "carré",
    "sextile": "sextile"
}

# Traductions SVG Kerykeion -> Français
SVG_TRANSLATIONS = {
    # Titre
    "Birth Chart": "Thème Natal",
    # Labels
    "Location:": "Lieu :",
    "Latitude:": "Latitude :",
    "Longitude:": "Longitude :",
    "Day of Week:": "Jour :",
    # Jours de la semaine
    "Sunday": "Dimanche",
    "Monday": "Lundi",
    "Tuesday": "Mardi",
    "Wednesday": "Mercredi",
    "Thursday": "Jeudi",
    "Friday": "Vendredi",
    "Saturday": "Samedi",
    # Éléments
    "Elements:": "Éléments :",
    "Fire": "Feu",
    "Earth": "Terre",
    "Air": "Air",
    "Water": "Eau",
    # Qualités
    "Qualities:": "Qualités :",
    "Cardinal": "Cardinal",
    "Fixed": "Fixe",
    "Mutable": "Mutable",
    # Paramètres
    "Zodiac:": "Zodiaque :",
    "Tropical": "Tropical",
    "Sidereal": "Sidéral",
    "Domification:": "Domification :",
    "Placidus": "Placidus",
    "Koch": "Koch",
    "Equal": "Égale",
    "Whole Sign": "Signe Entier",
    "Lunation Day:": "Jour Lunaire :",
    "Lunar phase:": "Phase Lunaire :",
    "New Moon": "Nouvelle Lune",
    "Waxing Crescent": "Premier Croissant",
    "First Quarter": "Premier Quartier",
    "Waxing Gibbous": "Gibbeuse Croissante",
    "Full Moon": "Pleine Lune",
    "Waning Gibbous": "Gibbeuse Décroissante",
    "Last Quarter": "Dernier Quartier",
    "Waning Crescent": "Dernier Croissant",
    "Perspective:": "Perspective :",
    "Apparent Geocentric": "Géocentrique Apparent",
    # Directions
    "North": "Nord",
    "South": "Sud",
    "East": "Est",
    "West": "Ouest",
    # Planètes dans le SVG
    "Sun": "Soleil",
    "Moon": "Lune",
    "Mercury": "Mercure",
    "Venus": "Vénus",
    "Mars": "Mars",
    "Jupiter": "Jupiter",
    "Saturn": "Saturne",
    "Uranus": "Uranus",
    "Neptune": "Neptune",
    "Pluto": "Pluton",
    "N. Node (T)": "Noeud N. (V)",
    "N. Node (M)": "Noeud N. (M)",
    "S. Node (T)": "Noeud S. (V)",
    "S. Node (M)": "Noeud S. (M)",
    "Chiron": "Chiron",
    "Lilith": "Lilith",
    # Angles
    "Asc": "Asc",
    "Mc": "MC",
    "Dsc": "Desc",
    "Ic": "FC",
    # Maisons
    "Cusp": "Cuspide",
}


def _translate_svg_to_french(svg_content: str) -> str:
    """Traduit le contenu SVG de Kerykeion en français.

    Args:
        svg_content: Contenu SVG original (anglais)

    Returns:
        Contenu SVG traduit en français
    """
    import re

    result = svg_content

    # Traduire les textes connus
    for english, french in SVG_TRANSLATIONS.items():
        # Remplacer dans les balises <text>...</text> et <title>...</title>
        result = result.replace(f">{english}<", f">{french}<")
        result = result.replace(f">{english} ", f">{french} ")
        result = result.replace(f" {english}<", f" {french}<")
        # Pour les attributs ou textes directs
        result = result.replace(f'"{english}"', f'"{french}"')

    # Traductions spécifiques avec regex pour les pourcentages
    # Le texte peut être sur une nouvelle ligne avec espaces
    # "Fire 32%" -> "Feu 32%"
    result = re.sub(r'>\s*Fire (\d+%)', r'>Feu \1', result)
    result = re.sub(r'>\s*Earth (\d+%)', r'>Terre \1', result)
    result = re.sub(r'>\s*Air (\d+%)', r'>Air \1', result)
    result = re.sub(r'>\s*Water (\d+%)', r'>Eau \1', result)
    result = re.sub(r'>\s*Cardinal (\d+%)', r'>Cardinal \1', result)
    result = re.sub(r'>\s*Fixed (\d+%)', r'>Fixe \1', result)
    result = re.sub(r'>\s*Mutable (\d+%)', r'>Mutable \1', result)

    # Traduire "Day of Week: Sunday" etc.
    result = re.sub(r'>Day of Week: Sunday', r'>Jour : Dimanche', result)
    result = re.sub(r'>Day of Week: Monday', r'>Jour : Lundi', result)
    result = re.sub(r'>Day of Week: Tuesday', r'>Jour : Mardi', result)
    result = re.sub(r'>Day of Week: Wednesday', r'>Jour : Mercredi', result)
    result = re.sub(r'>Day of Week: Thursday', r'>Jour : Jeudi', result)
    result = re.sub(r'>Day of Week: Friday', r'>Jour : Vendredi', result)
    result = re.sub(r'>Day of Week: Saturday', r'>Jour : Samedi', result)

    # Traduire les phases lunaires
    result = re.sub(r'>Lunar phase: New Moon', r'>Phase Lunaire : Nouvelle Lune', result)
    result = re.sub(r'>Lunar phase: Waxing Crescent', r'>Phase Lunaire : Premier Croissant', result)
    result = re.sub(r'>Lunar phase: First Quarter', r'>Phase Lunaire : Premier Quartier', result)
    result = re.sub(r'>Lunar phase: Waxing Gibbous', r'>Phase Lunaire : Gibbeuse Croissante', result)
    result = re.sub(r'>Lunar phase: Full Moon', r'>Phase Lunaire : Pleine Lune', result)
    result = re.sub(r'>Lunar phase: Waning Gibbous', r'>Phase Lunaire : Gibbeuse Décroissante', result)
    result = re.sub(r'>Lunar phase: Last Quarter', r'>Phase Lunaire : Dernier Quartier', result)
    result = re.sub(r'>Lunar phase: Waning Crescent', r'>Phase Lunaire : Dernier Croissant', result)

    # Traduire les directions dans les coordonnées
    result = re.sub(r"(\d+°\d+'\d*'?) North", r'\1 Nord', result)
    result = re.sub(r"(\d+°\d+'\d*'?) South", r'\1 Sud', result)
    result = re.sub(r"(\d+°\d+'\d*'?) East", r'\1 Est', result)
    result = re.sub(r"(\d+°\d+'\d*'?) West", r'\1 Ouest', result)

    # Traduire Lunation Day
    result = re.sub(r'>Lunation Day: (\d+)', r'>Jour Lunaire : \1', result)

    # Traduire Zodiac et Domification
    result = re.sub(r'>Zodiac: Tropical', r'>Zodiaque : Tropical', result)
    result = re.sub(r'>Zodiac: Sidereal', r'>Zodiaque : Sidéral', result)
    result = re.sub(r'>Domification: Placidus', r'>Domification : Placidus', result)
    result = re.sub(r'>Domification: Koch', r'>Domification : Koch', result)
    result = re.sub(r'>Domification: Equal', r'>Domification : Égale', result)
    result = re.sub(r'>Domification: Whole Sign', r'>Domification : Signe Entier', result)

    # Traduire Perspective
    result = re.sub(r'>Perspective: Apparent Geocentric', r'>Perspective : Géocentrique Apparent', result)

    # Traduire "Cusp   1:" etc.
    for i in range(1, 13):
        result = re.sub(rf'>Cusp\s+{i}:', rf'>Cuspide {i} :', result)

    return result


def _create_subject(request: ChartRequest):
    """Crée un sujet astrologique Kerykeion."""
    if not KERYKEION_AVAILABLE:
        raise RuntimeError("Kerykeion non installé")

    dt = request.birth_datetime
    return AstrologicalSubjectFactory.from_birth_data(
        name=request.name,
        year=dt.year,
        month=dt.month,
        day=dt.day,
        hour=dt.hour,
        minute=dt.minute,
        lng=request.longitude,
        lat=request.latitude,
        tz_str=request.timezone,
        city="",
        nation="",
        online=False
    )


def generate_natal_wheel(
    request: ChartRequest,
    output_dir: Path
) -> GeneratedChart:
    """Génère la roue natale Western (SVG).

    Args:
        request: Paramètres de naissance
        output_dir: Répertoire de sortie

    Returns:
        GeneratedChart avec chemin SVG
    """
    if not KERYKEION_AVAILABLE:
        raise RuntimeError(
            "Kerykeion non installé. Installez-le avec:\n"
            "  pip install kerykeion"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Créer sujet et données
    subject = _create_subject(request)
    chart_data = ChartDataFactory.create_natal_chart_data(subject)

    # Nom de fichier
    dt = request.birth_datetime
    date_str = f"{dt.year}-{dt.month:02d}-{dt.day:02d}"
    filename_base = f"{request.name}_{date_str}_natal"

    # Générer SVG
    drawer = ChartDrawer(chart_data=chart_data)
    drawer.save_svg(output_path=output_dir, filename=filename_base)

    svg_path = output_dir / f"{filename_base}.svg"

    # Traduire en français
    if svg_path.exists():
        svg_content = svg_path.read_text(encoding="utf-8")
        svg_french = _translate_svg_to_french(svg_content)
        svg_path.write_text(svg_french, encoding="utf-8")
        logger.debug("SVG traduit en français")

    logger.info(f"Roue natale générée: {svg_path}")

    return GeneratedChart(
        chart_type=ChartType.NATAL_WHEEL,
        svg_path=svg_path,
        width_cm=10.0,
        caption="Roue Natale Western",
        metadata={"subject_name": request.name}
    )


def generate_aspect_grid(
    request: ChartRequest,
    output_dir: Path
) -> GeneratedChart:
    """Génère une grille d'aspects (SVG custom).

    Args:
        request: Paramètres de naissance
        output_dir: Répertoire de sortie

    Returns:
        GeneratedChart avec chemin SVG
    """
    if not KERYKEION_AVAILABLE:
        raise RuntimeError("Kerykeion non installé")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Créer sujet et données
    subject = _create_subject(request)
    chart_data = ChartDataFactory.create_natal_chart_data(subject)

    # Extraire aspects
    aspects = []
    if chart_data.aspects:
        for aspect in chart_data.aspects:
            p1 = PLANET_FR.get(getattr(aspect, 'p1_name', ''), '')
            p2 = PLANET_FR.get(getattr(aspect, 'p2_name', ''), '')
            asp_type = getattr(aspect, 'aspect', '')
            orb = getattr(aspect, 'orbit', 0)

            if p1 and p2:
                aspects.append(AspectData(
                    planet1=p1,
                    planet2=p2,
                    aspect_type=asp_type,
                    orb=round(orb, 2)
                ))

    # Générer SVG de grille
    svg_content = _create_aspect_grid_svg(aspects)

    dt = request.birth_datetime
    date_str = f"{dt.year}-{dt.month:02d}-{dt.day:02d}"
    svg_path = output_dir / f"{request.name}_{date_str}_aspects.svg"
    svg_path.write_text(svg_content, encoding="utf-8")

    logger.info(f"Grille aspects générée: {svg_path}")

    return GeneratedChart(
        chart_type=ChartType.ASPECT_GRID,
        svg_path=svg_path,
        width_cm=8.0,
        caption="Grille des Aspects",
        metadata={"aspect_count": len(aspects)}
    )


def _create_aspect_grid_svg(aspects: List[AspectData]) -> str:
    """Crée un SVG de grille d'aspects."""
    planets = ["Soleil", "Lune", "Mercure", "Vénus", "Mars",
               "Jupiter", "Saturne", "Uranus", "Neptune", "Pluton"]

    cell_size = 30
    header_size = 60
    width = header_size + len(planets) * cell_size
    height = header_size + len(planets) * cell_size

    # Couleurs par aspect
    aspect_colors = {
        "conjunction": "#FFD700",  # Or
        "opposition": "#FF4444",   # Rouge
        "trine": "#44FF44",        # Vert
        "square": "#FF6666",       # Rouge clair
        "sextile": "#6666FF",      # Bleu
    }

    # Symboles
    aspect_symbols = {
        "conjunction": "☌",
        "opposition": "☍",
        "trine": "△",
        "square": "□",
        "sextile": "⚹",
    }

    # Créer lookup
    aspect_lookup = {}
    for asp in aspects:
        key = (asp.planet1, asp.planet2)
        aspect_lookup[key] = asp
        key_rev = (asp.planet2, asp.planet1)
        aspect_lookup[key_rev] = asp

    svg_lines = [
        f'<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">',
        f'  <rect width="100%" height="100%" fill="white"/>',
        f'  <style>',
        f'    .planet {{ font-size: 10px; font-family: Arial; }}',
        f'    .aspect {{ font-size: 14px; }}',
        f'  </style>',
    ]

    # Headers colonnes
    for i, planet in enumerate(planets):
        x = header_size + i * cell_size + cell_size / 2
        svg_lines.append(
            f'  <text x="{x}" y="35" class="planet" text-anchor="middle"'
            f' transform="rotate(-45 {x} 35)">{planet[:3]}</text>'
        )

    # Headers lignes
    for i, planet in enumerate(planets):
        y = header_size + i * cell_size + cell_size / 2 + 4
        svg_lines.append(
            f'  <text x="55" y="{y}" class="planet" text-anchor="end">{planet[:3]}</text>'
        )

    # Grille et aspects
    for i, p1 in enumerate(planets):
        for j, p2 in enumerate(planets):
            x = header_size + j * cell_size
            y = header_size + i * cell_size

            # Cellule
            fill = "#f8f8f8" if (i + j) % 2 == 0 else "#ffffff"
            svg_lines.append(
                f'  <rect x="{x}" y="{y}" width="{cell_size}" height="{cell_size}" '
                f'fill="{fill}" stroke="#ddd"/>'
            )

            # Aspect si existe
            if i < j:  # Triangle supérieur seulement
                asp = aspect_lookup.get((p1, p2))
                if asp:
                    color = aspect_colors.get(asp.aspect_type, "#999")
                    symbol = aspect_symbols.get(asp.aspect_type, "?")
                    cx = x + cell_size / 2
                    cy = y + cell_size / 2
                    svg_lines.append(
                        f'  <text x="{cx}" y="{cy + 5}" class="aspect" '
                        f'text-anchor="middle" fill="{color}">{symbol}</text>'
                    )

    svg_lines.append('</svg>')
    return '\n'.join(svg_lines)


def extract_chart_data(request: ChartRequest) -> ChartData:
    """Extrait les données complètes du thème.

    Args:
        request: Paramètres de naissance

    Returns:
        ChartData avec planètes, aspects, maisons
    """
    if not KERYKEION_AVAILABLE:
        raise RuntimeError("Kerykeion non installé")

    subject = _create_subject(request)
    chart_data_k = ChartDataFactory.create_natal_chart_data(subject)

    # Extraire planètes
    planet_attrs = {
        "Sun": "sun", "Moon": "moon", "Mercury": "mercury",
        "Venus": "venus", "Mars": "mars", "Jupiter": "jupiter",
        "Saturn": "saturn", "Uranus": "uranus", "Neptune": "neptune",
        "Pluto": "pluto"
    }

    planets = []
    for eng_name, attr_name in planet_attrs.items():
        if hasattr(chart_data_k.subject, attr_name):
            p_obj = getattr(chart_data_k.subject, attr_name)
            planets.append(PlanetPosition(
                planet=PLANET_FR.get(eng_name, eng_name),
                longitude=p_obj.abs_pos if hasattr(p_obj, 'abs_pos') else p_obj.position,
                retrograde=p_obj.retrograde
            ))

    # Extraire aspects
    aspects = []
    if chart_data_k.aspects:
        for aspect in chart_data_k.aspects:
            p1 = PLANET_FR.get(getattr(aspect, 'p1_name', ''), '')
            p2 = PLANET_FR.get(getattr(aspect, 'p2_name', ''), '')
            if p1 and p2:
                aspects.append(AspectData(
                    planet1=p1,
                    planet2=p2,
                    aspect_type=getattr(aspect, 'aspect', ''),
                    orb=getattr(aspect, 'orbit', 0)
                ))

    # Extraire maisons
    house_attrs = [
        "first_house", "second_house", "third_house", "fourth_house",
        "fifth_house", "sixth_house", "seventh_house", "eighth_house",
        "ninth_house", "tenth_house", "eleventh_house", "twelfth_house"
    ]
    houses = []
    for attr in house_attrs:
        if hasattr(chart_data_k.subject, attr):
            h_obj = getattr(chart_data_k.subject, attr)
            houses.append(h_obj.position)

    return ChartData(
        request=request,
        planets=planets,
        aspects=aspects,
        houses=houses
    )


def is_available() -> bool:
    """Vérifie si Kerykeion est disponible."""
    return KERYKEION_AVAILABLE


# ============================================================================
# Test Module
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from datetime import datetime
    import tempfile

    print("=== Test Kerykeion Charts ===\n")

    if not KERYKEION_AVAILABLE:
        print("ERREUR: Kerykeion non installé")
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

        # Test roue natale
        chart = generate_natal_wheel(request, tmpdir)
        print(f"Roue natale: {chart.svg_path}")
        print(f"  Existe: {chart.svg_path.exists()}")

        # Test grille aspects
        chart2 = generate_aspect_grid(request, tmpdir)
        print(f"Grille aspects: {chart2.svg_path}")
        print(f"  Existe: {chart2.svg_path.exists()}")

        # Test extraction données
        data = extract_chart_data(request)
        print(f"\nPlanètes: {len(data.planets)}")
        print(f"Aspects: {len(data.aspects)}")
        print(f"Maisons: {len(data.houses)}")

    print("\n=== Test terminé ===")
