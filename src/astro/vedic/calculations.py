"""Calculs Vedic via Swiss Ephemeris.

Implémente les calculs sidéraux pour l'astrologie Vedic/Jyotish.
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

# Import conditionnel
try:
    import swisseph as swe
    import kerykeion
    SWISSEPH_AVAILABLE = True
except ImportError:
    SWISSEPH_AVAILABLE = False
    logger.warning("swisseph non disponible - calculs Vedic désactivés")

try:
    import jyotishyamitra
    JYOTISH_AVAILABLE = True
except ImportError:
    JYOTISH_AVAILABLE = False
    logger.warning("jyotishyamitra non disponible")


# Constantes Vedic
SIDEREAL_YEAR = 365.256363

SIGNS_FR = [
    "Bélier", "Taureau", "Gémeaux", "Cancer",
    "Lion", "Vierge", "Balance", "Scorpion",
    "Sagittaire", "Capricorne", "Verseau", "Poissons"
]

NAKSHATRAS = [
    "Ashwini", "Bharani", "Krittika", "Rohini", "Mrigashira", "Ardra",
    "Punarvasu", "Pushya", "Ashlesha", "Magha", "Purva Phalguni", "Uttara Phalguni",
    "Hasta", "Chitra", "Swati", "Vishakha", "Anuradha", "Jyeshtha",
    "Mula", "Purva Ashadha", "Uttara Ashadha", "Shravana", "Dhanishta", "Shatabhisha",
    "Purva Bhadrapada", "Uttara Bhadrapada", "Revati"
]

PLANETS_VEDIC = {
    "Sun": "Surya",
    "Moon": "Chandra",
    "Mars": "Mangal",
    "Mercury": "Budha",
    "Jupiter": "Guru",
    "Venus": "Shukra",
    "Saturn": "Shani",
    "Rahu": "Rahu",
    "Ketu": "Ketu",
}

# Abbréviations pour affichage
PLANET_ABBREV = {
    "Surya": "Su",
    "Chandra": "Mo",
    "Mangal": "Ma",
    "Budha": "Me",
    "Guru": "Ju",
    "Shukra": "Ve",
    "Shani": "Sa",
    "Rahu": "Ra",
    "Ketu": "Ke",
    "Lagna": "As",
}


@dataclass
class VedicPlanet:
    """Position planétaire Vedic."""
    name: str
    longitude: float
    sign_index: int  # 0-11
    sign: str
    degree: float  # Dans le signe (0-30)
    nakshatra: str
    pada: int  # 1-4
    retrograde: bool = False


@dataclass
class VedicChartData:
    """Données complètes d'un thème Vedic."""
    name: str
    birth_datetime: datetime
    latitude: float
    longitude: float
    timezone_offset: float

    planets: Dict[str, VedicPlanet]
    lagna: VedicPlanet
    houses: Dict[int, str]  # Numéro maison -> signe
    ayanamsa: float

    # Calculs avancés
    dashas: Optional[List[Dict]] = None
    yogas: Optional[List[Dict]] = None


def _init_swisseph():
    """Initialise Swiss Ephemeris avec ayanamsa Lahiri."""
    if not SWISSEPH_AVAILABLE:
        raise RuntimeError("swisseph non installé")

    # Chemin ephemeris (utilise celui de kerykeion)
    try:
        ephe_path = str(Path(kerykeion.__file__).parent / 'sweph')
        swe.set_ephe_path(ephe_path)
    except Exception:
        pass  # Utiliser chemin par défaut

    swe.set_sid_mode(swe.SIDM_LAHIRI)


def calculate_planet_position(jd_utc: float, planet_id: int) -> Tuple[float, float, bool]:
    """Calcule la position sidérale d'une planète.

    Args:
        jd_utc: Julian Day en UTC
        planet_id: ID Swiss Ephemeris de la planète

    Returns:
        (longitude, vitesse, rétrograde)
    """
    res, _ = swe.calc_ut(jd_utc, planet_id, swe.FLG_SIDEREAL | swe.FLG_SPEED)
    longitude = res[0]
    speed = res[3]
    retrograde = speed < 0
    return longitude, speed, retrograde


def get_nakshatra_pada(longitude: float) -> Tuple[str, int]:
    """Calcule le nakshatra et pada pour une longitude.

    Args:
        longitude: Longitude sidérale (0-360)

    Returns:
        (nom_nakshatra, pada 1-4)
    """
    # Chaque nakshatra = 360/27 = 13.333... degrés
    nak_idx = int(longitude / (360.0 / 27.0))
    nak_name = NAKSHATRAS[nak_idx % 27]

    # Chaque pada = 360/108 = 3.333... degrés
    pada = int((longitude % (360.0 / 27.0)) / (360.0 / 108.0)) + 1

    return nak_name, pada


def calculate_vedic_positions(
    name: str,
    birth_datetime: datetime,
    latitude: float,
    longitude: float,
    timezone_offset: float
) -> VedicChartData:
    """Calcule toutes les positions Vedic.

    Args:
        name: Nom du sujet
        birth_datetime: Date et heure de naissance
        latitude: Latitude de naissance
        longitude: Longitude de naissance
        timezone_offset: Décalage UTC en heures

    Returns:
        VedicChartData avec toutes les positions
    """
    if not SWISSEPH_AVAILABLE:
        raise RuntimeError(
            "swisseph non installé. Installez-le avec:\n"
            "  pip install pyswisseph"
        )

    _init_swisseph()

    # Calcul Julian Day en UTC
    utc_hour = birth_datetime.hour - timezone_offset + birth_datetime.minute / 60.0
    jd_utc = swe.julday(
        birth_datetime.year,
        birth_datetime.month,
        birth_datetime.day,
        utc_hour
    )

    # IDs des planètes
    planet_ids = {
        "Surya": swe.SUN,
        "Chandra": swe.MOON,
        "Mangal": swe.MARS,
        "Budha": swe.MERCURY,
        "Guru": swe.JUPITER,
        "Shukra": swe.VENUS,
        "Shani": swe.SATURN,
        "Rahu": swe.MEAN_NODE,
    }

    # Calculer positions planétaires
    planets = {}
    for planet_name, planet_id in planet_ids.items():
        lon, _, retro = calculate_planet_position(jd_utc, planet_id)
        sign_idx = int(lon / 30)
        nak, pada = get_nakshatra_pada(lon)

        planets[planet_name] = VedicPlanet(
            name=planet_name,
            longitude=lon,
            sign_index=sign_idx,
            sign=SIGNS_FR[sign_idx],
            degree=lon % 30,
            nakshatra=nak,
            pada=pada,
            retrograde=retro
        )

    # Ketu = opposé à Rahu
    rahu_lon = planets["Rahu"].longitude
    ketu_lon = (rahu_lon + 180) % 360
    ketu_sign_idx = int(ketu_lon / 30)
    ketu_nak, ketu_pada = get_nakshatra_pada(ketu_lon)

    planets["Ketu"] = VedicPlanet(
        name="Ketu",
        longitude=ketu_lon,
        sign_index=ketu_sign_idx,
        sign=SIGNS_FR[ketu_sign_idx],
        degree=ketu_lon % 30,
        nakshatra=ketu_nak,
        pada=ketu_pada,
        retrograde=planets["Rahu"].retrograde
    )

    # Calculer Ascendant (Lagna)
    res = swe.houses_ex(jd_utc, latitude, longitude, b'W')  # Whole sign
    asc_lon = res[1][0]
    asc_sign_idx = int(asc_lon / 30)
    asc_nak, asc_pada = get_nakshatra_pada(asc_lon)

    lagna = VedicPlanet(
        name="Lagna",
        longitude=asc_lon,
        sign_index=asc_sign_idx,
        sign=SIGNS_FR[asc_sign_idx],
        degree=asc_lon % 30,
        nakshatra=asc_nak,
        pada=asc_pada
    )

    # Maisons (Whole Sign = chaque maison = un signe à partir de l'Ascendant)
    houses = {}
    for i in range(12):
        house_sign_idx = (asc_sign_idx + i) % 12
        houses[i + 1] = SIGNS_FR[house_sign_idx]

    # Ayanamsa actuel
    ayanamsa = swe.get_ayanamsa(jd_utc)

    # Calcul Vimshottari Dasha
    dashas = calculate_vimshottari_dasha(
        planets["Chandra"].longitude,
        birth_datetime
    )

    return VedicChartData(
        name=name,
        birth_datetime=birth_datetime,
        latitude=latitude,
        longitude=longitude,
        timezone_offset=timezone_offset,
        planets=planets,
        lagna=lagna,
        houses=houses,
        ayanamsa=ayanamsa,
        dashas=dashas
    )


def calculate_vimshottari_dasha(
    moon_longitude: float,
    birth_datetime: datetime
) -> List[Dict]:
    """Calcule les Mahadashas Vimshottari.

    Args:
        moon_longitude: Longitude sidérale de la Lune
        birth_datetime: Date de naissance

    Returns:
        Liste des périodes Dasha
    """
    # Ordre et durée des Dashas (120 ans total)
    dasha_sequence = [
        ("Ketu", 7), ("Shukra", 20), ("Surya", 6), ("Chandra", 10),
        ("Mangal", 7), ("Rahu", 18), ("Guru", 16), ("Shani", 19), ("Budha", 17)
    ]

    # Déterminer Dasha de départ basé sur nakshatra de la Lune
    nak_idx = int(moon_longitude / (360.0 / 27.0))
    start_dasha_idx = nak_idx % 9

    # Calculer portion écoulée du premier Dasha
    nak_deg = moon_longitude % (360.0 / 27.0)
    elapsed_fraction = nak_deg / (360.0 / 27.0)

    # Premier Dasha (partiel)
    first_dasha_name, first_dasha_years = dasha_sequence[start_dasha_idx]
    remaining_years = first_dasha_years * (1.0 - elapsed_fraction)

    dashas = []
    current_date = birth_datetime

    # Ajouter premier Dasha partiel
    import datetime as dt
    end_date = current_date + dt.timedelta(days=remaining_years * SIDEREAL_YEAR)
    dashas.append({
        "planet": first_dasha_name,
        "start": current_date.strftime("%Y-%m-%d"),
        "end": end_date.strftime("%Y-%m-%d"),
        "years": round(remaining_years, 2)
    })

    # Ajouter Dashas suivants
    current_idx = (start_dasha_idx + 1) % 9
    last_end = end_date

    for _ in range(8):  # 8 Dashas restants
        dasha_name, dasha_years = dasha_sequence[current_idx]
        end = last_end + dt.timedelta(days=dasha_years * SIDEREAL_YEAR)
        dashas.append({
            "planet": dasha_name,
            "start": last_end.strftime("%Y-%m-%d"),
            "end": end.strftime("%Y-%m-%d"),
            "years": dasha_years
        })
        last_end = end
        current_idx = (current_idx + 1) % 9

    return dashas


def get_planets_in_house(chart: VedicChartData, house_num: int) -> List[str]:
    """Retourne les planètes dans une maison donnée.

    Args:
        chart: Données du thème
        house_num: Numéro de maison (1-12)

    Returns:
        Liste des abréviations de planètes
    """
    house_sign = chart.houses[house_num]
    planets_in = []

    # Vérifier Lagna
    if chart.lagna.sign == house_sign:
        planets_in.append(PLANET_ABBREV["Lagna"])

    # Vérifier planètes
    for planet in chart.planets.values():
        if planet.sign == house_sign:
            planets_in.append(PLANET_ABBREV[planet.name])

    return planets_in


def is_available() -> bool:
    """Vérifie si les calculs Vedic sont disponibles."""
    return SWISSEPH_AVAILABLE


# ============================================================================
# Test Module
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from datetime import datetime

    print("=== Test Vedic Calculations ===\n")

    if not SWISSEPH_AVAILABLE:
        print("ERREUR: swisseph non installé")
        exit(1)

    chart = calculate_vedic_positions(
        name="Test",
        birth_datetime=datetime(1990, 4, 15, 14, 30),
        latitude=48.8566,
        longitude=2.3522,
        timezone_offset=2.0
    )

    print(f"Ayanamsa: {chart.ayanamsa:.4f}°")
    print(f"\nLagna: {chart.lagna.sign} ({chart.lagna.nakshatra} pada {chart.lagna.pada})")

    print("\nPlanètes:")
    for name, planet in chart.planets.items():
        retro = " (R)" if planet.retrograde else ""
        print(f"  {name}: {planet.sign} {planet.degree:.1f}° - {planet.nakshatra}{retro}")

    print("\nMaisons (Whole Sign):")
    for i in range(1, 13):
        planets = get_planets_in_house(chart, i)
        planets_str = ", ".join(planets) if planets else "-"
        print(f"  Maison {i}: {chart.houses[i]} [{planets_str}]")

    print("\nDashas:")
    for d in chart.dashas[:5]:
        print(f"  {d['planet']}: {d['start']} -> {d['end']} ({d['years']} ans)")

    print("\n=== Test terminé ===")
