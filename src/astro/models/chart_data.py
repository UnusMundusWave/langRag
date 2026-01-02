"""Modèles de données pour graphiques astrologiques.

Définit les structures de données pour les requêtes de génération
et les charts générés.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional, Dict, List, Any


class Granularity(Enum):
    """Niveaux de détail pour la génération de charts."""

    # Western
    MINIMAL = "minimal"       # Roue natale seule
    STANDARD = "standard"     # Roue + grille aspects
    COMPLETE = "complete"     # Roue + aspects + maisons + transits

    # Vedic
    VEDIC_BASIC = "vedic_basic"   # Rasi + Navamsa
    VEDIC_FULL = "vedic_full"     # Rasi + Navamsa + Vargas + Dasha


class ChartType(Enum):
    """Types de graphiques disponibles."""

    # Western
    NATAL_WHEEL = "natal_wheel"
    ASPECT_GRID = "aspect_grid"
    HOUSE_WHEEL = "house_wheel"
    TRANSIT_OVERLAY = "transit_overlay"

    # Vedic
    RASI_SOUTH = "rasi_south"       # Sud Indien (défaut)
    RASI_NORTH = "rasi_north"       # Nord Indien
    NAVAMSA = "navamsa"             # D9
    VARGA_D2 = "varga_d2"           # Hora
    VARGA_D3 = "varga_d3"           # Drekkana
    VARGA_D10 = "varga_d10"         # Dasamsa
    DASHA_TIMELINE = "dasha_timeline"


@dataclass
class ChartRequest:
    """Requête de génération de chart astrologique."""

    name: str
    birth_datetime: datetime
    latitude: float
    longitude: float
    timezone: str = "UTC"
    granularity: Granularity = Granularity.STANDARD

    # Options avancées
    house_system: str = "Placidus"  # Western: Placidus, Koch, Equal, Whole
    ayanamsa: str = "Lahiri"        # Vedic: Lahiri, Raman, KP

    def __post_init__(self):
        """Validation des paramètres."""
        if not -90 <= self.latitude <= 90:
            raise ValueError(f"Latitude invalide: {self.latitude}")
        if not -180 <= self.longitude <= 180:
            raise ValueError(f"Longitude invalide: {self.longitude}")


@dataclass
class GeneratedChart:
    """Chart astrologique généré."""

    chart_type: ChartType
    svg_path: Path
    png_path: Optional[Path] = None
    width_cm: float = 8.0
    caption: str = ""

    # Métadonnées
    generation_time: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Générer caption par défaut si vide."""
        if not self.caption:
            captions = {
                ChartType.NATAL_WHEEL: "Roue Natale",
                ChartType.ASPECT_GRID: "Grille des Aspects",
                ChartType.HOUSE_WHEEL: "Roue des Maisons",
                ChartType.TRANSIT_OVERLAY: "Transits",
                ChartType.RASI_SOUTH: "Rasi (Sud Indien)",
                ChartType.RASI_NORTH: "Rasi (Nord Indien)",
                ChartType.NAVAMSA: "Navamsa (D9)",
                ChartType.VARGA_D2: "Hora (D2)",
                ChartType.VARGA_D3: "Drekkana (D3)",
                ChartType.VARGA_D10: "Dasamsa (D10)",
                ChartType.DASHA_TIMELINE: "Chronologie Dasha",
            }
            self.caption = captions.get(self.chart_type, str(self.chart_type.value))

    @property
    def exists(self) -> bool:
        """Vérifie si les fichiers existent."""
        svg_ok = self.svg_path.exists() if self.svg_path else False
        png_ok = self.png_path.exists() if self.png_path else True  # PNG optionnel
        return svg_ok and png_ok


@dataclass
class PlanetPosition:
    """Position planétaire pour calculs."""

    planet: str
    longitude: float  # 0-360
    latitude: float = 0.0
    speed: float = 0.0
    retrograde: bool = False

    @property
    def sign(self) -> str:
        """Retourne le signe zodiacal."""
        signs = [
            "Bélier", "Taureau", "Gémeaux", "Cancer",
            "Lion", "Vierge", "Balance", "Scorpion",
            "Sagittaire", "Capricorne", "Verseau", "Poissons"
        ]
        return signs[int(self.longitude / 30)]

    @property
    def sign_degree(self) -> float:
        """Degré dans le signe (0-30)."""
        return self.longitude % 30

    @property
    def house(self) -> int:
        """Maison (1-12) basée sur position."""
        return int(self.longitude / 30) + 1


@dataclass
class AspectData:
    """Aspect entre deux planètes."""

    planet1: str
    planet2: str
    aspect_type: str  # conjunction, opposition, trine, square, sextile
    orb: float
    applying: bool = True  # True si aspect se resserre

    @property
    def symbol(self) -> str:
        """Symbole de l'aspect."""
        symbols = {
            "conjunction": "☌",
            "opposition": "☍",
            "trine": "△",
            "square": "□",
            "sextile": "⚹",
        }
        return symbols.get(self.aspect_type, "?")


@dataclass
class ChartData:
    """Données complètes d'un thème astrologique."""

    request: ChartRequest
    planets: List[PlanetPosition] = field(default_factory=list)
    aspects: List[AspectData] = field(default_factory=list)
    houses: List[float] = field(default_factory=list)  # Cuspides (12)

    # Vedic spécifique
    nakshatra: Optional[str] = None
    pada: Optional[int] = None
    ayanamsa_value: Optional[float] = None

    @property
    def ascendant(self) -> Optional[float]:
        """Longitude de l'Ascendant."""
        return self.houses[0] if self.houses else None
