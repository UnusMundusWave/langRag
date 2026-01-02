"""
Filtres et helpers pour astrologie prédictive.

Système de priorités:
- P1 (CRITIQUE): Saturne/Jupiter (Carré/Opp/Conj) sur Soleil/Lune/Angles
- P2 (HAUTE): Transits sur IC/MC et Axe Nodal
- P3 (MOYENNE): Éclipses conjointes planètes natales
- P4 (RAFFINEMENT): Mars triggers (uniquement si transit lourd ±6 mois)
"""

import logging
from datetime import datetime
from typing import List, Dict
from pathlib import Path
import json

logger = logging.getLogger(__name__)


# ============================================================================
# Filtres par Priorité
# ============================================================================

def filter_priority_1(events: List[Dict]) -> List[Dict]:
    """
    Priorité 1 (CRITIQUE): Transits Saturne/Jupiter (Carré/Opp/Conj)
    sur Soleil/Lune/Angles.

    Args:
        events: Liste événements prédictifs

    Returns:
        Liste événements filtrés P1
    """
    planets = ["Saturne", "Jupiter"]
    aspects = ["Carré", "Opposition", "Conjonction"]
    targets = ["Soleil", "Lune", "Ascendant", "MC", "Milieu du Ciel"]

    filtered = []
    for event in events:
        # Vérifier planète
        if event.get("planet") not in planets:
            continue

        # Vérifier aspect + target dans description
        event_desc = event.get("event", "")
        has_aspect = any(asp in event_desc for asp in aspects)
        has_target = any(tgt in event_desc for tgt in targets)

        if has_aspect and has_target:
            filtered.append(event)

    return filtered


def filter_priority_2(events: List[Dict]) -> List[Dict]:
    """
    Priorité 2 (HAUTE): Transits sur IC/MC et Axe Nodal.

    Args:
        events: Liste événements prédictifs

    Returns:
        Liste événements filtrés P2
    """
    targets_axis = [
        "IC", "Fond du Ciel", "FC",
        "MC", "Milieu du Ciel",
        "Noeud", "Nœud"
    ]

    planets_slow = ["Saturne", "Jupiter", "Uranus", "Neptune", "Pluton"]

    filtered = []
    for event in events:
        if event.get("planet") not in planets_slow:
            continue

        event_desc = event.get("event", "")
        if any(tgt in event_desc for tgt in targets_axis):
            filtered.append(event)

    return filtered


def filter_priority_3(events: List[Dict]) -> List[Dict]:
    """
    Priorité 3 (MOYENNE): Éclipses conjointes aux planètes natales.

    Args:
        events: Liste événements prédictifs

    Returns:
        Liste événements filtrés P3
    """
    filtered = []
    for event in events:
        event_desc = event.get("event", "").lower()
        if "éclipse" in event_desc or "eclipse" in event_desc:
            filtered.append(event)

    return filtered


def filter_mars_triggers(
    events: List[Dict],
    major_transits: List[Dict],
    window_days: int = 180
) -> List[Dict]:
    """
    Priorité 4 (RAFFINEMENT): Mars uniquement comme trigger
    quand transit lourd actif.

    Args:
        events: Liste événements prédictifs
        major_transits: Liste transits lourds (P1/P2/P3)
        window_days: Fenêtre temporelle (défaut: 180 jours = ±6 mois)

    Returns:
        Liste événements Mars annotés avec trigger_for
    """
    mars_events = [e for e in events if e.get("planet") == "Mars"]

    filtered = []
    for mars_ev in mars_events:
        try:
            date_mars = datetime.strptime(mars_ev["date"], "%Y-%m-%d")

            # Chercher transit lourd dans ±window_days
            for major in major_transits:
                date_major = datetime.strptime(major["date"], "%Y-%m-%d")
                delta_days = abs((date_mars - date_major).days)

                if delta_days <= window_days:
                    # Annoter événement Mars avec transit lourd associé
                    mars_ev_copy = mars_ev.copy()
                    mars_ev_copy["trigger_for"] = major["event"]
                    mars_ev_copy["trigger_date"] = major["date"]
                    filtered.append(mars_ev_copy)
                    break
        except Exception as e:
            logger.warning(f"Erreur parsing date Mars: {e}")
            continue

    return filtered


# ============================================================================
# Helpers Formatage
# ============================================================================

def format_events_list(events: List[Dict], detailed: bool = False) -> str:
    """
    Formate liste événements pour inclusion dans prompt.

    Args:
        events: Liste événements
        detailed: Si True, ajoute explications détaillées aspects

    Returns:
        String formaté pour LLM
    """
    if not events:
        return "(Aucun événement dans cette catégorie)"

    lines = []
    for event in events:
        date = event.get("date", "?")
        age = event.get("age", 0)
        planet = event.get("planet", "?")
        description = event.get("event", "?")
        importance = event.get("importance", "?")

        # Ajouter info déclencheur si présent
        declencheur_info = ""
        if "trigger_for" in event:
            declencheur_info = f" [DÉCLENCHEUR pour: {event['trigger_for']}]"

        line = f"- {date} (âge {age:.1f} ans) - {planet}: {description} (Importance: {importance}){declencheur_info}"

        # Ajouter explications détaillées si demandé
        if detailed:
            line += format_aspect_explanation(description)

        lines.append(line)

    return "\n".join(lines)


def format_aspect_explanation(event_desc: str) -> str:
    """
    Ajoute explications détaillées pour les aspects majeurs.

    Args:
        event_desc: Description de l'événement (ex: "Carré Saturne-Soleil")

    Returns:
        String avec explications aspect
    """
    explanations = {
        "Carré": "\n  → Aspect de tension (90°) : Défi majeur, effort nécessaire, croissance par conflit",
        "Opposition": "\n  → Aspect de polarité (180°) : Confrontation, besoin d'équilibre entre deux forces",
        "Conjonction": "\n  → Aspect de fusion (0°) : Énergies mélangées, nouveau départ, intensité maximale",
        "Trigone": "\n  → Aspect d'harmonie (120°) : Facilité naturelle, talents, flux énergétique fluide",
        "Sextile": "\n  → Aspect d'opportunité (60°) : Soutien subtil, portes ouvertes si action prise",
        "Retour": "\n  → Cycle complet : Planète revient position natale, bilan + nouveau cycle"
    }

    for aspect_type, explanation in explanations.items():
        if aspect_type in event_desc:
            return explanation

    return ""


def deduplicate_events(events: List[Dict]) -> List[Dict]:
    """
    Supprime événements en double (même date + même description).

    Args:
        events: Liste événements (peut contenir doublons)

    Returns:
        Liste événements sans doublons
    """
    seen = set()
    deduplicated = []

    for event in events:
        key = (event.get("date"), event.get("event"))
        if key not in seen:
            seen.add(key)
            deduplicated.append(event)

    return deduplicated


# ============================================================================
# Chargement Données Prédictives
# ============================================================================

def load_predictive_data(birth_json_path: str) -> Dict:
    """
    Charge le fichier _predictive.json associé au thème natal.

    Args:
        birth_json_path: Chemin vers fichier JSON thème natal
                        (ex: Christophe_1971-10-20.json)

    Returns:
        Dict avec events prédictifs ou {"events": []} si non trouvé

    Example:
        >>> data = load_predictive_data("data/Christophe_1971-10-20.json")
        >>> len(data["events"])
        10523
    """
    birth_path = Path(birth_json_path)

    # Construire chemin _predictive.json
    predictive_path = birth_path.parent / f"{birth_path.stem}_predictive.json"

    if not predictive_path.exists():
        logger.warning(f"Fichier prédictif non trouvé: {predictive_path}")
        return {"events": []}

    try:
        with open(predictive_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        num_events = len(data.get("events", []))
        logger.info(f"Données prédictives chargées: {num_events} événements")

        return data

    except Exception as e:
        logger.error(f"Erreur chargement prédictif: {e}")
        return {"events": []}


# ============================================================================
# Regroupement par Période
# ============================================================================

def group_by_life_periods(
    events: List[Dict],
    current_age: float,
    past: bool = True
) -> Dict[str, List[Dict]]:
    """
    Regroupe événements par périodes de vie.

    Args:
        events: Liste événements
        current_age: Age actuel
        past: True pour passé (enfance/jeune/maturité),
              False pour futur (court/moyen/long terme)

    Returns:
        Dict avec clés de périodes et listes d'événements
    """
    if past:
        # Périodes passées
        groups = {
            "enfance": [e for e in events if 0 <= e["age"] <= 21],
            "jeune_adulte": [e for e in events if 22 <= e["age"] <= 35],
            "maturite": [e for e in events if 36 <= e["age"] <= current_age]
        }
    else:
        # Périodes futures
        groups = {
            "court_terme": [
                e for e in events
                if current_age < e["age"] <= current_age + 5
            ],
            "moyen_terme": [
                e for e in events
                if current_age + 5 < e["age"] <= current_age + 25
            ],
            "long_terme": [
                e for e in events
                if current_age + 25 < e["age"] <= 120
            ]
        }

    return groups


# ============================================================================
# Statistiques
# ============================================================================

def select_top_events(events: List[Dict], max_count: int = 15) -> List[Dict]:
    """
    Sélectionne les événements les plus importants.

    Args:
        events: Liste événements (déjà filtrés par priorité)
        max_count: Nombre maximum d'événements à garder

    Returns:
        Liste triée des top événements (max max_count)

    Strategy:
        1. Trier par importance (Haute > Moyenne > Faible)
        2. Puis par date (chronologique)
        3. Limiter à max_count
    """
    if not events:
        return []

    # Scores importance
    importance_scores = {
        "Haute": 3,
        "Moyenne": 2,
        "Faible": 1,
        "Très Haute": 4
    }

    # Trier par importance DESC, puis date ASC
    sorted_events = sorted(
        events,
        key=lambda e: (
            -importance_scores.get(e.get("importance", "Moyenne"), 2),
            e.get("date", "")
        )
    )

    return sorted_events[:max_count]


def get_events_stats(events: List[Dict]) -> Dict:
    """
    Calcule statistiques sur événements.

    Args:
        events: Liste événements

    Returns:
        Dict avec statistiques
    """
    if not events:
        return {"total": 0}

    planets = {}
    importances = {}

    for event in events:
        planet = event.get("planet", "Unknown")
        importance = event.get("importance", "Unknown")

        planets[planet] = planets.get(planet, 0) + 1
        importances[importance] = importances.get(importance, 0) + 1

    return {
        "total": len(events),
        "planets": planets,
        "importances": importances,
        "date_range": (
            events[0]["date"] if events else None,
            events[-1]["date"] if events else None
        )
    }
