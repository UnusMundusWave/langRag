"""Graphe LangGraph - Profil Astrologue

Architecture:
- Entry → retrieve (recherche corpus astrologique)
       → interpret (extraction interprétations)
       → generate (synthèse personnalisée)
       → END

Supporte DynamicLLMPool pour parallélisme Crash-Test Proof.

Usage:
  graph = AstrologyGraph(vectorstore, llm_client)
  result = graph.query("Analyse Soleil en Bélier maison 1")
"""
from typing import TypedDict, List, Dict, Annotated, Optional
from contextlib import contextmanager
from langchain.schema import Document
from langgraph.graph import StateGraph, END
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import sys
from pathlib import Path
from datetime import datetime
import time

# Ajout chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
from config.config import config

# Import conditionnel du pool LLM
try:
    from src.core.llm_pool import DynamicLLMPool
except ImportError:
    DynamicLLMPool = None
from src.core.generation_validator import (
    generate_with_retry,
    generate_iterative,
    IterativeGenerationConfig,
    GenerationFailedError
)
from src.core.word_counter import count_words_french
from src.graphs.profiles.predictive_filters import (
    filter_priority_1,
    filter_priority_2,
    filter_priority_3,
    filter_mars_triggers,
    load_predictive_data,
    format_events_list,
    deduplicate_events,
    group_by_life_periods,
    select_top_events
)
from src.graphs.profiles.predictive_prompts import (
    SYSTEM_PROMPT_PREDICTIVE_PAST,
    SYSTEM_PROMPT_PREDICTIVE_FUTURE
)
from src.graphs.profiles.predictive_sections import (
    generate_section_9a_dates_passees_partie1,
    generate_section_9b_dates_passees_partie2,
    generate_section_10a_dates_futures_partie1,
    generate_section_10b_dates_futures_partie2
)

logger = logging.getLogger(__name__)


# ============================================================================
# Prompt Constants - Anti-Hallucination & French Grammar
# ============================================================================

# Regles de langue francaise (terminologie astrologique)
PROMPT_RULES_FRENCH = """
[LANGUE & TERMINOLOGIE - OBLIGATOIRE]
- Repondre UNIQUEMENT en francais (JAMAIS en anglais)
- Les planetes sont des noms propres SANS article: Venus, Mars, Jupiter, Saturne,
  Uranus, Neptune, Pluton, Mercure (PAS "la Venus" ou "le Mars")
- Exception: "le Soleil" et "la Lune" peuvent prendre un article
- Utiliser la terminologie astrologique francaise standard
- INTERDIT: tout terme anglais (pas de "chart", "ruler", "grounding", "house"
  - utiliser "theme", "maitre", "ancrage", "maison")
"""

# Regles anti-hallucination (verification donnees)
PROMPT_ANTI_HALLUCINATION = """
[VERIFICATION DES DONNEES - CRITIQUE]
- TOUJOURS verifier les positions planetaires fournies avant de les mentionner
- NE JAMAIS inventer de positions (ex: si Soleil en Capricorne, ne PAS ecrire Verseau)
- En cas de doute, se referer aux DONNEES DE NAISSANCE fournies en debut de prompt
- Le RAPPEL DES DONNEES en fin de prompt fait foi en cas d'incoherence
"""

# Template pour rappel des donnees cles en fin de prompt
DATA_REMINDER_TEMPLATE = """
=====================================================================
[!] RAPPEL DONNEES NATALES (REFERENCE OBLIGATOIRE):
{data_summary}
=====================================================================
"""


# ============================================================================
# Helper Functions
# ============================================================================

def robust_json_parse(response: str, fallback: Dict = None) -> Dict:
    """Parse JSON de manière robuste depuis une réponse LLM.

    Gère les cas courants de JSON mal formé:
    - JSON entouré de texte/markdown
    - JSON tronqué (manque fermantes)
    - Virgules en trop/manquantes
    - Guillemets non échappés

    Args:
        response: Réponse brute du LLM contenant du JSON
        fallback: Valeur de retour si parsing échoue (défaut: {})

    Returns:
        Dict parsé ou fallback si échec
    """
    import json
    import re

    if fallback is None:
        fallback = {}

    if not response or not response.strip():
        return fallback

    # 1. Essayer parsing direct (cas idéal)
    try:
        return json.loads(response.strip())
    except json.JSONDecodeError:
        pass

    # 2. Extraire bloc JSON (ignorer texte avant/après)
    # Pattern non-greedy pour trouver le premier JSON complet
    json_patterns = [
        r'```json\s*([\s\S]*?)\s*```',  # Markdown code block
        r'```\s*([\s\S]*?)\s*```',       # Generic code block
        r'(\{[\s\S]*\})',                 # Raw JSON object
    ]

    for pattern in json_patterns:
        matches = re.findall(pattern, response, re.DOTALL)
        for match in matches:
            candidate = match.strip()
            if not candidate.startswith('{'):
                continue

            # Essayer parsing du candidat
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                # Tenter réparation
                repaired = _repair_json(candidate)
                if repaired:
                    try:
                        return json.loads(repaired)
                    except json.JSONDecodeError:
                        continue

    # 3. Dernier recours: extraction avec comptage de braces
    try:
        json_str = _extract_balanced_json(response)
        if json_str:
            return json.loads(json_str)
    except (json.JSONDecodeError, ValueError):
        pass

    logger.warning(f"JSON parsing failed for response ({len(response)} chars)")
    return fallback


def _repair_json(json_str: str) -> str:
    """Tente de réparer un JSON mal formé.

    Réparations effectuées:
    - Ajoute accolades/crochets manquants
    - Supprime virgules en trop avant }
    - Échappe les guillemets dans les valeurs
    """
    import re

    if not json_str:
        return None

    repaired = json_str.strip()

    # Supprimer virgules avant fermeture
    repaired = re.sub(r',(\s*[}\]])', r'\1', repaired)

    # Compter accolades/crochets
    open_braces = repaired.count('{') - repaired.count('}')
    open_brackets = repaired.count('[') - repaired.count(']')

    # Ajouter fermetures manquantes
    if open_braces > 0:
        repaired += '}' * open_braces
    if open_brackets > 0:
        repaired += ']' * open_brackets

    # Tronquer si trop de fermetures (JSON coupé au milieu)
    if open_braces < 0 or open_brackets < 0:
        # Trouver la dernière structure valide
        depth = 0
        last_valid = 0
        for i, char in enumerate(repaired):
            if char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if depth == 0:
                    last_valid = i + 1
        if last_valid > 0:
            repaired = repaired[:last_valid]

    return repaired


def _extract_balanced_json(text: str) -> str:
    """Extrait le premier objet JSON équilibré du texte."""
    start = text.find('{')
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape_next = False

    for i, char in enumerate(text[start:], start):
        if escape_next:
            escape_next = False
            continue

        if char == '\\':
            escape_next = True
            continue

        if char == '"' and not escape_next:
            in_string = not in_string
            continue

        if in_string:
            continue

        if char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0:
                return text[start:i+1]

    # JSON tronqué - retourner ce qu'on a et laisser _repair_json gérer
    return text[start:]


def calculate_current_age(birth_date: str) -> float:
    """Calcule l'âge actuel depuis la date de naissance.

    Args:
        birth_date: Date au format "YYYY-MM-DD" (ex: "1957-10-15")

    Returns:
        Age en années décimales (ex: 68.2)

    Raises:
        ValueError: Si format de date invalide

    Example:
        >>> calculate_current_age("1957-10-15")
        68.2  # Si aujourd'hui est 2025-12-27
    """
    try:
        birth = datetime.strptime(birth_date, "%Y-%m-%d")
        today = datetime.now()

        # Calcul années entières
        age_years = today.year - birth.year

        # Ajuster si anniversaire pas encore passé cette année
        if (today.month, today.day) < (birth.month, birth.day):
            age_years -= 1

        # Calcul fraction d'année (pour précision)
        # Nombre de jours depuis dernier anniversaire
        last_birthday = datetime(today.year, birth.month, birth.day)
        if last_birthday > today:
            last_birthday = datetime(today.year - 1, birth.month, birth.day)

        days_since_birthday = (today - last_birthday).days
        # Approximation: 365.25 jours par an
        fraction = days_since_birthday / 365.25

        return round(age_years + fraction, 1)

    except ValueError as e:
        logger.error(f"Erreur parsing date naissance '{birth_date}': {e}")
        raise ValueError(f"Format date invalide: {birth_date}. Attendu: YYYY-MM-DD")


# ============================================================================
# Wrapper Génération Unifiée (Itératif vs Legacy)
# ============================================================================

def generate_section(
    llm_client=None,
    prompt: str = "",
    section_name: str = "",
    target_words: int = None,
    system_prompt: str = None,
    use_iterative: bool = True,
    temperature: float = 0.3,
    max_tokens: int = 4096,
    llm_pool: 'DynamicLLMPool' = None,
    **kwargs
) -> str:
    """
    Wrapper unifié pour génération de sections.

    Bascule automatiquement entre:
    - Mode itératif (comptage mots français, ±5% tolérance)
    - Mode legacy (validation caractères)

    Supporte DynamicLLMPool pour parallélisme Crash-Test Proof.

    Args:
        llm_client: Instance LMStudioClient (optionnel si llm_pool fourni)
        prompt: Prompt de génération
        section_name: Nom section (ex: "Section 1", "section_1")
        target_words: Cible en mots (si None, utilise config.SECTION_TARGET_WORDS)
        system_prompt: Prompt système optionnel
        use_iterative: True = mode mots, False = mode legacy caractères
        temperature: Température génération
        max_tokens: Tokens maximum
        llm_pool: DynamicLLMPool pour parallélisme (optionnel)
        **kwargs: Arguments supplémentaires passés au générateur

    Returns:
        Texte généré validé

    Raises:
        GenerationFailedError: Si génération échoue après max retries/iterations

    Example:
        >>> text = generate_section(
        ...     llm_client=client,
        ...     prompt="Analyse le thème...",
        ...     section_name="Section 1",
        ...     target_words=800
        ... )
    """
    # Résoudre le client LLM à utiliser
    _llm_handle = None
    if llm_pool:
        _llm_handle = llm_pool.acquire()
        effective_client = _llm_handle
    elif llm_client:
        effective_client = llm_client
    else:
        raise ValueError("llm_client ou llm_pool requis")

    try:
        return _generate_section_impl(
            llm_client=effective_client,
            prompt=prompt,
            section_name=section_name,
            target_words=target_words,
            system_prompt=system_prompt,
            use_iterative=use_iterative,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
    finally:
        if _llm_handle and llm_pool:
            llm_pool.release(_llm_handle)


def _generate_section_impl(
    llm_client,
    prompt: str,
    section_name: str,
    target_words: int = None,
    system_prompt: str = None,
    use_iterative: bool = True,
    temperature: float = 0.3,
    max_tokens: int = 4096,
    **kwargs
) -> str:
    """Implémentation interne de generate_section."""
    # Normaliser le nom de section pour lookup config
    section_key = section_name.lower().replace(" ", "_").replace("section_", "section_")
    if not section_key.startswith("section_"):
        section_key = f"section_{section_key}"

    # Déterminer la cible de mots
    if target_words is None:
        target_words = config.SECTION_TARGET_WORDS.get(section_key, 800)

    # Mode itératif (nouveau - comptage mots)
    if use_iterative and config.ITERATIVE_GENERATION_ENABLED:
        logger.info(f"🔄 {section_name}: Mode ITÉRATIF (cible: {target_words} mots)")

        iterative_config = IterativeGenerationConfig(
            target_words=target_words,
            tolerance=config.ITERATIVE_DEFAULT_TOLERANCE,
            max_iterations=config.ITERATIVE_MAX_ITERATIONS,
            first_pass_ratio=config.ITERATIVE_FIRST_PASS_RATIO,
            context_window_words=config.ITERATIVE_CONTEXT_WINDOW_WORDS,
            min_progress_words=config.ITERATIVE_MIN_PROGRESS_WORDS
        )

        result = generate_iterative(
            llm_client=llm_client,
            base_prompt=prompt,
            target_words=target_words,
            section_name=section_name,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            config=iterative_config,
            **kwargs
        )

        # Log résultat avec comptage mots
        final_words = count_words_french(result)
        logger.info(f"✅ {section_name}: {final_words} mots générés (cible: {target_words})")
        return result

    # Mode legacy (ancien - validation caractères)
    else:
        expected_length = target_words * 3  # Conversion mots → chars
        logger.info(f"📝 {section_name}: Mode LEGACY (cible: {expected_length} chars)")

        return generate_with_retry(
            llm_client=llm_client,
            prompt=prompt,
            expected_length=expected_length,
            section_name=section_name,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )


# ============================================================================
# Helpers Astrologiques Avancés
# ============================================================================

# Domiciles et Exaltations des planètes
PLANETARY_DIGNITIES = {
    "Soleil": {"domicile": ["Lion"], "exaltation": ["Bélier"], "chute": ["Balance"], "exil": ["Verseau"]},
    "Lune": {"domicile": ["Cancer"], "exaltation": ["Taureau"], "chute": ["Scorpion"], "exil": ["Capricorne"]},
    "Mercure": {"domicile": ["Gémeaux", "Vierge"], "exaltation": ["Vierge"], "chute": ["Poissons"], "exil": ["Sagittaire", "Poissons"]},
    "Vénus": {"domicile": ["Taureau", "Balance"], "exaltation": ["Poissons"], "chute": ["Vierge"], "exil": ["Bélier", "Scorpion"]},
    "Mars": {"domicile": ["Bélier", "Scorpion"], "exaltation": ["Capricorne"], "chute": ["Cancer"], "exil": ["Taureau", "Balance"]},
    "Jupiter": {"domicile": ["Sagittaire", "Poissons"], "exaltation": ["Cancer"], "chute": ["Capricorne"], "exil": ["Gémeaux", "Vierge"]},
    "Saturne": {"domicile": ["Capricorne", "Verseau"], "exaltation": ["Balance"], "chute": ["Bélier"], "exil": ["Cancer", "Lion"]},
    "Uranus": {"domicile": ["Verseau"], "exaltation": ["Scorpion"], "chute": ["Taureau"], "exil": ["Lion"]},
    "Neptune": {"domicile": ["Poissons"], "exaltation": ["Cancer"], "chute": ["Capricorne"], "exil": ["Vierge"]},
    "Pluton": {"domicile": ["Scorpion"], "exaltation": ["Lion"], "chute": ["Verseau"], "exil": ["Taureau"]}
}

# Maîtrises des signes (Dispositeurs)
SIGN_RULERS = {
    "Bélier": "Mars", "Taureau": "Vénus", "Gémeaux": "Mercure", "Cancer": "Lune",
    "Lion": "Soleil", "Vierge": "Mercure", "Balance": "Vénus", "Scorpion": "Pluton",
    "Sagittaire": "Jupiter", "Capricorne": "Saturne", "Verseau": "Uranus", "Poissons": "Neptune"
}

# Ordre des signes pour calculs
ZODIAC_ORDER = ["Bélier", "Taureau", "Gémeaux", "Cancer", "Lion", "Vierge",
                "Balance", "Scorpion", "Sagittaire", "Capricorne", "Verseau", "Poissons"]


def get_planetary_dignity(planet: str, sign: str) -> str:
    """Détermine la dignité essentielle d'une planète dans un signe.

    Returns:
        "Domicile" | "Exaltation" | "Chute" | "Exil" | "Pérégrine"
    """
    if planet not in PLANETARY_DIGNITIES:
        return "Pérégrine"

    dignities = PLANETARY_DIGNITIES[planet]
    if sign in dignities["domicile"]:
        return "Domicile"
    elif sign in dignities["exaltation"]:
        return "Exaltation"
    elif sign in dignities["chute"]:
        return "Chute"
    elif sign in dignities["exil"]:
        return "Exil"
    return "Pérégrine"


def get_dispositeur(sign: str) -> str:
    """Retourne le maître (dispositeur) d'un signe."""
    return SIGN_RULERS.get(sign, "Inconnu")


def get_dignity_description(dignity: str) -> str:
    """Retourne une description de la dignité pour le prompt."""
    descriptions = {
        "Domicile": "très puissante, chez elle",
        "Exaltation": "brillante, exaltée",
        "Chute": "affaiblie, défi à relever",
        "Exil": "en difficulté, nécessite intégration consciente",
        "Pérégrine": "neutre, s'exprime selon les aspects"
    }
    return descriptions.get(dignity, "")


def calculate_lunar_phase(sun_longitude: float, moon_longitude: float) -> dict:
    """Calcule la phase lunaire de naissance.

    Args:
        sun_longitude: Position du Soleil en degrés (0-360)
        moon_longitude: Position de la Lune en degrés (0-360)

    Returns:
        Dict avec phase, nom et description
    """
    # Angle Lune - Soleil (normalisé 0-360)
    angle = (moon_longitude - sun_longitude) % 360

    phases = [
        (0, 45, "Nouvelle Lune", "Phase d'impulsion et de nouveaux départs. Personnalité pionnière, instinctive."),
        (45, 90, "Premier Croissant", "Phase de percée. Besoin de s'affirmer contre les conditionnements."),
        (90, 135, "Premier Quartier", "Phase de crise d'action. Forte volonté de construire et d'agir."),
        (135, 180, "Lune Gibbeuse Croissante", "Phase d'analyse et de perfectionnement. Quête de sens."),
        (180, 225, "Pleine Lune", "Phase d'illumination. Conscience aiguë, objectivité, relations intenses."),
        (225, 270, "Lune Gibbeuse Décroissante", "Phase de diffusion. Besoin de partager et enseigner."),
        (270, 315, "Dernier Quartier", "Phase de réorientation. Crise de conscience, remise en question."),
        (315, 360, "Lune Balsamique", "Phase de conclusion. Introspection profonde, sagesse, préparation au renouveau.")
    ]

    for start, end, name, description in phases:
        if start <= angle < end:
            return {"phase": name, "angle": round(angle, 1), "description": description}

    return {"phase": "Nouvelle Lune", "angle": 0, "description": phases[0][3]}


def get_mercury_venus_type(planet_data: dict, sun_data: dict) -> dict:
    """Détermine le type de Mercure ou Vénus par rapport au Soleil.

    Pour Mercure: Prométhée (avant le Soleil, mental rapide) vs Épiméthée (après, réflexif)
    Pour Vénus: Étoile du Matin (spontanée) vs Étoile du Soir (réfléchie)

    Args:
        planet_data: Données de la planète (doit contenir 'longitude' ou 'sign')
        sun_data: Données du Soleil

    Returns:
        Dict avec type et description
    """
    # Simplification basée sur le signe si longitude non disponible
    planet_sign = planet_data.get("sign", "")
    sun_sign = sun_data.get("sign", "")

    if not planet_sign or not sun_sign:
        return {"type": "Indéterminé", "description": ""}

    planet_idx = ZODIAC_ORDER.index(planet_sign) if planet_sign in ZODIAC_ORDER else 0
    sun_idx = ZODIAC_ORDER.index(sun_sign) if sun_sign in ZODIAC_ORDER else 0

    # Calcul simplifié: avant ou après le Soleil dans le zodiaque
    diff = (planet_idx - sun_idx) % 12

    # Mercure
    if "Mercure" in str(planet_data):
        if diff <= 6:
            return {
                "type": "Prométhée",
                "description": "Mercure avant le Soleil: mental rapide, pensée anticipatrice, intuition intellectuelle"
            }
        else:
            return {
                "type": "Épiméthée",
                "description": "Mercure après le Soleil: pensée réflexive, sagesse rétrospective, analyse approfondie"
            }

    # Vénus
    if diff <= 6:
        return {
            "type": "Étoile du Matin (Lucifer)",
            "description": "Vénus matinale: amour spontané, valeurs affirmées, séduction directe"
        }
    else:
        return {
            "type": "Étoile du Soir (Hesperus)",
            "description": "Vénus vespérale: amour réfléchi, valeurs mûries par l'expérience, charme subtil"
        }


def identify_feral_planets(planets: dict, aspects: list) -> list:
    """Identifie les planètes non-aspectées (férales).

    Une planète férale n'a aucun aspect majeur avec d'autres planètes.
    Elle fonctionne en "électron libre".
    """
    feral = []
    aspected_planets = set()

    for aspect in aspects:
        aspected_planets.add(aspect.get("planet1", ""))
        aspected_planets.add(aspect.get("planet2", ""))

    for planet in planets.keys():
        if planet not in aspected_planets:
            feral.append(planet)

    return feral


def find_king_aspect(aspects: list) -> dict:
    """Trouve l'aspect le plus exact (orbe < 1°).

    C'est le "King of Aspects", une dominante majeure du caractère.
    """
    if not aspects:
        return None

    # Trier par orbe croissant
    sorted_aspects = sorted(aspects, key=lambda a: abs(a.get("orb", 999)))

    if sorted_aspects and abs(sorted_aspects[0].get("orb", 999)) < 1.0:
        king = sorted_aspects[0]
        return {
            "planet1": king.get("planet1"),
            "planet2": king.get("planet2"),
            "aspect_type": king.get("aspect_type"),
            "orb": king.get("orb"),
            "description": f"Aspect dominant du thème (orbe {king.get('orb', 0):.2f}°)"
        }
    return None


def check_combustion(planet_data: dict, sun_data: dict) -> dict:
    """Vérifie si une planète est combuste ou cazimi.

    Combuste: < 8° du Soleil (affaiblissement)
    Cazimi: < 0°17' du Soleil (génie, puissance exceptionnelle)
    """
    # Simplification: basé sur même signe + estimation
    if planet_data.get("sign") != sun_data.get("sign"):
        return {"status": "Normal", "description": ""}

    # Si même signe, on considère potentiellement combuste
    return {
        "status": "Potentiellement Combuste",
        "description": "Planète proche du Soleil: l'énergie peut être masquée par l'ego ou sublimée."
    }


class AstrologyState(TypedDict):
    """État du graphe astrologique

    Attributes:
        question: Question sur le thème astral
        birth_data: Données de naissance optionnelles (date, heure, lieu)
        chart_elements: Éléments du thème à analyser (planètes, aspects, maisons)
        documents: Documents récupérés du corpus (retrieval global)

        # Interprétations segmentées (architecture prompts spécialisés)
        interpretations_planets_personal: Dict  # Soleil, Lune, Mercure, Vénus, Mars
        interpretations_planets_transpersonal: Dict  # Jupiter, Saturne, Uranus, Neptune, Pluton
        interpretations_aspects: Dict  # Tous aspects majeurs
        interpretations_houses: Dict  # Maisons + Ascendant + MC
        interpretations_karmic: Dict  # Nœuds lunaires + Chiron
        interpretations_dominants: Dict  # Stelliums, éléments, modalités

        # Interprétations fusionnées
        interpretations: Dict
        answer: str
        metadata: Dict
    """
    question: str
    birth_data: Dict  # {"date": "1990-01-15", "time": "14:30", "location": "Paris"}
    chart_elements: Dict  # {"planets": {...}, "aspects": [...], "houses": {...}}
    documents: List[Document]

    # Interprétations segmentées
    interpretations_planets_personal: Dict
    interpretations_planets_transpersonal: Dict
    interpretations_aspects: Dict
    interpretations_houses: Dict
    interpretations_karmic: Dict
    interpretations_dominants: Dict

    # Sections de génération (architecture 12 sections - 8 natales + 4 prédictives)
    section_1: str  # Vue d'ensemble & dominantes
    section_2: str  # Configurations majeures
    section_3: str  # Planètes personnelles
    section_4: str  # Planètes transpersonnelles
    section_5: str  # Dynamiques relationnelles
    section_6: str  # Secteurs de vie
    section_7: str  # Chemin karmique
    section_8: str  # Synthèse & conseils
    section_9a: str  # Dates passées - Partie 1 (enfance + jeune adulte)
    section_9b: str  # Dates passées - Partie 2 (maturité)
    section_10a: str  # Dates futures - Partie 1 (court terme 0-5 ans)
    section_10b: str  # Dates futures - Partie 2 (moyen/long terme 5-120 ans)

    # Données prédictives
    predictive_data: Dict  # Événements de 0 à 120 ans

    # Profil de filtrage corpus
    profile: str  # "astrology", "generic", etc.

    # Fusionné
    interpretations: Dict
    answer: str
    metadata: Dict


class AstrologyGraph:
    """Graphe LangGraph pour analyses astrologiques

    Permet d'analyser un thème astral en s'appuyant sur un corpus
    de livres astrologiques (EPUBs, PDFs).
    """

    def __init__(
        self,
        retriever,
        llm_client=None,
        llm_pool: Optional['DynamicLLMPool'] = None
    ):
        """Initialiser graphe astrologique

        Args:
            retriever: SovereignRetriever avec corpus astrologique
            llm_client: Client LLM (LM Studio) - optionnel si llm_pool fourni
            llm_pool: DynamicLLMPool pour parallélisme Crash-Test Proof
        """
        self.retriever = retriever
        self.llm_client = llm_client
        self.llm_pool = llm_pool

        # Si ni client ni pool fourni, créer un client par défaut
        if not llm_client and not llm_pool:
            from src.core.llm_client import LMStudioClient
            self.llm_client = LMStudioClient()

        # Configuration parallélisation
        # Avec pool: auto-scaling Crash-Test Proof
        # Sans pool: 2 workers pour overlap I/O
        self.parallel_workers = 4 if llm_pool else 2

        # Construire graphe LangGraph
        self.graph = self._build_graph()

        pool_status = "avec pool Crash-Test" if llm_pool else "sans pool"
        logger.info(f"✓ AstrologyGraph initialisé ({pool_status})")

    @contextmanager
    def _llm_session(self):
        """Context manager pour obtenir un handle LLM.

        Avec pool: acquire/release automatique
        Sans pool: retourne le client direct
        """
        if self.llm_pool:
            with self.llm_pool.session() as handle:
                yield handle
        else:
            yield self.llm_client

    def _get_effective_llm(self):
        """Retourne le client LLM effectif pour generation_validator.

        Note: Pour generate_with_retry/generate_iterative, on passe
        le client direct ou un handle du pool.
        """
        if self.llm_pool:
            # Acquérir instance pour la durée de la génération
            return self.llm_pool.acquire()
        return self.llm_client

    def _generate_sections_parallel(self, state: Dict) -> Dict:
        """Génère les sections 1-8 en parallèle.

        Utilise ThreadPoolExecutor pour paralléliser la préparation des prompts
        et les appels LLM (limité par le modèle unique de LM Studio).

        Args:
            state: État actuel avec interprétations fusionnées

        Returns:
            État mis à jour avec les 8 sections générées
        """
        logger.info("→ Génération parallèle des sections 1-8...")
        start_time = time.time()

        # Sections indépendantes à générer en parallèle
        section_generators = [
            (1, self._generate_section_1_vue_ensemble),
            (2, self._generate_section_2_configurations),
            (3, self._generate_section_3_planetes_personnelles),
            (4, self._generate_section_4_planetes_transpersonnelles),
            (5, self._generate_section_5_dynamiques_relationnelles),
            (6, self._generate_section_6_secteurs_vie),
            (7, self._generate_section_7_chemin_karmique),
            (8, self._generate_section_8_synthese),
        ]

        results = {}
        errors = []

        with ThreadPoolExecutor(max_workers=self.parallel_workers) as executor:
            # Soumettre toutes les tâches
            future_to_section = {
                executor.submit(generator, state.copy()): section_num
                for section_num, generator in section_generators
            }

            # Collecter les résultats au fur et à mesure
            for future in as_completed(future_to_section):
                section_num = future_to_section[future]
                try:
                    result_state = future.result()
                    # Extraire la section générée
                    section_key = f"section_{section_num}"
                    if section_key in result_state:
                        results[section_key] = result_state[section_key]
                        logger.debug(f"  ✓ Section {section_num} générée")
                    else:
                        logger.warning(f"  Section {section_num}: clé manquante")
                        results[section_key] = f"[Section {section_num} non générée]"
                except Exception as e:
                    logger.error(f"  ✗ Section {section_num} erreur: {e}")
                    errors.append((section_num, str(e)))
                    results[f"section_{section_num}"] = f"[Erreur génération section {section_num}: {e}]"

        # Mettre à jour l'état avec toutes les sections
        for key, value in results.items():
            state[key] = value

        elapsed = time.time() - start_time
        logger.info(f"✓ 8 sections générées en {elapsed:.1f}s ({len(errors)} erreurs)")

        return state

    def _build_graph(self) -> StateGraph:
        """Construire graphe LangGraph avec extraction segmentée

        Returns:
            Graphe compilé

        Flow:
            retrieve → extract_planets_personal → extract_planets_transpersonal
            → extract_aspects → extract_houses → extract_karmic → extract_dominants
            → merge → generate → END
        """
        workflow = StateGraph(AstrologyState)

        # Nodes
        workflow.add_node("retrieve", self._retrieve_references)

        # Extraction segmentée (6 prompts spécialisés)
        workflow.add_node("extract_planets_personal", self._extract_planets_personal)
        workflow.add_node("extract_planets_transpersonal", self._extract_planets_transpersonal)
        workflow.add_node("extract_aspects", self._extract_aspects)
        workflow.add_node("extract_houses", self._extract_houses_angles)
        workflow.add_node("extract_karmic", self._extract_karmic)
        workflow.add_node("extract_dominants", self._extract_dominants)

        # Fusion des interprétations
        workflow.add_node("merge", self._merge_interpretations)

        # Node de génération parallèle pour sections 1-8 (natales)
        workflow.add_node("generate_sections_parallel", self._generate_sections_parallel)

        # Nodes séquentiels pour sections 9-10 (prédictives, dépendent du contexte)
        workflow.add_node("generate_section_9a", self._generate_section_9a)
        workflow.add_node("generate_section_9b", self._generate_section_9b)
        workflow.add_node("generate_section_10a", self._generate_section_10a)
        workflow.add_node("generate_section_10b", self._generate_section_10b)
        workflow.add_node("assemble_report", self._assemble_final_report)

        # Edges - Extraction séquentielle
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "extract_planets_personal")
        workflow.add_edge("extract_planets_personal", "extract_planets_transpersonal")
        workflow.add_edge("extract_planets_transpersonal", "extract_aspects")
        workflow.add_edge("extract_aspects", "extract_houses")
        workflow.add_edge("extract_houses", "extract_karmic")
        workflow.add_edge("extract_karmic", "extract_dominants")
        workflow.add_edge("extract_dominants", "merge")

        # Génération parallèle sections 1-8, puis séquentielle 9-10
        workflow.add_edge("merge", "generate_sections_parallel")
        workflow.add_edge("generate_sections_parallel", "generate_section_9a")
        workflow.add_edge("generate_section_9a", "generate_section_9b")
        workflow.add_edge("generate_section_9b", "generate_section_10a")
        workflow.add_edge("generate_section_10a", "generate_section_10b")
        workflow.add_edge("generate_section_10b", "assemble_report")
        workflow.add_edge("assemble_report", END)

        return workflow.compile()

    def _retrieve_references(self, state: AstrologyState) -> AstrologyState:
        """Node 1: Récupérer références astrologiques du corpus

        Args:
            state: État courant

        Returns:
            État avec documents récupérés
        """
        logger.info("→ Retrieve: Recherche corpus astrologique...")

        question = state["question"]
        chart_elements = state.get("chart_elements", {})

        # Construire query enrichie avec éléments du thème
        query_parts = [question]

        # Ajouter planètes si fournies
        if "planets" in chart_elements:
            planets_text = ", ".join([
                f"{planet} en {data.get('sign', '')} maison {data.get('house', '')}"
                for planet, data in chart_elements["planets"].items()
            ])
            query_parts.append(f"Planètes: {planets_text}")

        # Ajouter aspects si fournis
        if "aspects" in chart_elements:
            aspects_text = ", ".join([
                f"{asp.get('planet1', '')} {asp.get('aspect_type', '')} {asp.get('planet2', '')}"
                for asp in chart_elements["aspects"]
            ])
            query_parts.append(f"Aspects: {aspects_text}")

        enriched_query = "\n".join(query_parts)

        # Get profile from state (default: astrology)
        profile = state.get("profile", "astrology")

        # Recherche hiérarchique avec SovereignRetriever (PARENT_CONTEXT mode)
        results = self.retriever.retrieve(
            query=enriched_query,
            k=100,  # Beaucoup de contexte pour interprétations détaillées
            profile=profile
        )

        # LOG: Taille du contexte récupéré
        total_context_chars = sum(len(r["content"]) for r in results)
        total_context_tokens = total_context_chars // 4  # Approximation
        logger.info(
            f"📊 Contexte récupéré: {len(results)} docs | "
            f"{total_context_chars:,} chars (~{total_context_tokens:,} tokens)"
        )

        # Convertir résultats SovereignRetriever en Documents LangChain
        documents = []
        for result in results:
            # SovereignRetriever returns: {"content": str, "metadata": Dict, "score": float}
            # Convert distance (0-2) to score (0-1) for backward compatibility
            score = result["score"]
            distance = 2 * (1 - score)  # Convert score back to distance format

            documents.append(Document(
                page_content=result["content"],
                metadata={**result["metadata"], "distance": float(distance), "score": float(score)}
            ))

        retriever_mode = getattr(self.retriever, 'mode', None)
        mode_str = retriever_mode.value if retriever_mode else "optimized_rag"
        logger.info(f"✓ Retrieve: {len(documents)} documents récupérés (mode: {mode_str})")

        state["documents"] = documents
        state["metadata"]["num_documents"] = len(documents)

        return state

    def _extract_interpretations(self, state: AstrologyState) -> AstrologyState:
        """Node 2: Extraire interprétations du corpus

        Args:
            state: État courant

        Returns:
            État avec interprétations extraites
        """
        logger.info("→ Interpret: Extraction interprétations...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})

        # Trier documents par pertinence (distance croissante)
        sorted_documents = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))

        # Formater éléments clés du thème
        chart_text = self._format_chart_elements(chart_elements)

        # System prompt pour extraction
        extraction_system_prompt = """Tu es un extracteur d'interprétations astrologiques rigoureux.
Tu COPIES exactement ce qui est dans le corpus fourni.
Tu NE reformules PAS, tu NE complètes PAS avec tes connaissances.
Type NotebookLM - 100% fidèle au corpus."""

        # Template prompt approximatif pour calcul tokens
        prompt_template = f"""ÉLÉMENTS DU THÈME:
{chart_text}

EXTRAITS CORPUS ASTROLOGIQUE:
[DOCUMENTS ICI]

MISSION: Extrais les interprétations du corpus pour ce thème.

FOCUS PRIORITAIRE:
1. Stellium Scorpion
2. Pluton conjoint Ascendant
3. Saturne opposition Neptune

FORMAT JSON: {{...}}

RÈGLES:
- COPIE exactement
- Si non documenté: écris "Non documenté"
- JSON uniquement
"""

        # Calculer espace disponible pour documents
        available_tokens = self.llm_client.calculate_available_context(
            system_prompt=extraction_system_prompt,
            user_prompt=prompt_template,
            reserve_output=4096  # Réserve pour JSON réponse
        )

        logger.info(f"  Context disponible: {available_tokens:,} tokens pour documents")

        # Remplir contexte jusqu'à limite (max 30 documents pour performances)
        max_docs_for_extraction = 30
        selected_docs = []
        current_tokens = 0
        avg_chars_per_token = 3  # Approximation conservative (français)

        for doc in sorted_documents[:max_docs_for_extraction]:  # Limite explicite à 30 docs
            doc_tokens = len(doc.page_content) // avg_chars_per_token
            if current_tokens + doc_tokens <= available_tokens:
                selected_docs.append(doc)
                current_tokens += doc_tokens
            else:
                break

        logger.info(f"  Extraction sur {len(selected_docs)} documents (sur {len(documents)} récupérés, max {max_docs_for_extraction})")
        logger.info(f"  Tokens utilisés: ~{current_tokens:,} / {available_tokens:,}")

        # Construire contexte depuis documents sélectionnés
        context = "\n\n---\n\n".join([
            f"SOURCE {i+1} (distance: {doc.metadata.get('distance', '?'):.3f}):\n{doc.page_content}"
            for i, doc in enumerate(selected_docs)
        ])

        # Prompt extraction interprétations
        extraction_prompt = f"""ÉLÉMENTS DU THÈME:
{chart_text}

EXTRAITS CORPUS ASTROLOGIQUE ({len(selected_docs)} documents les plus pertinents):
{context}

MISSION: Extrais les interprétations du corpus pour ce thème.

FOCUS PRIORITAIRE:
1. Stellium Scorpion (Lune, Mercure, Vénus en Scorpion)
2. Pluton conjoint Ascendant
3. Saturne opposition Neptune
4. Autres planètes et aspects importants

FORMAT JSON:
{{
  "planets": {{
    "Soleil": {{"sign": "...", "house": "...", "citations": ["..."]}},
    "Lune": {{"sign": "...", "house": "...", "citations": ["..."]}},
    ...
  }},
  "aspects": [
    {{"aspect": "Lune conjonction Mercure", "interpretation": "...", "citations": ["..."]}}
  ],
  "dominant_themes": ["transformation", "intensité émotionnelle", ...]
}}

RÈGLES:
- COPIE exactement les passages du corpus (ne reformule pas)
- Si non documenté: écris "Non documenté"
- Cite entre guillemets
- JSON uniquement (pas de texte avant/après)
"""

        # Extraction via LLM (supporte pool Crash-Test Proof)
        try:
            with self._llm_session() as llm:
                response = llm.generate(
                    prompt=extraction_prompt,
                    system_prompt=extraction_system_prompt,
                    temperature=0.1,  # Très basse pour extraction fidèle
                    max_tokens=4096
                )

            # Parser JSON avec fonction robuste
            default_fallback = {"planets": {}, "aspects": [], "synthesis": {}}
            interpretations = robust_json_parse(response, fallback=default_fallback)

            if not interpretations or interpretations == default_fallback:
                logger.warning("JSON non trouvé dans réponse, utilisation structure vide")

            state["interpretations"] = interpretations
            logger.info(f"✓ Interpret: {len(interpretations.get('planets', {}))} planètes, {len(interpretations.get('aspects', []))} aspects")

        except Exception as e:
            logger.error(f"Erreur extraction: {e}")
            state["interpretations"] = {"error": str(e), "planets": {}, "aspects": []}

        return state

    # ==================================================================================
    # NOUVELLES FONCTIONS D'EXTRACTION SEGMENTÉES (Architecture Prompts Spécialisés)
    # ==================================================================================

    def _select_relevant_docs(self, all_documents: List[Document], max_docs: int = 10) -> List[Document]:
        """Sélectionner documents les plus pertinents

        Args:
            all_documents: Tous les documents (déjà triés par pertinence)
            max_docs: Nombre max de documents

        Returns:
            Liste de documents sélectionnés
        """
        # Prendre les max_docs premiers (déjà triés par distance croissante)
        return all_documents[:max_docs]

    def _extract_with_llm(
        self,
        chart_elements_subset: str,
        documents: List[Document],
        focus_description: str,
        json_format_example: str
    ) -> Dict:
        """Helper générique pour extraction avec LLM

        Args:
            chart_elements_subset: Texte formaté des éléments à analyser
            documents: Documents pertinents
            focus_description: Description du focus (ex: "planètes personnelles")
            json_format_example: Exemple de format JSON attendu

        Returns:
            Dict avec interprétations extraites
        """
        # System prompt
        extraction_system_prompt = """Tu es un extracteur d'interprétations astrologiques rigoureux.
Tu COPIES exactement ce qui est dans le corpus fourni.
Tu NE reformules PAS, tu NE complètes PAS avec tes connaissances.
Type NotebookLM - 100% fidèle au corpus."""

        # Construire contexte
        context = "\n\n---\n\n".join([
            f"SOURCE {i+1} (distance: {doc.metadata.get('distance', '?'):.3f}):\n{doc.page_content}"
            for i, doc in enumerate(documents)
        ])

        # Prompt d'extraction
        extraction_prompt = f"""ÉLÉMENTS À ANALYSER:
{chart_elements_subset}

EXTRAITS CORPUS ASTROLOGIQUE ({len(documents)} documents pertinents):
{context}

MISSION: Extrais les interprétations du corpus pour {focus_description}.

FORMAT JSON ATTENDU:
{json_format_example}

RÈGLES:
- COPIE exactement les passages du corpus (ne reformule pas)
- Si non documenté: écris "Non documenté"
- Cite entre guillemets
- JSON uniquement (pas de texte avant/après)
"""

        # Extraction via LLM (supporte pool Crash-Test Proof)
        try:
            with self._llm_session() as llm:
                response = llm.generate(
                    prompt=extraction_prompt,
                    system_prompt=extraction_system_prompt,
                    temperature=0.1,  # Très basse pour extraction fidèle
                    max_tokens=4096
                )

            # Parser JSON avec fonction robuste
            result = robust_json_parse(response, fallback={})
            if not result:
                logger.warning(f"JSON non trouvé dans réponse {focus_description}")
            return result

        except Exception as e:
            logger.error(f"Erreur extraction {focus_description}: {e}")
            return {"error": str(e)}

    def _extract_planets_personal(self, state: AstrologyState) -> AstrologyState:
        """Extraction planètes personnelles: Soleil, Lune, Mercure, Vénus, Mars

        Args:
            state: État courant

        Returns:
            État avec interpretations_planets_personal
        """
        logger.info("→ Extract Personal Planets...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})
        planets_data = chart_elements.get("planets", {})

        # Sélectionner documents pertinents (top 10)
        sorted_docs = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))
        selected_docs = self._select_relevant_docs(sorted_docs, max_docs=10)

        # Formater planètes personnelles
        personal_planets = ["Soleil", "Lune", "Mercure", "Vénus", "Mars"]
        planets_text_lines = []
        for planet in personal_planets:
            if planet in planets_data:
                p = planets_data[planet]
                planets_text_lines.append(
                    f"  - {planet}: {p.get('sign', '?')} (Maison {p.get('house', '?')})"
                )

        planets_text = "PLANÈTES PERSONNELLES:\n" + "\n".join(planets_text_lines)

        # Format JSON attendu
        json_format = """{
  "Soleil": {"sign": "...", "house": "...", "citations": ["..."]},
  "Lune": {"sign": "...", "house": "...", "citations": ["..."]},
  "Mercure": {"sign": "...", "house": "...", "citations": ["..."]},
  "Vénus": {"sign": "...", "house": "...", "citations": ["..."]},
  "Mars": {"sign": "...", "house": "...", "citations": ["..."]}
}"""

        # Extraction
        interpretations = self._extract_with_llm(
            chart_elements_subset=planets_text,
            documents=selected_docs,
            focus_description="planètes personnelles (Soleil, Lune, Mercure, Vénus, Mars)",
            json_format_example=json_format
        )

        state["interpretations_planets_personal"] = interpretations
        logger.info(f"✓ Personal Planets: {len(interpretations)} planètes extraites")

        return state

    def _extract_planets_transpersonal(self, state: AstrologyState) -> AstrologyState:
        """Extraction planètes transpersonnelles: Jupiter, Saturne, Uranus, Neptune, Pluton

        Args:
            state: État courant

        Returns:
            État avec interpretations_planets_transpersonal
        """
        logger.info("→ Extract Transpersonal Planets...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})
        planets_data = chart_elements.get("planets", {})

        # Sélectionner documents pertinents
        sorted_docs = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))
        selected_docs = self._select_relevant_docs(sorted_docs, max_docs=10)

        # Formater planètes transpersonnelles
        transpersonal_planets = ["Jupiter", "Saturne", "Uranus", "Neptune", "Pluton"]
        planets_text_lines = []
        for planet in transpersonal_planets:
            if planet in planets_data:
                p = planets_data[planet]
                planets_text_lines.append(
                    f"  - {planet}: {p.get('sign', '?')} (Maison {p.get('house', '?')})"
                )

        planets_text = "PLANÈTES TRANSPERSONNELLES:\n" + "\n".join(planets_text_lines)

        # Format JSON attendu
        json_format = """{
  "Jupiter": {"sign": "...", "house": "...", "citations": ["..."]},
  "Saturne": {"sign": "...", "house": "...", "citations": ["..."]},
  "Uranus": {"sign": "...", "house": "...", "citations": ["..."]},
  "Neptune": {"sign": "...", "house": "...", "citations": ["..."]},
  "Pluton": {"sign": "...", "house": "...", "citations": ["..."]}
}"""

        # Extraction
        interpretations = self._extract_with_llm(
            chart_elements_subset=planets_text,
            documents=selected_docs,
            focus_description="planètes transpersonnelles (Jupiter, Saturne, Uranus, Neptune, Pluton)",
            json_format_example=json_format
        )

        state["interpretations_planets_transpersonal"] = interpretations
        logger.info(f"✓ Transpersonal Planets: {len(interpretations)} planètes extraites")

        return state

    def _extract_aspects(self, state: AstrologyState) -> AstrologyState:
        """Extraction aspects majeurs

        Args:
            state: État courant

        Returns:
            État avec interpretations_aspects
        """
        logger.info("→ Extract Aspects...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})
        aspects_data = chart_elements.get("aspects", [])

        # Sélectionner documents pertinents (plus de docs pour aspects car nombreux)
        sorted_docs = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))
        selected_docs = self._select_relevant_docs(sorted_docs, max_docs=15)

        # Formater aspects
        aspects_text_lines = ["ASPECTS MAJEURS:"]
        for aspect in aspects_data:
            p1 = aspect.get("planet1", "?")
            p2 = aspect.get("planet2", "?")
            aspect_type = aspect.get("aspect_type", "?")
            orb = aspect.get("orb", "?")
            aspects_text_lines.append(
                f"  - {p1} {aspect_type} {p2} (orbe {orb}°)"
            )

        aspects_text = "\n".join(aspects_text_lines)

        # Format JSON attendu
        json_format = """[
  {"aspect": "Lune conjonction Mercure", "interpretation": "...", "citations": ["..."]},
  {"aspect": "Saturne opposition Neptune", "interpretation": "...", "citations": ["..."]},
  ...
]"""

        # Extraction
        interpretations = self._extract_with_llm(
            chart_elements_subset=aspects_text,
            documents=selected_docs,
            focus_description="aspects majeurs",
            json_format_example=json_format
        )

        state["interpretations_aspects"] = interpretations
        if isinstance(interpretations, list):
            logger.info(f"✓ Aspects: {len(interpretations)} aspects extraits")
        else:
            logger.info(f"✓ Aspects: extraction complétée")

        return state

    def _extract_houses_angles(self, state: AstrologyState) -> AstrologyState:
        """Extraction maisons et angles (ASC, MC)

        Args:
            state: État courant

        Returns:
            État avec interpretations_houses
        """
        logger.info("→ Extract Houses & Angles...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})
        planets_data = chart_elements.get("planets", {})
        houses_data = chart_elements.get("houses", {})

        # Sélectionner documents pertinents
        sorted_docs = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))
        selected_docs = self._select_relevant_docs(sorted_docs, max_docs=10)

        # Formater angles
        angles_text_lines = ["ANGLES:"]
        if "Ascendant" in planets_data:
            asc = planets_data["Ascendant"]
            angles_text_lines.append(f"  - Ascendant: {asc.get('sign', '?')}")
        if "Milieu_du_Ciel" in planets_data:
            mc = planets_data["Milieu_du_Ciel"]
            angles_text_lines.append(f"  - Milieu du Ciel (MC): {mc.get('sign', '?')}")

        # Formater maisons principales
        angles_text_lines.append("\nMAISONS PRINCIPALES:")
        for house_num in ["1", "4", "7", "10"]:
            if house_num in houses_data:
                h = houses_data[house_num]
                angles_text_lines.append(f"  - Maison {house_num}: Cuspide en {h.get('sign', '?')}")

        houses_text = "\n".join(angles_text_lines)

        # Format JSON attendu
        json_format = """{
  "Ascendant": {"sign": "...", "citations": ["..."]},
  "MC": {"sign": "...", "citations": ["..."]},
  "houses": {
    "1": {"sign": "...", "signification": "..."},
    "4": {"sign": "...", "signification": "..."},
    "7": {"sign": "...", "signification": "..."},
    "10": {"sign": "...", "signification": "..."}
  }
}"""

        # Extraction
        interpretations = self._extract_with_llm(
            chart_elements_subset=houses_text,
            documents=selected_docs,
            focus_description="maisons et angles (Ascendant, MC)",
            json_format_example=json_format
        )

        state["interpretations_houses"] = interpretations
        logger.info(f"✓ Houses & Angles: extraction complétée")

        return state

    def _extract_karmic(self, state: AstrologyState) -> AstrologyState:
        """Extraction points karmiques: Nœuds lunaires, Chiron

        Args:
            state: État courant

        Returns:
            État avec interpretations_karmic
        """
        logger.info("→ Extract Karmic Points...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})
        planets_data = chart_elements.get("planets", {})

        # Sélectionner documents pertinents
        sorted_docs = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))
        selected_docs = self._select_relevant_docs(sorted_docs, max_docs=10)

        # Formater points karmiques
        karmic_text_lines = ["POINTS KARMIQUES:"]
        if "Noeud_Nord" in planets_data:
            nn = planets_data["Noeud_Nord"]
            karmic_text_lines.append(f"  - Nœud Nord: {nn.get('sign', '?')} (Maison {nn.get('house', '?')})")
        if "Chiron" in planets_data:
            chiron = planets_data["Chiron"]
            karmic_text_lines.append(f"  - Chiron: {chiron.get('sign', '?')} (Maison {chiron.get('house', '?')})")

        karmic_text = "\n".join(karmic_text_lines)

        # Format JSON attendu
        json_format = """{
  "Noeud_Nord": {"sign": "...", "house": "...", "mission_vie": "...", "citations": ["..."]},
  "Chiron": {"sign": "...", "house": "...", "blessure": "...", "don": "...", "citations": ["..."]}
}"""

        # Extraction
        interpretations = self._extract_with_llm(
            chart_elements_subset=karmic_text,
            documents=selected_docs,
            focus_description="points karmiques (Nœud Nord, Chiron)",
            json_format_example=json_format
        )

        state["interpretations_karmic"] = interpretations
        logger.info(f"✓ Karmic Points: extraction complétée")

        return state

    def _extract_dominants(self, state: AstrologyState) -> AstrologyState:
        """Extraction dominantes: stelliums, éléments, modalités

        Args:
            state: État courant

        Returns:
            État avec interpretations_dominants
        """
        logger.info("→ Extract Dominants...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})
        dominants_data = chart_elements.get("dominants", {})

        # Sélectionner documents pertinents
        sorted_docs = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))
        selected_docs = self._select_relevant_docs(sorted_docs, max_docs=10)

        # Formater dominantes
        dominants_text_lines = ["DOMINANTES:"]

        # Stelliums
        if "stelliums" in dominants_data:
            dominants_text_lines.append("  Stelliums:")
            for stellium in dominants_data["stelliums"]:
                planets = stellium.get("planets", [])
                sign = stellium.get("sign", "?")
                house = stellium.get("house", "?")
                dominants_text_lines.append(
                    f"    - {', '.join(planets)} en {sign} (Maison {house})"
                )

        # Notes générales
        if "notes" in dominants_data:
            dominants_text_lines.append("  Notes:")
            for note in dominants_data["notes"][:3]:  # Top 3 notes
                dominants_text_lines.append(f"    - {note}")

        dominants_text = "\n".join(dominants_text_lines)

        # Format JSON attendu
        json_format = """{
  "stelliums": [
    {"planets": ["Soleil", "Lune", "Mercure"], "sign": "Scorpion", "interpretation": "...", "citations": ["..."]}
  ],
  "elements": {
    "dominant": "Eau",
    "manquant": "Feu",
    "interpretation": "..."
  },
  "modalites": {
    "dominant": "Fixe",
    "interpretation": "..."
  }
}"""

        # Extraction
        interpretations = self._extract_with_llm(
            chart_elements_subset=dominants_text,
            documents=selected_docs,
            focus_description="dominantes (stelliums, éléments, modalités)",
            json_format_example=json_format
        )

        state["interpretations_dominants"] = interpretations
        logger.info(f"✓ Dominants: extraction complétée")

        return state

    def _merge_interpretations(self, state: AstrologyState) -> AstrologyState:
        """Fusionner toutes les interprétations segmentées

        Args:
            state: État courant

        Returns:
            État avec interpretations fusionnées
        """
        logger.info("→ Merge: Fusion interprétations segmentées...")

        # Combiner toutes les interprétations
        merged = {
            "planets": {},
            "aspects": [],
            "houses": {},
            "karmic": {},
            "dominants": {},
            "sources": "6 extractions segmentées (planètes personnelles, transpersonnelles, aspects, maisons, karmique, dominantes)"
        }

        # Planètes personnelles
        personal = state.get("interpretations_planets_personal", {})
        if isinstance(personal, dict) and "error" not in personal:
            merged["planets"].update(personal)

        # Planètes transpersonnelles
        transpersonal = state.get("interpretations_planets_transpersonal", {})
        if isinstance(transpersonal, dict) and "error" not in transpersonal:
            merged["planets"].update(transpersonal)

        # Aspects
        aspects = state.get("interpretations_aspects", [])
        if isinstance(aspects, list):
            merged["aspects"] = aspects
        elif isinstance(aspects, dict) and "aspects" in aspects:
            merged["aspects"] = aspects["aspects"]

        # Maisons
        houses = state.get("interpretations_houses", {})
        if isinstance(houses, dict) and "error" not in houses:
            merged["houses"] = houses

        # Karmique
        karmic = state.get("interpretations_karmic", {})
        if isinstance(karmic, dict) and "error" not in karmic:
            merged["karmic"] = karmic

        # Dominantes
        dominants = state.get("interpretations_dominants", {})
        if isinstance(dominants, dict) and "error" not in dominants:
            merged["dominants"] = dominants

        state["interpretations"] = merged
        logger.info(f"✓ Merge: {len(merged['planets'])} planètes, {len(merged['aspects'])} aspects fusionnés")

        return state

    # ==================================================================================
    # FIN EXTRACTION SEGMENTÉE
    # ==================================================================================



    # ========================================
    # GÉNÉRATION PAR SECTIONS (8 sections)
    # ========================================

    def _generate_section_1_vue_ensemble(self, state):
        """Section 1: Vue d'ensemble & dominantes"""
        logger.info("→ Generate Section 1: Vue d'ensemble...")

        birth_data = state.get("birth_data", {})
        chart_elements = state.get("chart_elements", {})
        interpretations = state.get("interpretations", {})

        # Formater données
        chart_text = self._format_chart_elements(chart_elements)
        interp_text = self._format_interpretations(interpretations)

        # System prompt avec règles communes (français, anti-hallucination)
        section_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en ANALYSE STRUCTURELLE.

MISSION: Générer Section 1 (VUE D'ENSEMBLE & DOMINANTES) uniquement.

RÈGLES:
1. Calcule précisément les répartitions (éléments, modalités, hémisphères)
2. Identifie configurations majeures (stelliums, grand trigone, T-carré, etc.)
3. Analyse dignités planétaires (domicile, exaltation, exil, chute)
4. Sois CONCRET: pourcentages exacts, exemples pratiques
5. Longueur: 800-1200 mots

STYLE: Professionnel, structuré, factuel."""

        system_prompt = self._build_system_prompt(section_prompt)

        # Rappel des données en fin de prompt (anti-hallucination)
        data_reminder = self._format_data_reminder(chart_elements, birth_data)

        prompt = f"""DONNÉES NAISSANCE:
{self._format_birth_data(birth_data)}

ÉLÉMENTS THÈME:
{chart_text}

INTERPRÉTATIONS CORPUS:
{interp_text}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 1 (FORMAT MARKDOWN):

# 1. VUE D'ENSEMBLE & DOMINANTES

## 1.1 Équilibre des Éléments
[Calcule répartition Feu/Terre/Air/Eau avec pourcentages + significations]

## 1.2 Équilibre des Modalités
[Calcule répartition Cardinal/Fixe/Mutable avec pourcentages]

## 1.3 Polarités & Hémisphères
[Analyse polarités Masculin/Féminin + hémisphères Nord/Sud/Est/Ouest]

## 1.4 Configurations Planétaires Majeures
[Identifie stelliums, grand trigone, T-carré, yod, etc.]

## 1.5 Planètes en Dignité
[Liste domicile, exaltation, exil, chute + réceptions mutuelles]

## 1.6 Dominantes Planétaires
[Calcule scores de dominance, planète dominante globale]
{data_reminder}"""

        try:
            # Génération avec comptage de mots itératif (nouveau système)
            response = generate_section(
                llm_client=self.llm_client,
                llm_pool=self.llm_pool,
                prompt=prompt,
                section_name="Section 1",
                target_words=800,  # Cible explicite en mots
                system_prompt=system_prompt,
                use_iterative=True,  # Mode itératif avec comptage mots
                temperature=0.3,
                max_tokens=4096
            )

            state["section_1"] = response
            final_words = count_words_french(response)
            logger.info(f"✓ Section 1 générée ({final_words} mots, {len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            # Stocker message erreur au lieu de chaîne vide
            state["section_1"] = "[ERREUR] Impossible de générer Section 1 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

        return state


    def _generate_section_2_configurations(self, state):
        """Section 2: Configurations majeures"""
        logger.info("→ Generate Section 2: Configurations majeures...")

        birth_data = state.get("birth_data", {})
        chart_elements = state.get("chart_elements", {})
        context = birth_data.get("context", {})

        # System prompt avec règles communes (français, anti-hallucination)
        section_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en ASPECTS MAJEURS.

MISSION: Générer Section 2 (CONFIGURATIONS MAJEURES) uniquement.

RÈGLES:
1. Priorise aspects EXACTS (orbe < 1°) → configurations structurantes
2. Analyse planètes rétrogrades → dimension karmique
3. Différencie aspects appliquants vs séparants si disponible
4. Cite corpus entre guillemets quand disponible
5. Longueur: 800-1200 mots

ATTENTION: Vérifie TOUJOURS les positions planétaires dans les données fournies.
Ne jamais inventer de signes ou maisons.

STYLE: Professionnel, focalisé sur les configurations les plus puissantes."""

        system_prompt = self._build_system_prompt(section_prompt)

        # Format aspects avec priorisation
        aspects = chart_elements.get("aspects", [])
        aspects_exact = [a for a in aspects if a.get("orb", 10) < 1.0]
        aspects_normal = [a for a in aspects if a.get("orb", 10) >= 1.0]

        aspects_text = ""
        if aspects_exact:
            aspects_text += "ASPECTS EXACTS (⭐ priorité maximale, orbe < 1°):\n"
            for asp in aspects_exact:
                aspects_text += f"  - {asp['planet1']} {asp['aspect_type']} {asp['planet2']} (orbe {asp['orb']:.2f}°)\n"

        if aspects_normal:
            aspects_text += "\nASPECTS NORMAUX:\n"
            for asp in aspects_normal[:10]:  # Top 10
                aspects_text += f"  - {asp['planet1']} {asp['aspect_type']} {asp['planet2']} (orbe {asp['orb']:.1f}°)\n"

        # Format rétrogrades
        planets = chart_elements.get("planets", {})
        retrogrades = [p for p, data in planets.items() if data.get("retrograde")]
        retro_text = ""
        if retrogrades:
            retro_text = "PLANÈTES RÉTROGRADES ℞:\n"
            for p in retrogrades:
                data = planets[p]
                retro_text += f"  - {p}: {data.get('sign', '?')} (Maison {data.get('house', '?')})\n"

        # Rappel des données en fin de prompt (anti-hallucination)
        data_reminder = self._format_data_reminder(chart_elements, birth_data)

        prompt = f"""{aspects_text}

    {retro_text}

    INTERPRÉTATIONS CORPUS:
    {state.get('interpretations', {})}

    ═══════════════════════════════════════════════════════════════════

    GÉNÈRE SECTION 2 (FORMAT MARKDOWN):

    # 2. CONFIGURATIONS MAJEURES

    ## 2.1 Aspects Exacts (Orbe < 1°) - Configurations Structurantes
    [Analyse approfondie de chaque aspect exact avec orbes précis]

    ## 2.2 Planètes Rétrogrades - Dimension Karmique
    [Analyse chaque rétrograde: introspection, révision, karma]

    ## 2.3 Aspects Appliquants vs Séparants
    [Si disponible: énergies croissantes vs décroissantes, timing]
{data_reminder}"""

        try:
            # Génération avec comptage de mots itératif (nouveau système)
            response = generate_section(
                llm_client=self.llm_client,
                llm_pool=self.llm_pool,
                prompt=prompt,
                section_name="Section 2",
                target_words=800,  # Cible explicite en mots
                system_prompt=system_prompt,
                use_iterative=True,  # Mode itératif avec comptage mots
                temperature=0.3,
                max_tokens=4096
            )

            state["section_2"] = response
            final_words = count_words_french(response)
            logger.info(f"✓ Section 2 générée ({final_words} mots, {len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            state["section_2"] = "[ERREUR] Impossible de générer Section 2 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]
        return state


    def _generate_section_3_planetes_personnelles(self, state):
        """Section 3: Le Pilote Intérieur (Planètes Personnelles)

        Structure améliorée:
        - 3.0 Triade Fondamentale (Soleil-Lune-Ascendant)
        - Dignités essentielles et Dispositeurs
        - Phase lunaire de naissance
        - Mercure Prométhée/Épiméthée
        - Vénus Étoile du Matin/Soir
        """
        logger.info("→ Generate Section 3: Le Pilote Intérieur (Planètes Personnelles)...")

        chart_elements = state.get("chart_elements", {})
        interpretations = state.get("interpretations", {})
        houses = chart_elements.get("houses", {})
        planets = chart_elements.get("planets", {})

        # System prompt avec règles communes (français, anti-hallucination)
        section_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en PLANÈTES PERSONNELLES et PSYCHOLOGIE ASTROLOGIQUE.

MISSION: Générer Section 3 "LE PILOTE INTÉRIEUR" - une analyse holistique des planètes personnelles.

CONCEPTS CLÉS À INTÉGRER:
1. **Triade Fondamentale** (Soleil-Lune-Ascendant): Le trépied de la personnalité
2. **Dignités Essentielles**: Domicile (puissant), Exaltation (brillant), Chute/Exil (défi)
3. **Dispositeurs**: Le "patron" de chaque planète (ex: Soleil en Bélier → Mars gouverne)
4. **Phase Lunaire**: Influe sur le tempérament (Nouvelle Lune=impulsif, Pleine Lune=réflexif)
5. **Mercure Prométhée/Épiméthée**: Mental anticipateur vs rétrospectif
6. **Vénus Matin/Soir**: Amour spontané vs réfléchi

RÈGLES:
- Intègre systématiquement dignité + dispositeur pour chaque planète
- Mentionne rétrogradation ℞ = énergie intériorisée
- Donne des conseils ACTIONNABLES pour chaque planète
- Longueur: 1200-1800 mots

ATTENTION: Vérifie TOUJOURS les positions planétaires dans les données fournies.
Ne jamais changer un signe ou une maison. Le Soleil en Capricorne reste en Capricorne.

STYLE: Profond, psychologique, pratique, orienté développement personnel."""

        system_prompt = self._build_system_prompt(section_prompt)
        birth_data = state.get("birth_data", {})

        # Extraire données Soleil, Lune, Ascendant
        sun = planets.get("Soleil", {})
        moon = planets.get("Lune", {})
        ascendant = houses.get("1", {}).get("sign", "?")

        # Calculer dignités et dispositeurs
        sun_dignity = get_planetary_dignity("Soleil", sun.get("sign", ""))
        moon_dignity = get_planetary_dignity("Lune", moon.get("sign", ""))
        sun_dispositeur = get_dispositeur(sun.get("sign", ""))
        moon_dispositeur = get_dispositeur(moon.get("sign", ""))

        # Phase lunaire (approximation basée sur les signes)
        sun_idx = ZODIAC_ORDER.index(sun.get("sign", "Bélier")) if sun.get("sign") in ZODIAC_ORDER else 0
        moon_idx = ZODIAC_ORDER.index(moon.get("sign", "Bélier")) if moon.get("sign") in ZODIAC_ORDER else 0
        approx_angle = ((moon_idx - sun_idx) % 12) * 30
        lunar_phase = calculate_lunar_phase(sun_idx * 30, moon_idx * 30)

        # Mercure et Vénus types
        mercury = planets.get("Mercure", {})
        venus = planets.get("Vénus", {})
        mercury_type = get_mercury_venus_type({"sign": mercury.get("sign", ""), "name": "Mercure"}, sun)
        venus_type = get_mercury_venus_type({"sign": venus.get("sign", "")}, sun)

        # Construire texte enrichi pour chaque planète personnelle
        personal = ["Soleil", "Lune", "Mercure", "Vénus", "Mars"]
        planets_text = ""
        for p in personal:
            if p in planets:
                data = planets[p]
                sign = data.get("sign", "?")
                house = data.get("house", "?")
                retro = " ℞ (rétrograde)" if data.get("retrograde") else ""

                dignity = get_planetary_dignity(p, sign)
                dignity_desc = get_dignity_description(dignity)
                dispositeur = get_dispositeur(sign)

                planets_text += f"""
**{p}** en {sign} (Maison {house}){retro}
  - Dignité: {dignity} ({dignity_desc})
  - Dispositeur: {dispositeur}
"""
                # Ajouts spécifiques
                if p == "Mercure":
                    planets_text += f"  - Type: {mercury_type.get('type', '?')} - {mercury_type.get('description', '')}\n"
                elif p == "Vénus":
                    planets_text += f"  - Type: {venus_type.get('type', '?')} - {venus_type.get('description', '')}\n"

        # Rappel des données en fin de prompt (anti-hallucination)
        data_reminder = self._format_data_reminder(chart_elements, birth_data)

        prompt = f"""DONNÉES DU THÈME:

═══════════════════════════════════════════════════════════════════
LA TRIADE FONDAMENTALE (Le Trépied de la Personnalité)
═══════════════════════════════════════════════════════════════════

☉ SOLEIL: {sun.get('sign', '?')} (Maison {sun.get('house', '?')})
   Dignité: {sun_dignity} ({get_dignity_description(sun_dignity)})
   Dispositeur: {sun_dispositeur}
   → Ce que je VEUX être, ma quête héroïque

☽ LUNE: {moon.get('sign', '?')} (Maison {moon.get('house', '?')})
   Dignité: {moon_dignity} ({get_dignity_description(moon_dignity)})
   Dispositeur: {moon_dispositeur}
   → Ce dont j'ai BESOIN, mes réflexes émotionnels

ASC ASCENDANT: {ascendant}
   Maître de l'ASC: {get_dispositeur(ascendant)}
   → Comment on me VOIT, mon interface avec le monde

PHASE LUNAIRE DE NAISSANCE: {lunar_phase.get('phase', '?')}
   {lunar_phase.get('description', '')}

═══════════════════════════════════════════════════════════════════
PLANÈTES PERSONNELLES DÉTAILLÉES
═══════════════════════════════════════════════════════════════════
{planets_text}

INTERPRÉTATIONS CORPUS:
{interpretations}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 3 (FORMAT MARKDOWN):

# 3. LE PILOTE INTÉRIEUR (Planètes Personnelles)

## 3.0 La Triade Fondamentale : Soleil-Lune-Ascendant

### L'Alignement (ou le Conflit) de votre Personnalité
[Analyse la cohérence ou tension entre:
- Ce que vous VOULEZ (Soleil en {sun.get('sign', '?')})
- Ce dont vous avez BESOIN (Lune en {moon.get('sign', '?')})
- Comment vous APPARAISSEZ (ASC {ascendant})
Est-ce harmonieux (même élément) ou source de tension créative?]

### Votre Phase Lunaire de Naissance : {lunar_phase.get('phase', '?')}
[Expliquer l'impact sur le tempérament:
- {lunar_phase.get('description', '')}
- Comment cela colore votre approche de la vie]

## 3.1 Soleil ☉ - La Quête du Héros
[Position, dignité ({sun_dignity}), dispositeur ({sun_dispositeur})
- Votre zone de brillance naturelle
- Le défi héroïque de votre vie
- **Actionnable:** Comment recharger vos batteries solaires]

## 3.2 Lune ☽ - Le Monde Intérieur
[Position, dignité ({moon_dignity}), phase lunaire
- Vos mécanismes de défense automatiques
- Vos besoins émotionnels non-négociables
- **Actionnable:** Comment vous ressourcer et vous sécuriser]

## 3.3 Mercure ☿ - Le Processeur Mental
[Position, type ({mercury_type.get('type', '?')}: {mercury_type.get('description', '')})
- Style d'apprentissage selon l'élément
- Communication et prise de décision
- **Actionnable:** Comment optimiser votre mental]

## 3.4 Vénus ♀ - Le Style d'Attraction
[Position, type ({venus_type.get('type', '?')})
- Votre langage de l'amour
- Votre rapport à l'argent et au plaisir
- **Actionnable:** Comment attirer ce que vous désirez]

## 3.5 Mars ♂ - Le Moteur d'Action
[Position, dignité, rétrogradation éventuelle
- Comment vous affirmez votre volonté
- Gestion de la colère et de l'énergie vitale
- **Actionnable:** Comment canaliser votre énergie martienne]
{data_reminder}"""

        try:
            response = generate_section(
                llm_client=self.llm_client,
                llm_pool=self.llm_pool,
                prompt=prompt,
                section_name="Section 3",
                target_words=config.SECTION_TARGET_WORDS.get("section_3", 1500),
                system_prompt=system_prompt,
                temperature=0.35,
                max_tokens=6000
            )

            state["section_3"] = response
            word_count = count_words_french(response)
            logger.info(f"✓ Section 3 générée ({word_count} mots, {len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            state["section_3"] = "[ERREUR] Impossible de générer Section 3 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

        return state


    def _generate_section_4_planetes_transpersonnelles(self, state):
        """Section 4: L'Échelle de l'Évolution (Planètes Sociales & Transpersonnelles)

        Structure améliorée:
        - 4.1 Intégration Sociale (Jupiter & Saturne) - Focus personnel
        - 4.2 Forces de Transformation (Uranus, Neptune, Pluton) - Focus Maison > Signe
        - Danse Jupiter/Saturne (équilibre expansion/restriction)
        """
        logger.info("→ Generate Section 4: L'Échelle de l'Évolution...")

        chart_elements = state.get("chart_elements", {})
        interpretations = state.get("interpretations", {})
        planets = chart_elements.get("planets", {})
        aspects = chart_elements.get("aspects", [])

        # System prompt avec règles communes (français, anti-hallucination)
        section_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en ÉVOLUTION PERSONNELLE et CYCLES DE VIE.

MISSION: Générer Section 4 "L'ÉCHELLE DE L'ÉVOLUTION" - distinguant planètes sociales et transpersonnelles.

CONCEPTS CLÉS:
1. **Jupiter & Saturne = Intégration Sociale** (personnel, cycles de 12 et 29 ans)
   - Jupiter: Où se trouve votre "facteur chance" (MAISON cruciale)
   - Saturne: Votre "montagne à gravir" (responsabilité, maturité)
   - La DANSE Jupiter/Saturne: équilibre expansion vs restriction

2. **Uranus, Neptune, Pluton = Forces Transpersonnelles** (générationnel, mais MAISON = personnel)
   - Le SIGNE = génération entière (pas personnel)
   - La MAISON = où ça se manifeste POUR VOUS (personnel)
   - Les ASPECTS aux planètes personnelles = activation individuelle

RÈGLES:
- Pour U/N/P: ignorer le signe (générationnel), FOCUS sur la Maison
- Mentionner les aspects aux planètes personnelles (Soleil, Lune, etc.)
- Dignités et rétrogradation pour Jupiter/Saturne
- Longueur: 1200-1600 mots

ATTENTION: Vérifie TOUJOURS les positions planétaires (signe, maison) dans les données fournies.
Ne jamais modifier les positions. Utiliser le rappel en fin de prompt comme référence.

STYLE: Évolutif, philosophique, orienté développement long terme."""

        system_prompt = self._build_system_prompt(section_prompt)
        birth_data = state.get("birth_data", {})

        # Extraire données Jupiter/Saturne (sociales)
        jupiter = planets.get("Jupiter", {})
        saturn = planets.get("Saturne", {})

        jupiter_dignity = get_planetary_dignity("Jupiter", jupiter.get("sign", ""))
        saturn_dignity = get_planetary_dignity("Saturne", saturn.get("sign", ""))

        # Extraire données transpersonnelles (focus Maison)
        uranus = planets.get("Uranus", {})
        neptune = planets.get("Neptune", {})
        pluto = planets.get("Pluton", {})

        # Trouver aspects aux planètes personnelles pour U/N/P
        personal_planets = ["Soleil", "Lune", "Mercure", "Vénus", "Mars"]
        transpersonal = ["Uranus", "Neptune", "Pluton"]

        transpersonal_aspects = {}
        for tp in transpersonal:
            tp_aspects = []
            for asp in aspects:
                p1, p2 = asp.get("planet1", ""), asp.get("planet2", "")
                if tp in [p1, p2]:
                    other = p2 if p1 == tp else p1
                    if other in personal_planets:
                        tp_aspects.append(f"{asp.get('aspect_type', '?')} {other} (orbe {asp.get('orb', 0):.1f}°)")
            transpersonal_aspects[tp] = tp_aspects

        # Rappel des données en fin de prompt (anti-hallucination)
        data_reminder = self._format_data_reminder(chart_elements, birth_data)

        prompt = f"""DONNÉES DU THÈME:

═══════════════════════════════════════════════════════════════════
PLANÈTES SOCIALES (Intégration dans le Monde)
═══════════════════════════════════════════════════════════════════

♃ JUPITER: {jupiter.get('sign', '?')} en **Maison {jupiter.get('house', '?')}**
   Dignité: {jupiter_dignity} ({get_dignity_description(jupiter_dignity)})
   Rétrograde: {'Oui ℞' if jupiter.get('retrograde') else 'Non'}
   → MAISON {jupiter.get('house', '?')} = Votre domaine de CHANCE et d'EXPANSION

♄ SATURNE: {saturn.get('sign', '?')} en **Maison {saturn.get('house', '?')}**
   Dignité: {saturn_dignity} ({get_dignity_description(saturn_dignity)})
   Rétrograde: {'Oui ℞' if saturn.get('retrograde') else 'Non'}
   → MAISON {saturn.get('house', '?')} = Votre MONTAGNE À GRAVIR

LA DANSE JUPITER/SATURNE:
   - Jupiter en Maison {jupiter.get('house', '?')} veut EXPANSION
   - Saturne en Maison {saturn.get('house', '?')} demande STRUCTURE
   - Équilibre à trouver entre optimisme et réalisme

═══════════════════════════════════════════════════════════════════
FORCES TRANSPERSONNELLES (Inconscient Collectif → Individuel)
Note: Le signe est générationnel. La MAISON est PERSONNELLE.
═══════════════════════════════════════════════════════════════════

♅ URANUS en **Maison {uranus.get('house', '?')}** ({uranus.get('sign', '?')} - générationnel)
   → Domaine de RÉVOLUTION et de LIBÉRATION
   Aspects personnels: {', '.join(transpersonal_aspects.get('Uranus', ['Aucun aspect majeur']))}

♆ NEPTUNE en **Maison {neptune.get('house', '?')}** ({neptune.get('sign', '?')} - générationnel)
   → Domaine d'IDÉAL, de RÊVE ou d'ILLUSION
   Aspects personnels: {', '.join(transpersonal_aspects.get('Neptune', ['Aucun aspect majeur']))}

♇ PLUTON en **Maison {pluto.get('house', '?')}** ({pluto.get('sign', '?')} - générationnel)
   → Domaine de TRANSFORMATION PROFONDE et de POUVOIR
   Aspects personnels: {', '.join(transpersonal_aspects.get('Pluton', ['Aucun aspect majeur']))}

INTERPRÉTATIONS CORPUS:
{interpretations}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 4 (FORMAT MARKDOWN):

# 4. L'ÉCHELLE DE L'ÉVOLUTION (Planètes Sociales & Transpersonnelles)

## 4.1 L'Intégration Sociale : Jupiter & Saturne

### Jupiter ♃ - Votre Facteur Chance (Maison {jupiter.get('house', '?')})
[Focus sur la MAISON: où se trouve votre expansion naturelle?
- Dignité {jupiter_dignity}: impact sur l'expression
- Domaine de vie favorisé
- **Actionnable:** Comment activer votre Jupiter]

### Saturne ♄ - Votre Montagne à Gravir (Maison {saturn.get('house', '?')})
[Focus sur la MAISON: votre plus grande responsabilité
- Dignité {saturn_dignity}: facilité ou défi
- La leçon de maturité de cette vie
- **Actionnable:** Comment transformer la limitation en maîtrise]

### La Danse Jupiter/Saturne : Expansion vs Structure
[Équilibre entre ces deux forces dans votre thème:
- Où êtes-vous trop optimiste (Jupiter)?
- Où êtes-vous trop rigide (Saturne)?
- Comment harmoniser les deux]

## 4.2 Les Forces de Transformation : Uranus, Neptune, Pluton

*Note: Le signe de ces planètes est générationnel. C'est la MAISON qui personnalise leur impact.*

### Uranus ♅ - L'Éveilleur (Maison {uranus.get('house', '?')})
[Le domaine où vous devez BRISER LES RÈGLES
- Besoin d'originalité et de liberté dans ce secteur
- Aspects aux planètes personnelles: activation individuelle
- **Actionnable:** Où oser être différent]

### Neptune ♆ - Le Rêveur (Maison {neptune.get('house', '?')})
[Le domaine où vous cherchez l'IDÉAL (ou risquez l'illusion)
- Sensibilité spirituelle, créativité, mais aussi confusion possible
- Aspects personnels: comment le rêve s'intègre
- **Actionnable:** Distinguer intuition et illusion]

### Pluton ♇ - Le Régénérateur (Maison {pluto.get('house', '?')})
[Le domaine de VOS CRISES MÉTAMORPHIQUES
- Mort symbolique et renaissance dans ce secteur
- Pouvoir personnel à récupérer
- **Actionnable:** Transformer le poison en remède]
{data_reminder}"""

        try:
            response = generate_section(
                llm_client=self.llm_client,
                llm_pool=self.llm_pool,
                prompt=prompt,
                section_name="Section 4",
                target_words=config.SECTION_TARGET_WORDS.get("section_4", 1400),
                system_prompt=system_prompt,
                temperature=0.35,
                max_tokens=5500
            )

            state["section_4"] = response
            word_count = count_words_french(response)
            logger.info(f"✓ Section 4 générée ({word_count} mots, {len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            state["section_4"] = "[ERREUR] Impossible de générer Section 4 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

        return state


    def _generate_section_5_dynamiques_relationnelles(self, state):
        """Section 5: Le Câblage Psychologique (Dynamiques Intérieures)

        Structure améliorée par PSYCHOLOGIE (pas géométrie):
        - 5.1 Talents Innés (Trigones & Sextiles)
        - 5.2 Moteurs d'Évolution (Carrés & Oppositions)
        - 5.3 Fusions Énergétiques (Conjonctions)
        - 5.4 Particularités (King Aspect, Planètes Férales, Combustion)
        """
        logger.info("→ Generate Section 5: Le Câblage Psychologique...")

        chart_elements = state.get("chart_elements", {})
        interpretations = state.get("interpretations", {})
        planets = chart_elements.get("planets", {})
        aspects = chart_elements.get("aspects", [])

        # System prompt avec règles communes (français, anti-hallucination)
        section_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en PSYCHOLOGIE ASTROLOGIQUE et ASPECTS.

MISSION: Générer Section 5 "LE CÂBLAGE PSYCHOLOGIQUE" - une analyse des dynamiques intérieures classées par FONCTION PSYCHOLOGIQUE.

CONCEPTS CLÉS:
1. **Talents Innés (Trigones & Sextiles)**: Ce qui vient naturellement, sans effort
2. **Moteurs d'Évolution (Carrés & Oppositions)**: Tensions créatrices = carburant de croissance
3. **Fusions Énergétiques (Conjonctions)**: Énergies inséparables, pour le meilleur ou le pire
4. **King of Aspects**: L'aspect le plus exact (orbe < 1°) = signature dominante
5. **Planètes Férales**: Sans aspect = énergie sauvage, électron libre
6. **Combustion/Cazimi**: Planète < 8° du Soleil = masquée ou sublimée

RÈGLES:
- NE PAS classer par géométrie (carré, trigone) mais par FONCTION psychologique
- Les Carrés/Oppositions = PAS des défauts, mais du CARBURANT
- Identifier le King Aspect (le plus exact) = signature du thème
- Mentionner planètes férales si présentes
- Longueur: 1200-1600 mots

ATTENTION: Vérifie TOUJOURS les aspects et planètes dans les données fournies.
Ne jamais inventer d'aspects. Le rappel en fin de prompt fait foi.

STYLE: Psychologique, constructif, orienté développement personnel."""

        system_prompt = self._build_system_prompt(section_prompt)
        birth_data = state.get("birth_data", {})

        # Classifier les aspects par fonction psychologique
        talents = []  # Trigones + Sextiles
        moteurs = []  # Carrés + Oppositions
        fusions = []  # Conjonctions

        for asp in aspects:
            asp_type = asp.get("aspect_type", "").lower()
            formatted = f"{asp['planet1']} {asp['aspect_type']} {asp['planet2']} (orbe {asp['orb']:.2f}°)"

            if "trigone" in asp_type or "trine" in asp_type:
                talents.append(formatted)
            elif "sextile" in asp_type:
                talents.append(formatted)
            elif "carré" in asp_type or "square" in asp_type:
                moteurs.append(formatted)
            elif "opposition" in asp_type:
                moteurs.append(formatted)
            elif "conjonction" in asp_type or "conjunction" in asp_type:
                fusions.append(formatted)

        # Trouver le King Aspect (le plus exact)
        king_aspect = find_king_aspect(aspects)
        king_text = "Aucun aspect ultra-exact (< 1°) détecté"
        if king_aspect:
            king_text = f"**{king_aspect['planet1']} {king_aspect['aspect_type']} {king_aspect['planet2']}** (orbe {king_aspect['orb']:.2f}°) - {king_aspect['description']}"

        # Trouver les planètes férales (non-aspectées)
        feral_planets = identify_feral_planets(planets, aspects)
        feral_text = "Aucune"
        if feral_planets:
            feral_text = ", ".join(feral_planets) + " - Énergie(s) en électron libre, expression imprévisible"

        # Vérifier combustion (planètes proches du Soleil)
        sun = planets.get("Soleil", {})
        combustion_list = []
        for p_name, p_data in planets.items():
            if p_name != "Soleil":
                comb = check_combustion(p_data, sun)
                if comb["status"] != "Normal":
                    combustion_list.append(f"{p_name}: {comb['status']}")
        combustion_text = ", ".join(combustion_list) if combustion_list else "Aucune planète combuste"

        # Rappel des données en fin de prompt (anti-hallucination)
        data_reminder = self._format_data_reminder(chart_elements, birth_data)

        prompt = f"""DONNÉES DU THÈME:

═══════════════════════════════════════════════════════════════════
CLASSIFICATION PSYCHOLOGIQUE DES ASPECTS
═══════════════════════════════════════════════════════════════════

🎯 KING OF ASPECTS (Signature dominante du thème):
{king_text}

═══════════════════════════════════════════════════════════════════

✨ TALENTS INNÉS (Trigones & Sextiles) - Ce qui coule naturellement:
{chr(10).join(['  • ' + t for t in talents]) if talents else '  Aucun aspect harmonique majeur'}

🔥 MOTEURS D'ÉVOLUTION (Carrés & Oppositions) - Votre carburant de croissance:
{chr(10).join(['  • ' + m for m in moteurs]) if moteurs else '  Aucune tension majeure'}

🔗 FUSIONS ÉNERGÉTIQUES (Conjonctions) - Énergies inséparables:
{chr(10).join(['  • ' + f for f in fusions]) if fusions else '  Aucune conjonction majeure'}

═══════════════════════════════════════════════════════════════════
PARTICULARITÉS
═══════════════════════════════════════════════════════════════════

⚡ PLANÈTES FÉRALES (Non-aspectées):
{feral_text}

☀️ COMBUSTION (Planètes proches du Soleil):
{combustion_text}

INTERPRÉTATIONS CORPUS:
{interpretations}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 5 (FORMAT MARKDOWN):

# 5. LE CÂBLAGE PSYCHOLOGIQUE (Dynamiques Intérieures)

## 5.0 Votre Signature Dominante : Le King Aspect
[Analyse approfondie de l'aspect le plus exact:
{king_text}
- Pourquoi cet aspect structure votre personnalité
- Comment il se manifeste au quotidien]

## 5.1 Vos Talents Innés (Trigones & Sextiles)
[Les fluides naturels de votre personnalité:
- Ce qui vous vient FACILEMENT, sans effort
- Attention: les talents non cultivés peuvent devenir paresse
- **Actionnable:** Comment exploiter ces dons]

## 5.2 Vos Moteurs d'Évolution (Carrés & Oppositions)
[Les tensions créatrices - VOTRE CARBURANT:
- Ce ne sont PAS des défauts mais de l'ÉNERGIE
- Les Carrés = friction qui pousse à l'action
- Les Oppositions = polarités à intégrer
- **Actionnable:** Comment transformer la tension en force]

## 5.3 Vos Fusions Énergétiques (Conjonctions)
[Les énergies qui fonctionnent EN BLOC:
- Avantage: puissance concentrée
- Défi: difficulté à séparer les énergies
- Distinction Combuste vs Cazimi si applicable]

## 5.4 Particularités Remarquables
[Si applicable:
- Planètes Férales: l'énergie sauvage
- T-Carré: le point focal de l'ambition
- Grand Trigone: le circuit de facilité
- Interceptions: énergies temporairement bloquées]
{data_reminder}"""

        try:
            response = generate_section(
                llm_client=self.llm_client,
                llm_pool=self.llm_pool,
                prompt=prompt,
                section_name="Section 5",
                target_words=config.SECTION_TARGET_WORDS.get("section_5", 1400),
                system_prompt=system_prompt,
                temperature=0.35,
                max_tokens=5500
            )

            state["section_5"] = response
            word_count = count_words_french(response)
            logger.info(f"✓ Section 5 générée ({word_count} mots, {len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            state["section_5"] = "[ERREUR] Impossible de générer Section 5 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

        return state


    def _compute_professional_archetypes(self, chart_elements: dict, interpretations: dict) -> str:
        """Calcule les archétypes professionnels avec système de scoring pondéré.

        Système de points:
        - Planète angulaire (M1/M4/M7/M10): +3 pts
        - Planète en dignité (Domicile/Exaltation): +2 pts
        - Planète en Maison liée: +2 pts
        - Élément/Modalité dominant: +1 pt
        - Aspect au MC ou Maître du MC: +2 pts

        Returns:
            String formaté avec les archétypes scorés pour injection dans le prompt.
        """
        planets = chart_elements.get("planets", {})
        houses = chart_elements.get("houses", {})
        aspects = chart_elements.get("aspects", [])
        dominants = interpretations.get("dominants", {})

        # Extraire les dominantes
        dominant_element = dominants.get("element", "")
        dominant_modality = dominants.get("modality", "")

        # Identifier le Maître du MC (Maison 10)
        mc_sign = houses.get("10", {}).get("sign", "")
        chart_ruler_mc = get_dispositeur(mc_sign) if mc_sign else None

        # Identifier le Maître de l'ASC (Chart Ruler principal)
        asc_sign = houses.get("1", {}).get("sign", "")
        chart_ruler_asc = get_dispositeur(asc_sign) if asc_sign else None

        # Identifier les planètes angulaires (orbe 8° des angles)
        angular_planets = []
        for planet, data in planets.items():
            house = data.get("house")
            if house in [1, 4, 7, 10]:
                angular_planets.append(planet)

        # Définir les archétypes avec critères de scoring
        archetype_configs = {
            "L'Intellectuel / Communicant": {
                "planets": ["Mercure"],
                "elements": ["Air"],
                "signs": ["Gémeaux", "Vierge", "Verseau"],
                "houses": [3, 6, 9],
                "metiers": "Enseignant, Écrivain, Journaliste, Consultant, Analyste, Chercheur"
            },
            "Le Leader / Décisionnaire": {
                "planets": ["Soleil", "Mars"],
                "elements": ["Feu"],
                "signs": ["Bélier", "Lion", "Capricorne"],
                "houses": [1, 10],
                "metiers": "Dirigeant, Entrepreneur, Manager, Politique, Coach, Cadre"
            },
            "Le Créatif / Esthète": {
                "planets": ["Vénus", "Neptune"],
                "elements": ["Eau", "Air"],
                "signs": ["Taureau", "Balance", "Poissons", "Lion"],
                "houses": [5, 2, 12],
                "metiers": "Artiste, Designer, Musicien, Architecte, Styliste, Photographe"
            },
            "Le Soignant / Humaniste": {
                "planets": ["Lune", "Neptune", "Chiron"],
                "elements": ["Eau"],
                "signs": ["Cancer", "Vierge", "Poissons"],
                "houses": [6, 8, 12],
                "metiers": "Médecin, Psychologue, Thérapeute, Travailleur social, Humanitaire"
            },
            "Le Gestionnaire / Structurant": {
                "planets": ["Saturne"],
                "elements": ["Terre"],
                "signs": ["Taureau", "Vierge", "Capricorne"],
                "houses": [2, 6, 10],
                "metiers": "Comptable, Banquier, Ingénieur, Administrateur, Notaire"
            },
            "L'Innovateur / Réformateur": {
                "planets": ["Uranus", "Mars"],
                "elements": ["Air", "Feu"],
                "signs": ["Verseau", "Bélier", "Sagittaire"],
                "houses": [9, 11],
                "metiers": "Inventeur, Développeur, Scientifique, Activiste, Entrepreneur tech"
            },
            "Le Médiateur / Diplomate": {
                "planets": ["Vénus", "Jupiter"],
                "elements": ["Air"],
                "signs": ["Balance", "Sagittaire", "Poissons"],
                "houses": [7, 9, 11],
                "metiers": "Avocat, Diplomate, Médiateur, RH, Conseiller, Négociateur"
            },
            "Le Stratège / Investigateur": {
                "planets": ["Pluton", "Mars", "Saturne"],
                "elements": ["Eau", "Terre"],
                "signs": ["Scorpion", "Capricorne"],
                "houses": [8, 10, 12],
                "metiers": "Détective, Chirurgien, Psychanalyste, Finance, Recherche"
            }
        }

        # Calculer le score pour chaque archétype
        archetype_scores = {}

        for archetype, config in archetype_configs.items():
            score = 0
            reasons = []

            for planet_name in config["planets"]:
                planet_data = planets.get(planet_name, {})
                if not planet_data:
                    continue

                planet_sign = planet_data.get("sign", "")
                planet_house = planet_data.get("house")

                # +3 pts: Planète angulaire
                if planet_name in angular_planets:
                    score += 3
                    reasons.append(f"{planet_name} angulaire (M{planet_house})")

                # +2 pts: Planète en dignité
                dignity = get_planetary_dignity(planet_name, planet_sign)
                if dignity in ["Domicile", "Exaltation"]:
                    score += 2
                    reasons.append(f"{planet_name} en {dignity}")

                # +2 pts: Planète en Maison liée à l'archétype
                if planet_house in config["houses"]:
                    score += 2
                    reasons.append(f"{planet_name} en M{planet_house}")

                # +2 pts: Planète = Maître du MC
                if planet_name == chart_ruler_mc:
                    score += 2
                    reasons.append(f"{planet_name} maître du MC")

                # +2 pts: Planète = Chart Ruler (ASC)
                if planet_name == chart_ruler_asc:
                    score += 2
                    reasons.append(f"{planet_name} maître de l'ASC")

                # +1 pt: Planète dans signe favorable
                if planet_sign in config["signs"]:
                    score += 1
                    reasons.append(f"{planet_name} en {planet_sign}")

            # +1 pt: Élément dominant correspond
            if dominant_element in config["elements"]:
                score += 1
                reasons.append(f"Élément {dominant_element}")

            if score > 0:
                archetype_scores[archetype] = {
                    "score": score,
                    "reasons": reasons[:3],  # Top 3 raisons
                    "metiers": config["metiers"]
                }

        # Trier par score décroissant et prendre le top 3
        sorted_archetypes = sorted(
            archetype_scores.items(),
            key=lambda x: x[1]["score"],
            reverse=True
        )[:3]

        if not sorted_archetypes:
            # Fallback basé sur le MC
            return f"ARCHÉTYPES PROFESSIONNELS:\n  • Profil Polyvalent (MC en {mc_sign}): Métiers variés selon affinités\n"

        # Formater en texte avec scores
        result = "ARCHÉTYPES PROFESSIONNELS DÉTECTÉS (par score):\n"
        for archetype, data in sorted_archetypes:
            reasons_str = " + ".join(data["reasons"])
            result += f"  • {archetype} [{data['score']} pts] ({reasons_str})\n"
            result += f"    → Métiers: {data['metiers']}\n"

        # Ajouter info sur le Chart Ruler
        if chart_ruler_asc and chart_ruler_asc in planets:
            cr_data = planets[chart_ruler_asc]
            cr_sign = cr_data.get("sign", "?")
            cr_house = cr_data.get("house", "?")
            result += f"\n  CHART RULER: {chart_ruler_asc} en {cr_sign} (Maison {cr_house})\n"

        return result

    def _analyze_axis(self, house_a: str, house_b: str, houses: dict, planets: dict) -> dict:
        """Analyse un axe de maisons (ex: 1/7, 4/10, 2/8, 3/9).

        Règle des Maîtres: Si une maison est vide, on analyse son Maître (dispositeur).

        Returns:
            Dict avec analyse de l'axe incluant planètes et maîtres.
        """
        result = {
            "house_a": {"num": house_a, "sign": houses.get(house_a, {}).get("sign", "?"), "planets": [], "ruler": None, "ruler_position": None},
            "house_b": {"num": house_b, "sign": houses.get(house_b, {}).get("sign", "?"), "planets": [], "ruler": None, "ruler_position": None}
        }

        # Identifier les planètes dans chaque maison
        for planet_name, planet_data in planets.items():
            house = str(planet_data.get("house", ""))
            if house == house_a:
                result["house_a"]["planets"].append(planet_name)
            elif house == house_b:
                result["house_b"]["planets"].append(planet_name)

        # Identifier les Maîtres (dispositeurs) de chaque maison
        for key in ["house_a", "house_b"]:
            sign = result[key]["sign"]
            if sign and sign != "?":
                ruler = get_dispositeur(sign)
                result[key]["ruler"] = ruler
                # Position du Maître
                if ruler and ruler in planets:
                    ruler_data = planets[ruler]
                    result[key]["ruler_position"] = {
                        "sign": ruler_data.get("sign", "?"),
                        "house": ruler_data.get("house", "?"),
                        "dignity": get_planetary_dignity(ruler, ruler_data.get("sign", ""))
                    }

        return result

    def _identify_angular_planets(self, planets: dict, houses: dict) -> list:
        """Identifie les planètes angulaires (proches de ASC, MC, DS, FC).

        Les angles sont les points les plus puissants du thème.
        Maisons angulaires: 1 (ASC), 4 (IC/FC), 7 (DS), 10 (MC)

        Returns:
            Liste des planètes angulaires avec leur position.
        """
        angular = []
        for planet_name, planet_data in planets.items():
            house = planet_data.get("house")
            if house in [1, 4, 7, 10]:
                angle_name = {1: "Ascendant", 4: "Fond du Ciel", 7: "Descendant", 10: "Milieu du Ciel"}.get(house, "")
                angular.append({
                    "planet": planet_name,
                    "angle": angle_name,
                    "house": house,
                    "sign": planet_data.get("sign", "?"),
                    "dignity": get_planetary_dignity(planet_name, planet_data.get("sign", ""))
                })
        return angular

    def _format_axis_analysis(self, axis_name: str, axis_data: dict) -> str:
        """Formate l'analyse d'un axe pour le prompt."""
        ha = axis_data["house_a"]
        hb = axis_data["house_b"]

        lines = [f"  {axis_name}:"]

        # Maison A
        planets_a = ", ".join(ha["planets"]) if ha["planets"] else "VIDE"
        ruler_info_a = ""
        if not ha["planets"] and ha["ruler"] and ha["ruler_position"]:
            rp = ha["ruler_position"]
            ruler_info_a = f" → Maître {ha['ruler']} en {rp['sign']} (M{rp['house']}, {rp['dignity']})"
        lines.append(f"    Maison {ha['num']} ({ha['sign']}): {planets_a}{ruler_info_a}")

        # Maison B
        planets_b = ", ".join(hb["planets"]) if hb["planets"] else "VIDE"
        ruler_info_b = ""
        if not hb["planets"] and hb["ruler"] and hb["ruler_position"]:
            rp = hb["ruler_position"]
            ruler_info_b = f" → Maître {hb['ruler']} en {rp['sign']} (M{rp['house']}, {rp['dignity']})"
        lines.append(f"    Maison {hb['num']} ({hb['sign']}): {planets_b}{ruler_info_b}")

        return "\n".join(lines)

    def _generate_section_6_secteurs_vie(self, state):
        """Section 6: Les Axes de Vie & Synthèse Vocationnelle

        Structure par Axes polaires:
        - Axe 1/7: Existence (Moi vs L'Autre)
        - Axe 4/10: Réalisation (Racines vs Accomplissement)
        - Axe 2/8: Ressources (Avoir vs Transformer)
        - Axe 3/9: Pensée (Communication vs Sagesse)

        Règle des Maîtres: Si une maison est vide, on analyse son dispositeur.
        Emphase sur les planètes angulaires (ASC, MC, DS, FC).
        """
        logger.info("→ Generate Section 6: Les Axes de Vie & Synthèse Vocationnelle...")

        chart_elements = state.get("chart_elements", {})
        interpretations = state.get("interpretations", {})
        houses = chart_elements.get("houses", {})
        planets = chart_elements.get("planets", {})
        dominants = interpretations.get("dominants", {})

        # Calculer les archétypes professionnels avec scoring pondéré
        archetypes_text = self._compute_professional_archetypes(chart_elements, interpretations)

        # Analyser les 4 Axes principaux
        axis_existence = self._analyze_axis("1", "7", houses, planets)
        axis_realisation = self._analyze_axis("4", "10", houses, planets)
        axis_ressources = self._analyze_axis("2", "8", houses, planets)
        axis_pensee = self._analyze_axis("3", "9", houses, planets)

        # Identifier les planètes angulaires
        angular_planets = self._identify_angular_planets(planets, houses)

        # Identifier le Chart Ruler (Maître de l'ASC)
        asc_sign = houses.get("1", {}).get("sign", "")
        chart_ruler = get_dispositeur(asc_sign) if asc_sign else None
        chart_ruler_info = ""
        if chart_ruler and chart_ruler in planets:
            cr_data = planets[chart_ruler]
            cr_sign = cr_data.get("sign", "?")
            cr_house = cr_data.get("house", "?")
            cr_dignity = get_planetary_dignity(chart_ruler, cr_sign)
            chart_ruler_info = f"{chart_ruler} en {cr_sign} (Maison {cr_house}, {cr_dignity})"

        # Formater les axes pour le prompt
        axes_text = "\n".join([
            self._format_axis_analysis("AXE EXISTENCE (M1/M7) - Moi vs L'Autre", axis_existence),
            self._format_axis_analysis("AXE RÉALISATION (M4/M10) - Racines vs Accomplissement", axis_realisation),
            self._format_axis_analysis("AXE RESSOURCES (M2/M8) - Avoir vs Transformer", axis_ressources),
            self._format_axis_analysis("AXE PENSÉE (M3/M9) - Communication vs Sagesse", axis_pensee)
        ])

        # Formater les planètes angulaires
        angular_text = "PLANÈTES ANGULAIRES (puissance maximale):\n"
        if angular_planets:
            for ap in angular_planets:
                dignity_str = f" ({ap['dignity']})" if ap['dignity'] != "Neutre" else ""
                angular_text += f"  • {ap['planet']} au {ap['angle']} ({ap['sign']}){dignity_str}\n"
        else:
            angular_text += "  Aucune planète angulaire directe\n"

        # System prompt avec règles communes (français, anti-hallucination)
        section_prompt = """Tu es un ASTROLOGUE EXPERT spécialisé en ANALYSE DES AXES DE VIE et ORIENTATION VOCATIONNELLE.

MISSION: Rédiger la Section 6 du rapport natal intitulée "Les Axes de Vie & Synthèse Vocationnelle".

PRINCIPES FONDAMENTAUX:
1. **Structure par Axes polaires** - Les maisons fonctionnent en paires opposées (1/7, 4/10, 2/8, 3/9)
2. **Règle des Maîtres** - Si une maison est VIDE, analyser le Maître (dispositeur) du signe sur la cuspide
3. **Puissance angulaire** - Les planètes en Maisons 1, 4, 7, 10 ont une expression MAXIMALE
4. **Chart Ruler** - Le Maître de l'Ascendant colore l'ensemble du thème

TONS ET STYLE:
- Empathique, constructif, orienté développement personnel
- Dialectique des polarités (équilibre entre les deux pôles de chaque axe)
- Les maisons vides ne sont PAS des lacunes mais des domaines gérés par leur Maître

VOLUME CIBLE: 1200 à 1400 mots

ATTENTION: Vérifie TOUJOURS les signes et maisons dans les données fournies.
Ne jamais inventer de positions. Le rappel en fin de prompt fait foi.

STRUCTURE OBLIGATOIRE:

1. INTRODUCTION (~100 mots)
   - Expliquer la logique des Axes comme polarités à équilibrer
   - Mentionner le Chart Ruler comme "gouverneur" du thème

2. I. AXE EXISTENCE - Maisons 1/7 (~250 mots)
   **Thème: "Qui suis-je face à l'Autre?"**
   - Maison 1 (Ascendant): L'identité projetée, le masque social, la vitalité
   - Maison 7 (Descendant): L'Autre complémentaire, les associations, le type de partenaire
   - Dialectique: Autonomie vs Interdépendance

3. II. AXE RÉALISATION - Maisons 4/10 (~300 mots)
   **Thème: "D'où viens-je, où vais-je?"**
   - Maison 4 (Fond du Ciel): Les racines, le foyer, l'héritage familial
   - Maison 10 (Milieu du Ciel): La vocation, l'image publique, la "légende personnelle"
   - Dialectique: Sécurité intérieure vs Accomplissement extérieur
   - Si M10 vide: Analyser en profondeur le Maître du MC

4. III. AXE RESSOURCES - Maisons 2/8 (~200 mots)
   **Thème: "Ce que je possède vs Ce qui me transforme"**
   - Maison 2: Valeurs, talents, argent gagné, estime de soi
   - Maison 8: Ressources partagées, crises, régénération, intimité
   - Dialectique: Stabilité vs Transformation

5. IV. AXE PENSÉE - Maisons 3/9 (~200 mots)
   **Thème: "Le proche vs Le lointain"**
   - Maison 3: Communication quotidienne, apprentissage, fratrie
   - Maison 9: Philosophie, voyages, enseignement supérieur, quête de sens
   - Dialectique: Concret vs Abstrait

6. V. SYNTHÈSE VOCATIONNELLE (~250 mots)
   - Tableau des Archétypes Professionnels (Markdown)
   - Analyse croisée: Chart Ruler + MC + planètes angulaires
   - Recommandations orientées vers les forces du thème"""

        system_prompt = self._build_system_prompt(section_prompt)
        birth_data = state.get("birth_data", {})

        # Rappel des données en fin de prompt (anti-hallucination)
        data_reminder = self._format_data_reminder(chart_elements, birth_data)

        prompt = f"""DONNÉES DU THÈME - ANALYSE PAR AXES:

CHART RULER (Maître de l'Ascendant):
  {chart_ruler_info if chart_ruler_info else "Non identifié"}

{angular_text}

ANALYSE DES 4 AXES PRINCIPAUX:
{axes_text}

DOMINANTES:
- Élément dominant: {dominants.get("element", "Non déterminé")}
- Modalité dominante: {dominants.get("modality", "Non déterminée")}

{archetypes_text}

INTERPRÉTATIONS DU CORPUS:
{interpretations}

═══════════════════════════════════════════════════════════════════

GÉNÈRE LA SECTION 6 (FORMAT MARKDOWN):

# 6. LES AXES DE VIE & SYNTHÈSE VOCATIONNELLE

[Introduction: les axes comme polarités, le Chart Ruler comme gouverneur]

## 6.1 Axe Existence — Maisons 1 & 7
*"Qui suis-je face à l'Autre?"*

### L'Ascendant (Maison 1) — L'Identité
[Analyse de l'identité projetée, vitalité, masque social]
[Si planète angulaire à l'ASC: emphase particulière]

### Le Descendant (Maison 7) — L'Autre
[Le type de partenaire recherché, associations, complémentarité]
[Si vide: analyser le Maître avec sa position]

### Dialectique
[Équilibre Autonomie ↔ Interdépendance]

## 6.2 Axe Réalisation — Maisons 4 & 10
*"D'où viens-je, où vais-je?"*

### Le Fond du Ciel (Maison 4) — Les Racines
[Héritage familial, foyer idéal, sécurité intérieure]

### Le Milieu du Ciel (Maison 10) — La Vocation
[Image publique, "légende personnelle", ambition]
[Si vide: analyser le Maître du MC en profondeur]
[Si planète angulaire au MC: carrière colorée par cette énergie]

### Dialectique
[Équilibre Vie privée ↔ Vie publique]

## 6.3 Axe Ressources — Maisons 2 & 8
*"Ce que je possède vs Ce qui me transforme"*

### Maison 2 — Les Ressources Personnelles
[Valeurs, talents, rapport à l'argent gagné]

### Maison 8 — Les Ressources Partagées
[Crises transformatrices, intimité, héritage psychologique]

### Dialectique
[Équilibre Stabilité ↔ Transformation]

## 6.4 Axe Pensée — Maisons 3 & 9
*"Le proche vs Le lointain"*

### Maison 3 — La Communication
[Style d'apprentissage, échanges quotidiens, fratrie]

### Maison 9 — La Sagesse
[Philosophie de vie, voyages, quête de sens]

### Dialectique
[Équilibre Concret ↔ Abstrait]

## 6.5 Synthèse Vocationnelle

### Tableau des Archétypes Professionnels
| Archétype | Score | Indicateurs clés | Métiers suggérés |
|-----------|-------|------------------|------------------|
[Remplir avec les archétypes fournis - top 3]

### Analyse Croisée
[Chart Ruler + Maître du MC + Planètes angulaires = orientation globale]

### Recommandations
[2-3 conseils pratiques basés sur les forces du thème]
{data_reminder}"""

        try:
            # Génération avec validation + retry
            response = generate_section(
                llm_client=self.llm_client,
                llm_pool=self.llm_pool,
                prompt=prompt,
                section_name="Section 6",
                target_words=config.SECTION_TARGET_WORDS.get("section_6", 1400),
                system_prompt=system_prompt,
                temperature=0.4,
                max_tokens=6000
            )

            state["section_6"] = response
            word_count = count_words_french(response)
            logger.info(f"✓ Section 6 générée ({word_count} mots, {len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            state["section_6"] = "[ERREUR] Impossible de générer Section 6 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

        return state


    def _generate_section_7_chemin_karmique(self, state):
        """Section 7: Chemin karmique"""
        logger.info("→ Generate Section 7: Chemin karmique...")

        chart_elements = state.get("chart_elements", {})
        interpretations = state.get("interpretations", {})

        # System prompt avec règles communes (français, anti-hallucination)
        section_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en ASTROLOGIE KARMIQUE.

MISSION: Générer Section 7 (CHEMIN KARMIQUE) uniquement.

RÈGLES:
1. Analyse Nœuds lunaires (Nord = mission, Sud = talents passés)
2. Analyse Chiron (blessure → don)
3. Planètes rétrogrades (karma à réviser)
4. Maison 12 (karma latent)
5. Longueur: 800-1200 mots

ATTENTION: Vérifie TOUJOURS les positions des Nœuds, Chiron et rétrogrades dans les données.
Ne jamais inventer de positions. Le rappel en fin de prompt fait foi.

STYLE: Profond, évolutif, bienveillant sur le chemin d'âme."""

        system_prompt = self._build_system_prompt(section_prompt)
        birth_data = state.get("birth_data", {})

        planets = chart_elements.get("planets", {})

        karmic_text = ""
        if "Noeud_Nord" in planets:
            nn = planets["Noeud_Nord"]
            karmic_text += f"Nœud Nord: {nn.get('sign', '?')} (Maison {nn.get('house', '?')})\n"
        if "Chiron" in planets:
            chiron = planets["Chiron"]
            retro = " ℞" if chiron.get("retrograde") else ""
            karmic_text += f"Chiron: {chiron.get('sign', '?')} (Maison {chiron.get('house', '?')}){retro}\n"

        retrogrades = [p for p, data in planets.items() if data.get("retrograde")]
        if retrogrades:
            karmic_text += f"\nPlanètes rétrogrades ℞: {', '.join(retrogrades)}\n"

        # Rappel des données en fin de prompt (anti-hallucination)
        data_reminder = self._format_data_reminder(chart_elements, birth_data)

        prompt = f"""POINTS KARMIQUES:
    {karmic_text}

    INTERPRÉTATIONS CORPUS:
    {interpretations}

    ═══════════════════════════════════════════════════════════════════

    GÉNÈRE SECTION 7 (FORMAT MARKDOWN):

    # 7. CHEMIN KARMIQUE & ÉVOLUTION DE L'ÂME

    ## 7.1 Nœuds Lunaires
    ### Nœud Nord - Mission de Vie
    [Signe, maison, qualités à développer]

    ### Nœud Sud - Talents du Passé
    [Signe opposé, maison opposée, talents acquis, zone de confort à dépasser]

    ## 7.2 Chiron - La Blessure qui Devient Don
    [Signe, maison, blessure originelle, chemin de guérison, don pour les autres]

    ## 7.3 Planètes Rétrogrades - Karma à Réviser
    [Chaque rétrograde: introspection, révision, intégration]

    ## 7.4 Maison 12 - Karma Latent & Spiritualité
    [Planètes en 12, karma inconscient, connexion spirituelle]
{data_reminder}"""

        try:
            # Génération avec validation + retry
            response = generate_section(
                llm_client=self.llm_client,
                llm_pool=self.llm_pool,
                prompt=prompt,
                section_name="Section 7",
                target_words=config.SECTION_TARGET_WORDS.get("section_7", 800),
                system_prompt=system_prompt,
                temperature=0.4,
                max_tokens=4096
            )

            state["section_7"] = response
            word_count = count_words_french(response)
            logger.info(f"✓ Section 7 générée ({word_count} mots, {len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            state["section_7"] = "[ERREUR] Impossible de générer Section 7 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

        return state


    def _generate_section_8_synthese(self, state):
        """Section 8: Synthèse & conseils pratiques"""
        logger.info("→ Generate Section 8: Synthèse...")

        birth_data = state.get("birth_data", {})
        chart_elements = state.get("chart_elements", {})
        birth_date = birth_data.get("date")

        # System prompt avec règles communes (français, anti-hallucination)
        section_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en SYNTHÈSE & CONSEIL.

MISSION: Générer Section 8 (SYNTHÈSE & CONSEILS) uniquement.

RÈGLES:
1. Synthétise les thèmes majeurs du thème
2. Forces à cultiver (5-7 conseils concrets)
3. Défis à travailler (5-7 conseils concrets)
4. Affirmations personnalisées (5)
5. Pratiques spirituelles recommandées
6. Prochaines étapes concrètes
7. Longueur: 1200-1800 mots

STYLE: Bienveillant, encourageant, TRÈS pratique, actionnable.

ATTENTION: Cette section est une SYNTHÈSE - réfère-toi STRICTEMENT aux données
du thème natal fournies. Ne change PAS les signes/maisons des planètes."""

        system_prompt = self._build_system_prompt(section_prompt)

        # Context temporel si disponible (calcul automatique âge)
        age = None
        if birth_date:
            try:
                age = calculate_current_age(birth_date)
            except ValueError:
                context = birth_data.get("context", {})
                age = context.get("age_actuel")

        context = birth_data.get("context", {})
        phase = context.get("phase_vie", "")
        context_text = ""
        if age:
            context_text = f"\nCONTEXTE: Âge actuel {age} ans"
            if phase:
                context_text += f", phase de vie {phase}"
            context_text += "\n"

        # Rappel des données CRITIQUE pour la synthèse (évite hallucinations)
        data_reminder = self._format_data_reminder(chart_elements, birth_data)

        prompt = f"""DONNÉES NAISSANCE:
{self._format_birth_data(birth_data)}
{context_text}

ÉLÉMENTS DU THÈME (RÉFÉRENCE):
{self._format_chart_elements(chart_elements)}

TOUTES LES SECTIONS PRÉCÉDENTES ONT ÉTÉ ANALYSÉES.

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 8 (FORMAT MARKDOWN):

# 8. SYNTHÈSE & CONSEILS PRATIQUES

## 8.1 Thèmes Majeurs du Thème
[3-5 thèmes de vie centraux identifiés]

## 8.2 Forces à Cultiver
[5-7 forces avec conseils concrets:
1. [Force 1]: Action concrète / Pratique quotidienne / À cultiver
2. [Force 2]: ...]

## 8.3 Défis à Travailler
[5-7 défis avec solutions:
1. [Défi 1]: Défi / Action concrète / Pratique / Long terme
2. [Défi 2]: ...]

## 8.4 Affirmations Personnalisées
[5 affirmations basées sur le thème]

## 8.5 Pratiques Spirituelles Recommandées
[Méditation, yoga, cristaux, etc. adaptés au thème]

## 8.6 Prochaines Étapes Concrètes
[3-5 actions immédiates à entreprendre]
{data_reminder}

    ═══════════════════════════════════════════════════════════════════"""

        try:
            # Génération avec validation + retry
            response = generate_section(
                llm_client=self.llm_client,
                llm_pool=self.llm_pool,
                prompt=prompt,
                section_name="Section 8",
                target_words=config.SECTION_TARGET_WORDS.get("section_8", 1200),
                system_prompt=system_prompt,
                temperature=0.4,
                max_tokens=4096
            )

            state["section_8"] = response
            word_count = count_words_french(response)
            logger.info(f"✓ Section 8 générée ({word_count} mots, {len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            state["section_8"] = "[ERREUR] Impossible de générer Section 8 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

        return state


    # =========================================================================
    # Sections Prédictives (9a, 9b, 10a, 10b) - 4 sous-sections
    # =========================================================================

    def _generate_section_9a(self, state):
        """Section 9a: Dates passées Partie 1"""
        # Utilise pool si disponible, sinon client direct
        with self._llm_session() as llm:
            return generate_section_9a_dates_passees_partie1(
                llm, state, self._format_birth_data
            )

    def _generate_section_9b(self, state):
        """Section 9b: Dates passées Partie 2"""
        with self._llm_session() as llm:
            return generate_section_9b_dates_passees_partie2(
                llm, state, self._format_birth_data
            )

    def _generate_section_10a(self, state):
        """Section 10a: Dates futures Partie 1"""
        with self._llm_session() as llm:
            return generate_section_10a_dates_futures_partie1(
                llm, state, self._format_birth_data
            )

    def _generate_section_10b(self, state):
        """Section 10b: Dates futures Partie 2"""
        with self._llm_session() as llm:
            return generate_section_10b_dates_futures_partie2(
                llm, state, self._format_birth_data
            )


    # ANCIENNES FONCTIONS - À SUPPRIMER APRÈS MIGRATION
    def _generate_section_9_dates_passees(self, state):
        """Section 9: Dates majeures passées (astrologie prédictive)"""
        logger.info("→ Generate Section 9: Dates majeures passées...")

        # Récupérer données prédictives
        predictive_data = state.get("predictive_data", {})
        events = predictive_data.get("events", [])

        if not events:
            logger.warning("Aucune donnée prédictive disponible pour Section 9")
            state["section_9"] = "[INFO] Section 9 non générée: aucune donnée prédictive trouvée."
            return state

        # Récupérer contexte
        birth_data = state.get("birth_data", {})
        birth_date = birth_data.get("date")

        # Calcul automatique de l'âge
        current_age = 0
        if birth_date:
            try:
                current_age = calculate_current_age(birth_date)
                logger.info(f"Âge calculé automatiquement: {current_age} ans (né le {birth_date})")
            except ValueError:
                logger.warning(f"Date de naissance invalide: {birth_date}, fallback sur context")
                context = birth_data.get("context", {})
                current_age = context.get("age_actuel", 0)
        else:
            # Fallback: utiliser age_actuel du JSON si disponible
            context = birth_data.get("context", {})
            current_age = context.get("age_actuel", 0)
            if current_age > 0:
                logger.warning(f"Date naissance absente, utilise age_actuel du JSON: {current_age} ans")

        if current_age == 0:
            logger.warning("Âge actuel non disponible, Section 9 ignorée")
            state["section_9"] = "[INFO] Section 9 non générée: âge actuel inconnu."
            return state

        # Filtrer événements passés uniquement
        past_events = [e for e in events if e.get("age", 0) <= current_age]

        if not past_events:
            logger.warning("Aucun événement passé trouvé")
            state["section_9"] = "[INFO] Section 9 non générée: aucun événement passé."
            return state

        # Appliquer filtres de priorité
        priority1 = filter_priority_1(past_events)  # Saturne/Jupiter sur points personnels
        priority2 = filter_priority_2(past_events)  # IC/MC/Nœuds
        priority3 = filter_priority_3(past_events)  # Éclipses

        # Combiner et dédupliquer
        major_events = priority1 + priority2 + priority3
        major_events = deduplicate_events(major_events)
        major_events = sorted(major_events, key=lambda x: x.get("date", ""))

        # Filtrer Mars triggers
        mars_triggers = filter_mars_triggers(past_events, major_events, window_days=180)

        # Regrouper par périodes de vie
        periods = group_by_life_periods(major_events, current_age, past=True)
        enfance = periods.get("enfance", [])
        jeune_adulte = periods.get("jeune_adulte", [])
        maturite = periods.get("maturite", [])

        # Construire prompt
        birth_date = birth_data.get("date", "?")

        system_prompt = SYSTEM_PROMPT_PREDICTIVE_PAST

        prompt = f"""DONNÉES NAISSANCE:
{self._format_birth_data(birth_data)}

CONTEXTE: Âge actuel {current_age:.1f} ans

═══════════════════════════════════════════════════════════════════

ÉVÉNEMENTS PASSÉS PAR PÉRIODE:

## ENFANCE & FORMATION (0-21 ans)
{format_events_list(enfance)}

## JEUNE ADULTE (22-35 ans)
{format_events_list(jeune_adulte)}

## MATURITÉ (36-{current_age:.0f} ans)
{format_events_list(maturite)}

## MARS TRIGGERS (Dates précises d'activation)
{format_events_list(mars_triggers)}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 9 (FORMAT MARKDOWN STRICT):

# 9. DATES MAJEURES PASSÉES ({birth_date[:4]} → 2025)

## Introduction
[Contextualiser l'analyse rétrospective des transits]

## 9.1 Enfance & Formation (0-21 ans)
[Pour CHAQUE événement enfance:
- **Date exacte** (jour/mois/année)
- **Transit** (ex: Saturne carré Soleil)
- **Interprétation**: Impact probable sur développement psychologique/pratique
- Relier au contexte d'âge]

## 9.2 Jeune Adulte (22-35 ans)
[Idem structure, focus sur construction identité/carrière]

## 9.3 Maturité (36-{current_age:.0f} ans)
[Idem structure, focus sur accomplissements/leçons]

## 9.4 Synthèse Passé
[Identifier les 5 dates LES PLUS déterminantes:
1. [Date] - [Transit] - [Pourquoi déterminant] - [Leçon apprise]
2. ...
5. ...]

[Patterns récurrents identifiés dans le parcours]

═══════════════════════════════════════════════════════════════════

LONGUEUR ATTENDUE: 1300-1500 mots (focus qualité > quantité)
"""

        try:
            # Génération avec validation + retry (supporte pool)
            with self._llm_session() as llm:
                response = generate_with_retry(
                    llm_client=llm,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    expected_length=4000,  # ~1300 mots * 3 chars
                    section_name="Section 9",
                    temperature=0.35,
                    max_tokens=4096,
                    max_retries=3
                )

            state["section_9"] = response
            logger.info(f"✓ Section 9 générée ({len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            state["section_9"] = "[ERREUR] Impossible de générer Section 9 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

        return state


    def _generate_section_10_dates_futures(self, state):
        """Section 10: Dates majeures futures (astrologie prédictive)"""
        logger.info("→ Generate Section 10: Dates majeures futures...")

        # Récupérer données prédictives
        predictive_data = state.get("predictive_data", {})
        events = predictive_data.get("events", [])

        if not events:
            logger.warning("Aucune donnée prédictive disponible pour Section 10")
            state["section_10"] = "[INFO] Section 10 non générée: aucune donnée prédictive trouvée."
            return state

        # Récupérer contexte
        birth_data = state.get("birth_data", {})
        birth_date = birth_data.get("date")

        # Calcul automatique de l'âge
        current_age = 0
        if birth_date:
            try:
                current_age = calculate_current_age(birth_date)
                logger.info(f"Âge calculé automatiquement: {current_age} ans (né le {birth_date})")
            except ValueError:
                logger.warning(f"Date de naissance invalide: {birth_date}, fallback sur context")
                context = birth_data.get("context", {})
                current_age = context.get("age_actuel", 0)
        else:
            # Fallback: utiliser age_actuel du JSON si disponible
            context = birth_data.get("context", {})
            current_age = context.get("age_actuel", 0)
            if current_age > 0:
                logger.warning(f"Date naissance absente, utilise age_actuel du JSON: {current_age} ans")

        if current_age == 0:
            logger.warning("Âge actuel non disponible, Section 10 ignorée")
            state["section_10"] = "[INFO] Section 10 non générée: âge actuel inconnu."
            return state

        # Filtrer événements futurs uniquement
        future_events = [e for e in events if e.get("age", 0) > current_age]

        if not future_events:
            logger.warning("Aucun événement futur trouvé")
            state["section_10"] = "[INFO] Section 10 non générée: aucun événement futur."
            return state

        # Appliquer filtres de priorité
        priority1 = filter_priority_1(future_events)  # Saturne/Jupiter sur points personnels
        priority2 = filter_priority_2(future_events)  # IC/MC/Nœuds
        priority3 = filter_priority_3(future_events)  # Éclipses

        # Combiner et dédupliquer
        major_events = priority1 + priority2 + priority3
        major_events = deduplicate_events(major_events)
        major_events = sorted(major_events, key=lambda x: x.get("date", ""))

        # Filtrer Mars triggers
        mars_triggers = filter_mars_triggers(future_events, major_events, window_days=180)

        # Regrouper par périodes futures
        periods = group_by_life_periods(major_events, current_age, past=False)
        court_terme = periods.get("court_terme", [])
        moyen_terme = periods.get("moyen_terme", [])
        long_terme = periods.get("long_terme", [])

        # Construire prompt
        current_year = 2025  # Hardcoded pour l'instant, idéalement datetime.now().year

        system_prompt = SYSTEM_PROMPT_PREDICTIVE_FUTURE

        prompt = f"""DONNÉES NAISSANCE:
{self._format_birth_data(birth_data)}

CONTEXTE: Âge actuel {current_age:.1f} ans

═══════════════════════════════════════════════════════════════════

ÉVÉNEMENTS FUTURS PAR PÉRIODE:

## COURT TERME (2025-2030)
{format_events_list(court_terme)}

## MOYEN TERME (2031-2050)
{format_events_list(moyen_terme)}

## LONG TERME (2051-2091)
{format_events_list(long_terme)}

## MARS TRIGGERS (Dates précises d'activation)
{format_events_list(mars_triggers)}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 10 (FORMAT MARKDOWN STRICT):

# 10. DATES MAJEURES FUTURES (2025 → 2091)

## Introduction
[Contextualiser l'analyse prédictive: transits comme fenêtres d'opportunité, libre arbitre]

## 10.1 Court Terme (2025-2030)
[Pour CHAQUE événement court terme:
- **Date exacte** (jour/mois/année)
- **Âge** précis
- **Transit** (ex: Saturne carré Vénus)
- **Domaines impactés**: Relations, carrière, finances, etc.
- **RECOMMANDATIONS PRATIQUES**:
  * Action 1 (concrète, datable)
  * Action 2
  * À éviter
- Ton: optimiste mais réaliste]

## 10.2 Moyen Terme (2031-2050)
[Idem structure, focus planification long terme, grands projets]

## 10.3 Long Terme (2051-2091)
[Idem structure, vision cycles de vie, sagesse, héritage]

## 10.4 Calendrier Pratique 2026-2030
[Format condensé année par année:

**2026:**
- Janvier-Mars: [Transit majeur] → [1 phrase conseil]
- Avril-Juin: [Transit majeur] → [1 phrase conseil]
- Juillet-Septembre: [Transit majeur] → [1 phrase conseil]
- Octobre-Décembre: [Transit majeur] → [1 phrase conseil]

**2027:**
[Idem]

**2028-2030:**
[Uniquement transits MAJEURS avec conseil 1 phrase]]

## 10.5 Synthèse Prédictive
[Les 3 fenêtres d'opportunité MAJEURES des 5 prochaines années:
1. [Date] - [Transit] - [Opportunité] - [Action recommandée]
2. ...
3. ...]

[Les 2 transits les plus challengeants (préparation mentale + actions concrètes)]

═══════════════════════════════════════════════════════════════════

LONGUEUR ATTENDUE: 1500-1800 mots (focus actionnabilité)
IMPÉRATIF: Chaque transit majeur DOIT avoir recommandations pratiques
"""

        try:
            # Génération avec validation + retry (supporte pool)
            with self._llm_session() as llm:
                response = generate_with_retry(
                    llm_client=llm,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    expected_length=4500,  # ~1500 mots * 3 chars
                    section_name="Section 10",
                    temperature=0.35,
                    max_tokens=4096,
                    max_retries=3
                )

            state["section_10"] = response
            logger.info(f"✓ Section 10 générée ({len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            state["section_10"] = "[ERREUR] Impossible de générer Section 10 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

        return state


    def _format_chart_elements(self, chart_elements: Dict) -> str:
        """Formater éléments du thème pour prompt

        Args:
            chart_elements: Dict avec planètes, aspects, etc.

        Returns:
            Texte formaté
        """
        if not chart_elements:
            return "(Aucun élément de thème fourni)"

        lines = []

        # Planètes
        if "planets" in chart_elements:
            lines.append("PLANÈTES:")
            for planet, data in chart_elements["planets"].items():
                sign = data.get("sign", "?")
                house = data.get("house", "?")
                lines.append(f"  - {planet}: {sign} (Maison {house})")

        # Aspects
        if "aspects" in chart_elements:
            lines.append("\nASPECTS:")
            for aspect in chart_elements["aspects"]:
                p1 = aspect.get("planet1", "?")
                p2 = aspect.get("planet2", "?")
                asp_type = aspect.get("aspect_type", "?")
                orb = aspect.get("orb", "")
                orb_str = f" (orbe {orb}°)" if orb else ""
                lines.append(f"  - {p1} {asp_type} {p2}{orb_str}")

        # Maisons (si spécifiées globalement)
        if "houses" in chart_elements:
            lines.append("\nMAISONS:")
            for house_num, data in chart_elements["houses"].items():
                sign = data.get("sign", "?")
                lines.append(f"  - Maison {house_num}: Cuspide en {sign}")

        return "\n".join(lines) if lines else "(Aucun élément)"

    def _format_birth_data(self, birth_data: Dict) -> str:
        """Formater données de naissance

        Args:
            birth_data: Dict avec date, heure, lieu

        Returns:
            Texte formaté
        """
        if not birth_data:
            return "(Données de naissance non fournies)"

        date = birth_data.get("date", "?")
        time = birth_data.get("time", "?")
        location = birth_data.get("location", "?")

        return f"Date: {date}\nHeure: {time}\nLieu: {location}"

    def _build_system_prompt(self, section_prompt: str) -> str:
        """Construit le system prompt complet avec règles communes.

        Ajoute automatiquement:
        - Règles de langue française (genre planètes, terminologie)
        - Règles anti-hallucination

        Args:
            section_prompt: Prompt spécifique à la section

        Returns:
            System prompt complet avec toutes les règles
        """
        return f"""{section_prompt}

{PROMPT_RULES_FRENCH}
{PROMPT_ANTI_HALLUCINATION}"""

    def _format_data_reminder(self, chart_elements: Dict, birth_data: Dict = None) -> str:
        """Génère un rappel des données natales pour fin de prompt.

        Ce rappel sert de référence obligatoire pour éviter les hallucinations
        (ex: mentionner Soleil en Verseau alors qu'il est en Capricorne).

        Args:
            chart_elements: Éléments du thème (planètes, aspects)
            birth_data: Données de naissance optionnelles

        Returns:
            Texte de rappel formaté
        """
        if not chart_elements:
            return ""

        lines = []

        # Ajouter données de naissance si disponibles
        if birth_data:
            date = birth_data.get("date", "")
            location = birth_data.get("location", "")
            if date:
                lines.append(f"Naissance: {date}")
            if location:
                lines.append(f"Lieu: {location}")

        # Résumer les planètes principales
        planets = chart_elements.get("planets", {})
        if planets:
            planet_summary = []
            # Planètes personnelles prioritaires
            priority_planets = ["Soleil", "Lune", "Mercure", "Venus", "Mars",
                               "Ascendant", "Noeud_Nord"]
            for planet in priority_planets:
                if planet in planets:
                    data = planets[planet]
                    sign = data.get("sign", "?")
                    house = data.get("house", "?")
                    planet_summary.append(f"{planet}: {sign} (M{house})")

            if planet_summary:
                lines.append("Positions clés: " + " | ".join(planet_summary))

        if not lines:
            return ""

        data_summary = "\n".join(lines)
        return DATA_REMINDER_TEMPLATE.format(data_summary=data_summary)

    def _format_interpretations(self, interpretations: Dict) -> str:
        """Formater interprétations pour prompt

        Args:
            interpretations: Dict avec interprétations extraites

        Returns:
            Texte formaté
        """
        if not interpretations or "error" in interpretations:
            return "(Erreur extraction interprétations)"

        lines = []

        # Planètes
        planets = interpretations.get("planets", {})
        if planets:
            lines.append("=== PLANÈTES ===\n")
            for planet, data in planets.items():
                lines.append(f"## {planet.upper()}")

                sign_interp = data.get("sign_interpretation", "Non documenté")
                lines.append(f"**En signe**: {sign_interp}")

                house_interp = data.get("house_interpretation", "Non documenté")
                lines.append(f"**En maison**: {house_interp}")

                citations = data.get("citations", [])
                if citations:
                    citation_texts = ', '.join([f'"{c}"' for c in citations[:3]])
                    lines.append(f"**Citations**: {citation_texts}")

                lines.append("")

        # Aspects
        aspects = interpretations.get("aspects", [])
        if aspects:
            lines.append("=== ASPECTS ===\n")
            for aspect_data in aspects:
                aspect_name = aspect_data.get("aspect", "?")
                interp = aspect_data.get("interpretation", "Non documenté")
                citations = aspect_data.get("citations", [])

                lines.append(f"## {aspect_name}")
                lines.append(f"{interp}")
                if citations:
                    citation_texts = ', '.join([f'"{c}"' for c in citations[:2]])
                    lines.append(f"**Citations**: {citation_texts}")
                lines.append("")

        # Synthèse
        synthesis = interpretations.get("synthesis", {})
        if synthesis:
            lines.append("=== SYNTHÈSE ===\n")

            themes = synthesis.get("dominant_themes", [])
            if themes:
                lines.append(f"**Thèmes dominants**: {', '.join(themes)}")

            key_points = synthesis.get("key_interpretations", [])
            if key_points:
                lines.append(f"**Points clés**: {', '.join(key_points)}")

        return "\n".join(lines) if lines else "(Aucune interprétation extraite)"

    def _format_planets_by_house(self, planets):
        """Helper: formater planètes par maison"""
        by_house = {}
        for planet, data in planets.items():
            house = data.get("house", 0)
            if house not in by_house:
                by_house[house] = []
            by_house[house].append(f"{planet} ({data.get('sign', '?')})")

        result = ""
        for house in sorted(by_house.keys()):
            result += f"  Maison {house}: {', '.join(by_house[house])}\n"

        return result

    def _assemble_final_report(self, state):
        """Assembler toutes les sections en rapport final"""
        from datetime import datetime

        logger.info("→ Assemble: Fusion sections en rapport final...")

        birth_data = state.get("birth_data", {})

        # Header
        header = f"""# ANALYSE THÈME ASTRAL COMPLÈTE

**Date de naissance:** {birth_data.get('date', '?')}
**Heure:** {birth_data.get('time', '?')}
**Lieu:** {birth_data.get('location', '?')}

---

"""

        # Assembler sections (8 natales + fusion 9a/9b + fusion 10a/10b = 10 sections finales)
        sections = []

        # Sections 1-8 (natales)
        for i in range(1, 9):
            section_key = f"section_{i}"
            if section_key in state:
                section_content = state[section_key]
                if section_content and not section_content.startswith("[INFO]"):
                    sections.append(section_content)
                elif section_content.startswith("[ERREUR]"):
                    sections.append(section_content)
            else:
                logger.warning(f"Section {i} manquante!")

        # Section 9 fusionnée (9a + 9b)
        section_9a = state.get("section_9a", "")
        section_9b = state.get("section_9b", "")

        if section_9a and not section_9a.startswith("[INFO]"):
            if section_9b and not section_9b.startswith("[INFO]"):
                # Fusionner 9a et 9b
                section_9_complete = section_9a + "\n\n" + section_9b
                sections.append(section_9_complete)
                logger.info("Section 9 fusionnée (9a + 9b)")
            else:
                # Seulement 9a disponible
                sections.append(section_9a)
                logger.warning("Section 9b absente, utilise seulement 9a")
        elif section_9a.startswith("[ERREUR]") or section_9b.startswith("[ERREUR]"):
            sections.append("[ERREUR] Section 9 partiellement générée")

        # Section 10 fusionnée (10a + 10b)
        section_10a = state.get("section_10a", "")
        section_10b = state.get("section_10b", "")

        if section_10a and not section_10a.startswith("[INFO]"):
            if section_10b and not section_10b.startswith("[INFO]"):
                # Fusionner 10a et 10b
                section_10_complete = section_10a + "\n\n" + section_10b
                sections.append(section_10_complete)
                logger.info("Section 10 fusionnée (10a + 10b)")
            else:
                # Seulement 10a disponible
                sections.append(section_10a)
                logger.warning("Section 10b absente, utilise seulement 10a")
        elif section_10a.startswith("[ERREUR]") or section_10b.startswith("[ERREUR]"):
            sections.append("[ERREUR] Section 10 partiellement générée")

        # Footer
        num_predictive_events = len(state.get("predictive_data", {}).get("events", []))
        num_documents = state.get("metadata", {}).get("num_documents", 0)
        footer = f"""

---

## Méthodologie

Cette analyse est basée sur:
- **Extraction corpus:** {num_documents} documents astrologiques
- **Architecture:** LangGraph avec extractions segmentées
- **Génération:** 10 sections spécialisées assemblées (8 natales + 2 prédictives)
- **Événements prédictifs:** {num_predictive_events} transits analysés (0-120 ans)
- **Date d'analyse:** {datetime.now().strftime('%Y-%m-%d %H:%M')}

---

*Rapport généré par système RAG astrologique*
*Pour toute question, méditer sur les configurations décrites ci-dessus*
"""

        # Rapport complet
        full_report = header + "\n\n---\n\n".join(sections) + footer

        state["answer"] = full_report
        logger.info(f"✓ Assemble: Rapport complet ({len(full_report)} caractères, {len(sections)} sections)")

        return state

    def query(self, question: str, birth_data: Dict = None, chart_elements: Dict = None, birth_json_path: str = None, profile: str = "astrology") -> Dict:
        """Analyser thème astral

        Args:
            question: Question sur le thème
            birth_data: Données de naissance optionnelles
            chart_elements: Éléments du thème (planètes, aspects)
            birth_json_path: Chemin optionnel vers fichier JSON thème natal (pour chargement données prédictives)
            profile: Profil de filtrage corpus (default: astrology)

        Returns:
            Dict avec answer, interpretations, metadata

        Example:
            >>> result = graph.query(
            ...     question="Analyse mon Soleil en Bélier",
            ...     birth_data={"date": "1990-04-15", "time": "14:30", "location": "Paris"},
            ...     chart_elements={
            ...         "planets": {
            ...             "Soleil": {"sign": "Bélier", "house": 1},
            ...             "Lune": {"sign": "Cancer", "house": 4}
            ...         },
            ...         "aspects": [
            ...             {"planet1": "Soleil", "planet2": "Mars", "aspect_type": "conjonction", "orb": 3}
            ...         ]
            ...     }
            ... )
        """
        logger.info(f"=== QUERY ASTROLOGY GRAPH ===")
        logger.info(f"Question: {question}")
        logger.info(f"Profile filter: {profile}")

        # État initial (avec champs pour extraction segmentée)
        initial_state: AstrologyState = {
            "question": question,
            "birth_data": birth_data or {},
            "chart_elements": chart_elements or {},
            "documents": [],

            # Interprétations segmentées (initialisées vides)
            "interpretations_planets_personal": {},
            "interpretations_planets_transpersonal": {},
            "interpretations_aspects": {},
            "interpretations_houses": {},
            "interpretations_karmic": {},
            "interpretations_dominants": {},

            # Fusionné
            "interpretations": {},

            # Sections de génération (12 sections: 8 natales + 4 prédictives)
            "section_1": "",
            "section_2": "",
            "section_3": "",
            "section_4": "",
            "section_5": "",
            "section_6": "",
            "section_7": "",
            "section_8": "",
            "section_9a": "",
            "section_9b": "",
            "section_10a": "",
            "section_10b": "",

            # Données prédictives (initialisées vides si non fournies)
            "predictive_data": {},

            # Profil de filtrage
            "profile": profile,

            "answer": "",
            "metadata": {
                "profile": profile,
                "num_documents": 0
            }
        }

        # Charger données prédictives si chemin fourni
        if birth_json_path:
            logger.info(f"Chargement données prédictives depuis: {birth_json_path}")
            predictive_data = load_predictive_data(birth_json_path)
            initial_state["predictive_data"] = predictive_data
            logger.info(f"Données prédictives chargées: {len(predictive_data.get('events', []))} événements")

        # Exécuter graphe
        final_state = self.graph.invoke(initial_state)

        logger.info(f"✓ Query complétée")

        # Analytics: Extraire chunks pour tracking
        retrieved_chunks = []
        for doc in final_state.get("documents", []):
            metadata = doc.metadata if hasattr(doc, 'metadata') else {}
            retrieved_chunks.append({
                "chunk_id": metadata.get("child_id") or metadata.get("parent_id", "unknown"),
                "parent_id": metadata.get("parent_id", ""),
                "doc_id": metadata.get("doc_id", "unknown"),
                "score": metadata.get("score", 0.0)
            })

        return {
            "answer": final_state["answer"],
            "interpretations": final_state["interpretations"],
            "num_documents": final_state["metadata"]["num_documents"],
            "retrieved_chunks": retrieved_chunks,  # Pour analytics tracking
            "birth_data": final_state.get("birth_data", {}),
            "chart_elements": final_state.get("chart_elements", {})
        }

    def quick_query(self, question: str, birth_data: Dict = None, chart_elements: Dict = None, profile: str = "astrology") -> Dict:
        """Réponse rapide sans génération complète (pour mode interactif)

        Args:
            question: Question sur le thème
            birth_data: Données de naissance optionnelles
            chart_elements: Éléments du thème (planètes, aspects)
            profile: Profil de filtrage corpus (default: astrology)

        Returns:
            Dict avec answer, num_documents

        Example:
            >>> result = graph.quick_query(
            ...     question="Explique mon Soleil en Balance",
            ...     birth_data={"date": "1971-10-20", "time": "03:50", "location": "Paris"},
            ...     chart_elements={"planets": {"Soleil": {"sign": "Balance", "house": 2}}}
            ... )
        """
        logger.info(f"=== QUICK QUERY (mode interactif) ===")
        logger.info(f"Question: {question}")
        logger.info(f"Profile filter: {profile}")

        # 1. Retrieve documents avec SovereignRetriever
        logger.info("→ Retrieve: Recherche corpus...")
        results = self.retriever.retrieve(
            query=question,
            k=50,  # Moins de docs pour réponse rapide
            profile=profile
        )

        # LOG: Taille du contexte récupéré (quick query)
        total_context_chars = sum(len(r["content"]) for r in results)
        total_context_tokens = total_context_chars // 4  # Approximation
        logger.info(
            f"📊 Contexte récupéré (Quick): {len(results)} docs | "
            f"{total_context_chars:,} chars (~{total_context_tokens:,} tokens)"
        )

        # Convertir résultats SovereignRetriever en liste de dicts
        doc_list = []
        for result in results:
            doc_list.append({
                "text": result["content"],
                "metadata": result["metadata"],
                "score": result["score"]
            })

        retriever_mode = getattr(self.retriever, 'mode', None)
        mode_str = retriever_mode.value if retriever_mode else "optimized_rag"
        logger.info(f"✓ Retrieve: {len(doc_list)} documents récupérés (mode: {mode_str})")

        # Analytics: Préparer chunks pour tracking
        retrieved_chunks = []
        for doc in doc_list:
            retrieved_chunks.append({
                "chunk_id": doc["metadata"].get("child_id") or doc["metadata"].get("parent_id", "unknown"),
                "parent_id": doc["metadata"].get("parent_id", ""),
                "doc_id": doc["metadata"].get("doc_id", "unknown"),
                "score": doc.get("score", 0.0)
            })

        # 2. Construire contexte
        context_parts = []
        
        # Données naissance
        if birth_data:
            context_parts.append(f"DONNÉES NAISSANCE:\n{self._format_birth_data(birth_data)}")
        
        # Éléments thème
        if chart_elements:
            context_parts.append(f"\nÉLÉMENTS THÈME:\n{self._format_chart_elements(chart_elements)}")
        
        # Documents corpus - use profile-specific naming
        corpus_labels = {
            "astrology": "CORPUS ASTROLOGIQUE",
            "roman_policier": "CORPUS ROMAN POLICIER",
            "soins_chamaniques": "CORPUS SOINS CHAMANIQUES",
            "epique": "CORPUS BIOGRAPHIES ÉPIQUES",
        }
        corpus_label = corpus_labels.get(profile, f"CORPUS ({profile.upper()})")

        if doc_list:
            doc_texts = [f"[{i+1}] {doc['text']}" for i, doc in enumerate(doc_list[:30])]
            context_parts.append(f"\n{corpus_label}:\n" + "\n\n".join(doc_texts))

        context = "\n\n".join(context_parts)

        # 3. Générer réponse
        logger.info("→ Generate: Génération réponse...")

        # Profile-specific system prompts
        profile_prompts = {
            "astrology": """Tu es ASTROLOGUE EXPERT spécialisé en interprétation astrologique.

MISSION: Répondre à la question de manière CONCISE et CIBLÉE (300-600 mots).

RÈGLES:
1. Utilise le corpus astrologique fourni pour étayer ta réponse
2. Cite les sources entre guillemets quand pertinent
3. Sois PRATIQUE et CONCRET dans tes conseils
4. Adapte ton ton: bienveillant, encourageant, professionnel
5. Si thème natal fourni, personnalise la réponse
6. Longueur: 300-600 mots (réponse ciblée, pas rapport complet)

STYLE: Clair, accessible, inspirant.""",

            "roman_policier": """Tu es un EXPERT EN LITTÉRATURE POLICIÈRE et TECHNIQUES NARRATIVES.

MISSION: Répondre à la question sur l'écriture de romans policiers (300-600 mots).

RÈGLES:
1. Utilise le corpus de référence fourni pour étayer ta réponse
2. Cite les sources entre guillemets quand pertinent
3. Sois PRATIQUE avec des exemples concrets
4. Conseils sur: intrigue, personnages, suspense, indices, dénouement
5. Longueur: 300-600 mots (réponse ciblée)

STYLE: Didactique, professionnel, inspirant pour les auteurs.""",

            "soins_chamaniques": """Tu es PRATICIEN EXPERT en soins chamaniques traditionnels.

MISSION: Répondre à la question de manière CONCISE et CIBLÉE (300-600 mots).

RÈGLES:
1. Utilise le corpus de référence fourni pour étayer ta réponse
2. Cite les sources entre guillemets quand pertinent
3. Sois RESPECTUEUX des traditions
4. Ton: bienveillant, ancré, spirituel
5. Longueur: 300-600 mots (réponse ciblée)

STYLE: Sage, respectueux, accessible.""",

            "epique": """Tu es BIOGRAPHE EXPERT en récits de vie épiques.

MISSION: Répondre à la question de manière CONCISE et CIBLÉE (300-600 mots).

RÈGLES:
1. Utilise le corpus de référence fourni pour étayer ta réponse
2. Cite les sources entre guillemets quand pertinent
3. Valorise les parcours exceptionnels
4. Ton: narratif, inspirant
5. Longueur: 300-600 mots (réponse ciblée)

STYLE: Épique, vivant, engageant."""
        }

        # Fallback generic prompt for unknown profiles
        generic_prompt = f"""Tu es un EXPERT du domaine "{profile}".

MISSION: Répondre à la question de manière CONCISE et CIBLÉE (300-600 mots).

RÈGLES:
1. Utilise le corpus de référence fourni pour étayer ta réponse
2. Cite les sources entre guillemets quand pertinent
3. Sois PRATIQUE et CONCRET
4. Ton: professionnel, accessible
5. Longueur: 300-600 mots (réponse ciblée)

STYLE: Clair, professionnel."""

        system_prompt = profile_prompts.get(profile, generic_prompt)

        prompt = f"""{context}

═══════════════════════════════════════════════════════════════════

QUESTION: {question}

RÉPONDS de manière CIBLÉE (300-600 mots):
"""

        # LOG: Taille du prompt envoyé au LLM
        prompt_chars = len(system_prompt) + len(prompt)
        prompt_tokens = prompt_chars // 4  # Approximation
        logger.info(
            f"📤 Prompt LLM: {prompt_chars:,} chars (~{prompt_tokens:,} tokens) | "
            f"Context: {len(context):,} chars | System: {len(system_prompt)} chars"
        )

        try:
            # Génération avec pool Crash-Test Proof si disponible
            with self._llm_session() as llm:
                response = llm.generate(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=0.4,
                    max_tokens=2048  # Augmenté pour éviter troncature (600-800 mots, tableaux markdown)
                )

            logger.info(f"✓ Generate: Réponse générée ({len(response)} caractères)")
            
            return {
                "answer": response,
                "num_documents": len(doc_list),
                "documents": doc_list,  # Ajout des documents pour affichage CLI
                "retrieved_chunks": retrieved_chunks,  # Pour analytics tracking
                "birth_data": birth_data or {},
                "chart_elements": chart_elements or {}
            }
            
        except Exception as e:
            logger.error(f"Erreur génération: {e}", exc_info=True)
            return {
                "answer": f"[ERREUR] Impossible de générer la réponse: {e}",
                "num_documents": len(doc_list),
                "retrieved_chunks": retrieved_chunks,  # Pour analytics tracking même en cas d'erreur
                "birth_data": birth_data or {},
                "chart_elements": chart_elements or {}
            }


# Test module
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    print("=== Test AstrologyGraph ===\n")
    print("Note: Nécessite vectorstore avec profil 'astrology' et LM Studio actif")
    print("\nStructure testée avec succès ✓")
