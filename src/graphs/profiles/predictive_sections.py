"""
Fonctions de génération pour sections prédictives (9a, 9b, 10a, 10b).

Architecture:
- Section 9a: Dates passées - Enfance + Jeune Adulte (max 15 dates)
- Section 9b: Dates passées - Maturité (max 15 dates)
- Section 10a: Horizon Proche (0-3 ans) - Météo Évolutive (Coach stratégique)
- Section 10b: Grands Cycles d'Évolution (3-20+ ans) - Sage/Mentor philosophique
"""
import logging
from typing import Dict
from src.core.generation_validator import generate_with_retry, GenerationFailedError
from src.graphs.profiles.predictive_filters import (
    filter_priority_1,
    filter_priority_2,
    filter_priority_3,
    filter_mars_triggers,
    deduplicate_events,
    format_events_list,
    select_top_events
)
from src.graphs.profiles.predictive_prompts import SYSTEM_PROMPT_PREDICTIVE_PAST, SYSTEM_PROMPT_PREDICTIVE_FUTURE

logger = logging.getLogger(__name__)


def calculate_current_age_from_state(state) -> float:
    """Helper pour calculer l'âge depuis l'état"""
    from datetime import datetime

    birth_data = state.get("birth_data", {})
    birth_date = birth_data.get("date")

    if birth_date:
        try:
            birth = datetime.strptime(birth_date, "%Y-%m-%d")
            today = datetime.now()
            age_years = today.year - birth.year
            if (today.month, today.day) < (birth.month, birth.day):
                age_years -= 1

            last_birthday = datetime(today.year, birth.month, birth.day)
            if last_birthday > today:
                last_birthday = datetime(today.year - 1, birth.month, birth.day)

            days_since_birthday = (today - last_birthday).days
            fraction = days_since_birthday / 365.25

            return round(age_years + fraction, 1)
        except:
            context = birth_data.get("context", {})
            return context.get("age_actuel", 0)
    else:
        context = birth_data.get("context", {})
        return context.get("age_actuel", 0)


def generate_section_9a_dates_passees_partie1(llm_client, state, format_birth_data_func):
    """Section 9a: Dates passées - Enfance + Jeune Adulte (0-35 ans, max 15 dates)"""
    logger.info("→ Générer Section 9a: Dates passées Partie 1 (Enfance + Jeune Adulte)...")

    # Récupérer données
    predictive_data = state.get("predictive_data", {})
    events = predictive_data.get("events", [])

    if not events:
        logger.warning("Aucune donnée prédictive pour Section 9a")
        state["section_9a"] = "[INFO] Section 9a non générée: données absentes."
        return state

    # Calcul âge
    current_age = calculate_current_age_from_state(state)
    if current_age == 0:
        logger.warning("Âge inconnu, Section 9a ignorée")
        state["section_9a"] = "[INFO] Section 9a non générée: âge inconnu."
        return state

    birth_data = state.get("birth_data", {})
    birth_date = birth_data.get("date", "?")

    # Filtrer passé 0-35 ans
    past_events = [e for e in events if 0 <= e.get("age", 0) <= min(35, current_age)]

    if not past_events:
        state["section_9a"] = "[INFO] Section 9a non générée: aucun événement."
        return state

    # Appliquer filtres priorité
    priority1 = filter_priority_1(past_events)
    priority2 = filter_priority_2(past_events)
    priority3 = filter_priority_3(past_events)

    major_events = priority1 + priority2 + priority3
    major_events = deduplicate_events(major_events)

    # Sélectionner top 15
    top_events = select_top_events(major_events, max_count=15)

    # Déclencheurs Mars
    mars_declencheurs = filter_mars_triggers(past_events, top_events, window_days=180)
    mars_declencheurs = select_top_events(mars_declencheurs, max_count=5)

    # Séparer par période
    enfance = [e for e in top_events if 0 <= e.get("age", 0) <= 21]
    jeune_adulte = [e for e in top_events if 22 <= e.get("age", 0) <= 35]

    system_prompt = SYSTEM_PROMPT_PREDICTIVE_PAST

    prompt = f"""DONNÉES NAISSANCE:
{format_birth_data_func(birth_data)}

CONTEXTE: Âge actuel {current_age:.1f} ans

═══════════════════════════════════════════════════════════════════

ÉVÉNEMENTS PASSÉS - PARTIE 1 (ENFANCE + JEUNE ADULTE):

## ENFANCE & FORMATION (0-21 ans) - {len(enfance)} événements majeurs
{format_events_list(enfance, detailed=True)}

## JEUNE ADULTE (22-35 ans) - {len(jeune_adulte)} événements majeurs
{format_events_list(jeune_adulte, detailed=True)}

## DÉCLENCHEURS MARS (Dates précises d'activation)
{format_events_list(mars_declencheurs, detailed=False)}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 9a (FORMAT MARKDOWN STRICT):

# 9. DATES MAJEURES PASSÉES - Partie 1: Enfance & Jeune Adulte ({birth_date[:4]} → 1995)

## Introduction
[Contextualiser l'analyse rétrospective pour ces périodes fondatrices]

## 9.1 Enfance & Formation (0-21 ans)
[Pour CHAQUE événement (max {len(enfance)}):
- **Date exacte** + âge précis
- **Transit** avec explication aspect détaillée
- **Impact probable** sur développement psychologique
- **Contexte** selon âge (petite enfance, adolescence)]

## 9.2 Jeune Adulte (22-35 ans)
[Pour CHAQUE événement (max {len(jeune_adulte)}):
- **Date exacte** + âge précis
- **Transit** avec explication aspect détaillée
- **Impact probable** sur construction identité/carrière
- **Décisions majeures** probables (études, premier emploi, relation)]

## 9.3 Synthèse Partie 1
[Identifier les 3-5 dates LES PLUS déterminantes de cette période:
1. [Date] - [Transit] - [Pourquoi déterminant] - [Leçon apprise]
...]

═══════════════════════════════════════════════════════════════════

LONGUEUR: 1000-1300 mots
FOCUS: Détails aspects + impact développement personnel
VOCABULAIRE: 100% français, termes astrologiques précis
"""

    try:
        response = generate_with_retry(
            llm_client=llm_client,
            prompt=prompt,
            system_prompt=system_prompt,
            expected_length=3000,  # ~1000 mots
            section_name="Section 9a",
            temperature=0.35,
            max_tokens=4096,
            max_retries=3
        )

        state["section_9a"] = response
        logger.info(f"✓ Section 9a générée ({len(response)} caractères)")

    except GenerationFailedError as e:
        logger.error(f"ERREUR: {e}")
        state["section_9a"] = "[ERREUR] Section 9a échec après 3 tentatives."
        state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

    return state


def generate_section_9b_dates_passees_partie2(llm_client, state, format_birth_data_func):
    """Section 9b: Dates passées - Maturité (36-actuel, max 15 dates)"""
    logger.info("→ Générer Section 9b: Dates passées Partie 2 (Maturité)...")

    # Récupérer données
    predictive_data = state.get("predictive_data", {})
    events = predictive_data.get("events", [])

    if not events:
        state["section_9b"] = "[INFO] Section 9b non générée: données absentes."
        return state

    # Calcul âge
    current_age = calculate_current_age_from_state(state)
    if current_age <= 35:
        state["section_9b"] = "[INFO] Section 9b non générée: âge < 36 ans."
        return state

    birth_data = state.get("birth_data", {})
    birth_date = birth_data.get("date", "?")

    # Filtrer passé 36-actuel
    past_events = [e for e in events if 36 <= e.get("age", 0) <= current_age]

    if not past_events:
        state["section_9b"] = "[INFO] Section 9b non générée: aucun événement."
        return state

    # Appliquer filtres
    priority1 = filter_priority_1(past_events)
    priority2 = filter_priority_2(past_events)
    priority3 = filter_priority_3(past_events)

    major_events = priority1 + priority2 + priority3
    major_events = deduplicate_events(major_events)

    # Top 15
    top_events = select_top_events(major_events, max_count=15)
    mars_declencheurs = filter_mars_triggers(past_events, top_events, window_days=180)
    mars_declencheurs = select_top_events(mars_declencheurs, max_count=5)

    system_prompt = SYSTEM_PROMPT_PREDICTIVE_PAST

    prompt = f"""DONNÉES NAISSANCE:
{format_birth_data_func(birth_data)}

CONTEXTE: Âge actuel {current_age:.1f} ans

═══════════════════════════════════════════════════════════════════

ÉVÉNEMENTS PASSÉS - PARTIE 2 (MATURITÉ):

## MATURITÉ (36-{current_age:.0f} ans) - {len(top_events)} événements majeurs
{format_events_list(top_events, detailed=True)}

## DÉCLENCHEURS MARS (Dates précises)
{format_events_list(mars_declencheurs, detailed=False)}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 9b (FORMAT MARKDOWN STRICT):

# 9. DATES MAJEURES PASSÉES - Partie 2: Maturité (1995 → 2025)

## 9.4 Maturité & Accomplissements (36-{current_age:.0f} ans)
[Pour CHAQUE événement (max {len(top_events)}):
- **Date exacte** + âge précis
- **Transit** avec explication aspect détaillée
- **Impact** sur accomplissements professionnels/personnels
- **Transformations** majeures (crises, réussites, évolutions)]

## 9.5 Synthèse Partie 2
[Identifier les 3-5 dates LES PLUS déterminantes de la maturité:
1. [Date] - [Transit] - [Impact durable] - [Sagesse acquise]
...]

## 9.6 Synthèse Générale Passé
[Vue d'ensemble 0-{current_age:.0f} ans:
- Patterns récurrents identifiés
- Cycles majeurs vécus
- Forces développées à travers épreuves]

═══════════════════════════════════════════════════════════════════

LONGUEUR: 1000-1300 mots
VOCABULAIRE: 100% français
"""

    try:
        response = generate_with_retry(
            llm_client=llm_client,
            prompt=prompt,
            system_prompt=system_prompt,
            expected_length=3000,
            section_name="Section 9b",
            temperature=0.35,
            max_tokens=4096,
            max_retries=3
        )

        state["section_9b"] = response
        logger.info(f"✓ Section 9b générée ({len(response)} caractères)")

    except GenerationFailedError as e:
        logger.error(f"ERREUR: {e}")
        state["section_9b"] = "[ERREUR] Section 9b échec après 3 tentatives."
        state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

    return state


def generate_section_10a_dates_futures_partie1(llm_client, state, format_birth_data_func):
    """Section 10a: Horizon Proche (0-3 ans) - Météo Évolutive

    Approche TACTIQUE: Coach stratégique qui répond à "À quoi dois-je faire attention maintenant?"
    Métaphore de la météo: Jupiter = soleil/chance, Saturne = nuages/efforts
    """
    logger.info("→ Générer Section 10a: Horizon Proche (Météo Évolutive 0-3 ans)...")

    # Récupérer données
    predictive_data = state.get("predictive_data", {})
    events = predictive_data.get("events", [])

    if not events:
        state["section_10a"] = "[INFO] Section 10a non générée: données absentes."
        return state

    # Calcul âge
    current_age = calculate_current_age_from_state(state)
    if current_age == 0:
        state["section_10a"] = "[INFO] Section 10a non générée: âge inconnu."
        return state

    birth_data = state.get("birth_data", {})

    # Filtrer futur 0-3 ans (horizon proche)
    future_events = [e for e in events if current_age < e.get("age", 0) <= current_age + 3]

    if not future_events:
        state["section_10a"] = "[INFO] Section 10a non générée: aucun événement."
        return state

    # Filtres prioritaires
    priority1 = filter_priority_1(future_events)
    priority2 = filter_priority_2(future_events)
    priority3 = filter_priority_3(future_events)

    major_events = priority1 + priority2 + priority3
    major_events = deduplicate_events(major_events)

    # Top 12 événements pour 3 ans
    top_events = select_top_events(major_events, max_count=12)

    # Séparer transits Jupiter et Saturne
    jupiter_transits = [e for e in top_events if "Jupiter" in e.get("planet", "")]
    saturne_transits = [e for e in top_events if "Saturne" in e.get("planet", "")]
    autres_transits = [e for e in top_events if "Jupiter" not in e.get("planet", "") and "Saturne" not in e.get("planet", "")]

    # Éclipses et Mars (déclencheurs)
    eclipses = [e for e in future_events if "eclipse" in e.get("type", "").lower() or "éclipse" in e.get("description", "").lower()]
    mars_declencheurs = filter_mars_triggers(future_events, top_events, window_days=180)
    mars_declencheurs = select_top_events(mars_declencheurs, max_count=4)

    # System prompt COACH STRATÉGIQUE
    system_prompt = """Tu es un COACH STRATÉGIQUE ASTROLOGIQUE.

RÔLE: Aider le client à naviguer les 3 prochaines années avec clarté et préparation.

APPROCHE "MÉTÉO ÉVOLUTIVE":
- Jupiter = Le soleil qui brille (chance, expansion, opportunités à saisir)
- Saturne = Les nuages/froid (efforts requis, structure à bâtir, patience nécessaire)
- Éclipses/Mars = Les orages (moments d'activation intense, tournants)

STYLE:
- Tactique et actionnable (pas de listes sèches de dates)
- Groupe les transits par THÉMATIQUES (pas chronologiquement)
- Utilise des métaphores météo pour rendre accessible
- Termine par un "Focus 12 Mois" avec 3-4 périodes clés

VOLUME: 1000-1200 mots
VOCABULAIRE: 100% français, ton dynamique et constructif"""

    prompt = f"""DONNÉES NAISSANCE:
{format_birth_data_func(birth_data)}

CONTEXTE: Âge actuel {current_age:.1f} ans

═══════════════════════════════════════════════════════════════════

TRANSITS HORIZON PROCHE (0-3 ANS):

## JUPITER (Les Portes Ouvertes) - {len(jupiter_transits)} transits
{format_events_list(jupiter_transits, detailed=True)}

## SATURNE (Les Travaux en Cours) - {len(saturne_transits)} transits
{format_events_list(saturne_transits, detailed=True)}

## AUTRES TRANSITS MAJEURS - {len(autres_transits)} événements
{format_events_list(autres_transits, detailed=True)}

## ÉCLIPSES (Tournants) - {len(eclipses)} événements
{format_events_list(eclipses, detailed=False)}

## DÉCLENCHEURS MARS (Périodes d'activation)
{format_events_list(mars_declencheurs, detailed=False)}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 10a (FORMAT MARKDOWN):

# 10. HORIZON PROCHE : MÉTÉO ÉVOLUTIVE (0-3 ans)

## Introduction : La Météo Actuelle (~150 mots)
[Résume l'ambiance générale des 3 prochaines années.
Est-on dans une phase de construction (Terre), de changement rapide (Air/Feu) ou d'introspection (Eau)?
Quelle est la "température" générale?]

## I. Les Travaux en Cours : L'Influence de Saturne (~300 mots)
[Concept: Saturne montre OÙ il faut faire des efforts.
- Dans quelle Maison transite Saturne actuellement?
- Quels domaines demandent patience et structure?
- Exemple: "Saturne traverse votre Maison 2: Les prochaines années exigent une restructuration financière..."
- Ce n'est PAS du malheur, c'est de la CONSTRUCTION.]

## II. Les Portes Ouvertes : L'Influence de Jupiter (~300 mots)
[Concept: Où est la chance? Où faut-il OSER?
- Transit de Jupiter en Maison + aspects majeurs
- Les secteurs où l'expansion est favorisée
- Opportunités concrètes à saisir
- Attention aux excès (trop de confiance, dispersion)]

## III. Focus Temporel : Les 12 Prochains Mois (~400 mots)
[Ne pas lister tous les jours, mais identifier 3-4 "Périodes Clés" activées par Mars ou Éclipses]

### Période 1: [Mois - Mois]
**Climat:** [Métaphore météo]
**Transit actif:** [Planète + aspect]
**Action recommandée:** [Conseil concret]

### Période 2: [Mois - Mois]
[Idem...]

### Période 3: [Mois - Mois]
[Idem...]

### Période 4: [Si pertinent]
[Idem...]

## Synthèse : Votre Feuille de Route (~100 mots)
[3 conseils stratégiques pour naviguer ces 3 ans:
1. [Conseil lié à Saturne]
2. [Conseil lié à Jupiter]
3. [Conseil lié aux périodes clés]]

═══════════════════════════════════════════════════════════════════

IMPÉRATIFS:
- Métaphore MÉTÉO obligatoire
- CHAQUE section = conseils ACTIONNABLES
- Focus sur le POURQUOI, pas juste les dates
"""

    try:
        response = generate_with_retry(
            llm_client=llm_client,
            prompt=prompt,
            system_prompt=system_prompt,
            expected_length=3600,
            section_name="Section 10a",
            temperature=0.4,
            max_tokens=5000,
            max_retries=3
        )

        state["section_10a"] = response
        logger.info(f"✓ Section 10a générée ({len(response)} caractères)")

    except GenerationFailedError as e:
        logger.error(f"ERREUR: {e}")
        state["section_10a"] = "[ERREUR] Section 10a échec."
        state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

    return state


def generate_section_10b_dates_futures_partie2(llm_client, state, format_birth_data_func):
    """Section 10b: Les Grands Cycles d'Évolution (3-20+ ans)

    Approche STRATÉGIQUE et PHILOSOPHIQUE: Sage/Mentor qui parle des toiles de fond.
    Focus: Pluton, Neptune, Uranus (7-20 ans par maison), Retours Saturne, Lune Progressée
    """
    logger.info("→ Générer Section 10b: Les Grands Cycles d'Évolution (3-20+ ans)...")

    # Récupérer données
    predictive_data = state.get("predictive_data", {})
    events = predictive_data.get("events", [])

    if not events:
        state["section_10b"] = "[INFO] Section 10b non générée: données absentes."
        return state

    # Calcul âge
    current_age = calculate_current_age_from_state(state)
    if current_age == 0:
        state["section_10b"] = "[INFO] Section 10b non générée: âge inconnu."
        return state

    birth_data = state.get("birth_data", {})

    # Filtrer futur 3-120 ans (les grands cycles)
    future_events = [e for e in events if current_age + 3 < e.get("age", 0) <= 120]

    if not future_events:
        state["section_10b"] = "[INFO] Section 10b non générée: aucun événement."
        return state

    # Séparer les transits lents (les "Ères")
    slow_planets = ["Pluton", "Neptune", "Uranus"]
    transits_lents = [e for e in future_events if any(p in e.get("planet", "") for p in slow_planets)]
    transits_lents = select_top_events(transits_lents, max_count=10)

    # Identifier les "Crises de Croissance" selon l'âge
    crises_croissance = []
    # Retour de Saturne (~29-30 ans)
    if current_age < 29:
        saturne_29 = [e for e in future_events if 28 <= e.get("age", 0) <= 31 and "Saturne" in e.get("planet", "")]
        crises_croissance.extend(saturne_29[:2])
    # Opposition Uranus (~40-42 ans)
    if current_age < 42:
        uranus_42 = [e for e in future_events if 40 <= e.get("age", 0) <= 44 and "Uranus" in e.get("planet", "")]
        crises_croissance.extend(uranus_42[:2])
    # Retour de Chiron (~50 ans)
    if current_age < 50:
        chiron_50 = [e for e in future_events if 49 <= e.get("age", 0) <= 52 and "Chiron" in e.get("planet", "")]
        crises_croissance.extend(chiron_50[:2])
    # 2ème Retour de Saturne (~58-60 ans)
    if current_age < 58:
        saturne_58 = [e for e in future_events if 57 <= e.get("age", 0) <= 61 and "Saturne" in e.get("planet", "")]
        crises_croissance.extend(saturne_58[:2])

    # Déterminer quelle crise est la plus proche
    crise_proche = ""
    if current_age < 29:
        crise_proche = "Retour de Saturne (~29 ans): Devenir pleinement adulte"
    elif current_age < 42:
        crise_proche = "Opposition Uranus / Carré Neptune (~40-42 ans): La crise de milieu de vie"
    elif current_age < 50:
        crise_proche = "Retour de Chiron (~50 ans): La guérison et la transmission"
    elif current_age < 60:
        crise_proche = "2ème Retour de Saturne (~58-60 ans): La sagesse et le bilan"
    else:
        crise_proche = "Phase de sagesse: Transmission et accomplissement"

    # System prompt SAGE / MENTOR
    system_prompt = """Tu es un SAGE / MENTOR ASTROLOGIQUE.

RÔLE: Offrir une perspective philosophique et stratégique sur les grands cycles de vie.

APPROCHE "CYCLES DE VIE":
- Pluton/Neptune/Uranus = Les "ÈRES" de vie (7-20 ans dans une maison, transformations profondes)
- Retours de Saturne = Les "CRISES DE CROISSANCE" (29, 58 ans = passages initiatiques)
- Lune Progressée = L'"HORLOGE INTÉRIEURE" (cycle de 30 ans, phases émotionnelles)

PRINCIPES:
1. Ces transits sont des TOILES DE FOND, pas des événements ponctuels
2. Identifie le "CHAPITRE DE VIE" actuel (basé sur Pluton ou Neptune en Maison)
3. Les crises sont des OPPORTUNITÉS de croissance, pas des catastrophes
4. La Lune Progressée explique pourquoi parfois on se sent "fatigué" malgré de bons transits

STYLE:
- Philosophique et inspirant (pas de fatalisme)
- Vision à long terme de la trajectoire d'âme
- Sagesse transmissible

VOLUME: 900-1100 mots
VOCABULAIRE: 100% français, ton sage et bienveillant"""

    prompt = f"""DONNÉES NAISSANCE:
{format_birth_data_func(birth_data)}

CONTEXTE:
- Âge actuel: {current_age:.1f} ans
- Prochaine crise de croissance: {crise_proche}

═══════════════════════════════════════════════════════════════════

TRANSITS DES PLANÈTES LENTES (Les "Ères"):

## PLUTON / NEPTUNE / URANUS - {len(transits_lents)} transits majeurs
{format_events_list(transits_lents, detailed=True)}

## CRISES DE CROISSANCE IDENTIFIÉES - {len(crises_croissance)} passages
{format_events_list(crises_croissance, detailed=True)}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 10b (FORMAT MARKDOWN):

# 10. LES GRANDS CYCLES D'ÉVOLUTION (Long terme)

## Introduction : Les Chapitres de Votre Vie (~100 mots)
[Expliquer que les planètes lentes définissent des "chapitres" de 7-20 ans.
Quel chapitre est en cours? Quel chapitre s'ouvre bientôt?]

## I. Les Grandes Ères de Transformation (~400 mots)
[Analyse des transits de Pluton, Neptune, Uranus]

### Le Transit Majeur Actuel/À Venir
[Identifier le transit lent le plus significatif.
Ex: "Avec Pluton entrant dans votre Maison 10 pour les 15 prochaines années,
vous entamez une métamorphose totale de votre carrière et image publique."]

### Les Thèmes de Transformation
- **Domaine principal touché:** [Maison]
- **Nature du processus:** [Pluton = mort/renaissance, Neptune = dissolution/spiritualité, Uranus = révolution/liberté]
- **Ce qui doit changer:** [Ancien schéma à lâcher]
- **Ce qui émerge:** [Nouvelle version de soi]

## II. Les Crises de Croissance Biologiques (~300 mots)
[Focus sur la crise la plus proche de l'âge actuel]

### {crise_proche}
[Développer cette crise spécifique:
- Quand exactement (dates)?
- Pourquoi c'est un PASSAGE, pas un problème
- Les défis typiques de cette période
- Les cadeaux/sagesse qui en découlent
- Conseils pour la traverser avec grâce]

### Les Autres Passages à Venir
[Mentionner brièvement les crises suivantes sans détailler]

## III. L'Horloge Émotionnelle : La Lune Progressée (~200 mots)
[Le "Secret Sauce" des astrologues]

### Votre Phase Actuelle
[Déterminer approximativement la phase de la Lune Progressée:
- Nouvelle Lune Progressée (0-7 ans du cycle): Nouveau départ de 30 ans, semailles
- Premier Quartier (7-15 ans): Action, défis, construction
- Pleine Lune Progressée (15-22 ans): Apogée, récolte, illumination
- Dernier Quartier (22-30 ans): Tri, lâcher-prise, préparation au renouveau
- Phase Balsamique (fin de cycle): Fatigue possible, introspection, fin de chapitre]

### Ce que cela signifie pour vous
[Expliquer pourquoi parfois on se sent "en décalage" malgré de bons transits extérieurs]

## Synthèse : La Courbe d'Évolution Vers la Sagesse (~100 mots)
[Vision globale de la trajectoire d'âme:
- Le fil conducteur des prochaines décennies
- L'invitation centrale de cette incarnation
- Un conseil ultime pour naviguer le long terme avec sérénité]

═══════════════════════════════════════════════════════════════════

IMPÉRATIFS:
- Ton PHILOSOPHIQUE et INSPIRANT
- Les crises = OPPORTUNITÉS, jamais des catastrophes
- Mentionner la Lune Progressée (différenciateur)
- Conclure sur la SAGESSE, pas sur les peurs
"""

    try:
        response = generate_with_retry(
            llm_client=llm_client,
            prompt=prompt,
            system_prompt=system_prompt,
            expected_length=3300,
            section_name="Section 10b",
            temperature=0.45,
            max_tokens=5000,
            max_retries=3
        )

        state["section_10b"] = response
        logger.info(f"✓ Section 10b générée ({len(response)} caractères)")

    except GenerationFailedError as e:
        logger.error(f"ERREUR: {e}")
        state["section_10b"] = "[ERREUR] Section 10b échec."
        state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

    return state
