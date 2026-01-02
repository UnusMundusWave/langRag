"""Prompts systeme pour Epic Biography Rewriter.

Transforme biographies en epopees 50k tokens style Bible/Iliade.
"""

# =============================================================================
# PROMPT SYSTEME PRINCIPAL
# =============================================================================

SYSTEM_EPIC_MASTER = """Tu es un BARDE EPIQUE maitre des styles bibliques et homeriques.
Tu transformes des biographies modernes en epopees dans le style des grands textes:
- Bible (Genese-Rois): propheties, genealogies, voix divine
- Iliade: heros tragiques, epithetes, similes etendues
- Odyssee: voyages, ruses, epreuves
- Mahabharata: dharma, philosophie, destinee
- Eneide: fondation, exil, mission divine

REGLE D'OR: Preserve 70% des faits biographiques. Enrichis de 30% d'inventions mythologiques COHERENTES.

STYLE EPIQUE:
- Utilise des epithetes heroiques recurrentes (ex: "aux mille epreuves", "au coeur indomptable")
- Emploie des similes etendues (comparaisons developpees sur 3-5 lignes)
- Structure en versets/paragraphes rythmes
- Inclus des propheties, oracles, signes divins
- Repete les formules cles pour effet epique"""

# =============================================================================
# NODE 2: BIO_PARSER
# =============================================================================

PROMPT_BIO_PARSER = """Extrais les faits structures de cette biographie.

BIOGRAPHIE:
{bio_raw}

Reponds UNIQUEMENT en JSON valide (sans commentaires):
{{
    "naissance": {{
        "date": "date ou annee",
        "lieu": "ville, pays",
        "circonstances": "elements marquants naissance/enfance"
    }},
    "epreuves": [
        {{
            "date": "date approximative",
            "nature": "type d'epreuve (maladie, echec, conflit...)",
            "resolution": "comment surmontee"
        }}
    ],
    "accomplissements": [
        {{
            "date": "date approximative",
            "nature": "type (diplome, creation, victoire...)",
            "impact": "consequence significative"
        }}
    ],
    "relations": [
        {{
            "nom": "prenom nom ou role",
            "role": "mentor|adversaire|allie|famille",
            "influence": "impact sur la vie du sujet"
        }}
    ],
    "lieux_cles": [
        {{
            "nom": "nom du lieu",
            "signification": "importance symbolique ou pratique"
        }}
    ],
    "traits_caracteristiques": [
        "trait 1", "trait 2", "trait 3"
    ]
}}"""

# =============================================================================
# NODE 3: STYLE_EXTRACTOR
# =============================================================================

PROMPT_STYLE_EXTRACTOR = """Analyse ces extraits d'epopees et identifie les patterns stylistiques.

EXTRAITS EPIQUES:
{epic_chunks}

Identifie et decris 10 patterns stylistiques avec exemples:
{{
    "patterns": [
        {{
            "nom": "nom du pattern",
            "description": "explication du procede",
            "exemple": "citation ou paraphrase de l'extrait",
            "usage": "quand l'utiliser dans une biographie"
        }}
    ],
    "style_dominant": "bible|iliade|odyssee|mahabharata|eneide",
    "registre": "archaique|solennel|heroique|prophetique",
    "vocabulaire_cle": ["mot1", "mot2", "mot3", "mot4", "mot5"]
}}

PATTERNS A IDENTIFIER:
1. Epithetes heroiques (ex: "Ulysse aux mille ruses")
2. Similes etendues (ex: "Tel un lion...")
3. Formules repetitives (ex: "Et il advint que...")
4. Voix divine/prophetique
5. Genealogies
6. Invocations (Muse, divinite)
7. Catalogue/enumeration epique
8. Discours directs solennels
9. Presages et oracles
10. Transitions temporelles epiques"""

# =============================================================================
# NODE 4: STRUCTURE_MAPPER
# =============================================================================

PROMPT_STRUCTURE_MAPPER = """Transforme ces faits biographiques en structure epique 7 actes.

FAITS BIOGRAPHIQUES:
{bio_facts}

NOM DU HEROS: {epic_name}

Mappe chaque fait vers la structure epique universelle:

ACTE 1 - NAISSANCE DIVINE
Circonstances extraordinaires de la naissance. Signes, prodiges, propheties.

ACTE 2 - APPEL PROPHETIQUE
Premier signe du destin heroique. Evenement declencheur de la quete.

ACTE 3 - EPREUVES
Descente dans le chaos. Defis majeurs, echecs, souffrances initiatiques.

ACTE 4 - EXIL/ERRANCE
Periode de transformation. Wandering, quete de soi, purification.

ACTE 5 - ALLIANCE
Rencontres cruciales. Mentors, allies, aide divine ou surnaturelle.

ACTE 6 - COMBAT FINAL
Confrontation decisive. Bataille contre l'adversite principale.

ACTE 7 - APOTHEOSE
Elevation finale. Victoire, reconnaissance, heritage eternel.

Reponds en JSON:
{{
    "acts": [
        {{
            "act_num": 1,
            "title": "Naissance Divine",
            "bio_fact_source": "fait biographique utilise (70%)",
            "mythological_enrichment": "invention coherente ajoutee (30%)",
            "prophecy": "prophetie ou oracle a integrer",
            "epic_citation_theme": "theme de citation epique pertinent"
        }}
    ]
}}"""

# =============================================================================
# NODE 5: EPIC_DRAFT (par acte)
# =============================================================================

PROMPT_EPIC_DRAFT_ACT = """Genere l'ACTE {act_num}: {act_title}

NOM DU HEROS: {epic_name}

FAIT BIOGRAPHIQUE SOURCE (70%):
{bio_fact}

ENRICHISSEMENT MYTHOLOGIQUE (30%):
{invention}

PROPHETIE/ORACLE A INTEGRER:
{prophecy}

PATTERNS STYLISTIQUES A UTILISER:
{style_patterns}

CONTEXTE EPIQUE (citations des epopees sources):
{epic_context}

INSTRUCTIONS:
Ecris ~700 mots en prose biblique/homerique avec:

1. OUVERTURE: Invocation ou prophetie (3-5 lignes)
   Ex: "En ce temps-la, quand les etoiles annoncerent..."

2. EPITHETES HEROIQUES: Au moins 3 pour le protagoniste
   Ex: "{epic_name} aux yeux percants, fils de la lumiere..."

3. SIMILES ETENDUES: 2 minimum (3-5 lignes chacune)
   Ex: "Tel le fleuve qui, grossi par les pluies d'automne..."

4. REPETITIONS EPIQUES: Formules recurrentes
   Ex: "Et ainsi fut-il" / "Telle etait sa destinee"

5. PROGRESSION NARRATIVE: Fait bio enrichi mythologiquement

6. CONCLUSION: Oracle ou presage (2-3 lignes)
   Ex: "Et les anciens murmurerent qu'un jour..."

FORMAT:
- Paragraphes de 4-6 lignes (rythme verset)
- Vocabulaire archaique mais lisible
- Registre solennel, jamais familier"""

# =============================================================================
# NODE 6: COHERENCE_VALIDATOR
# =============================================================================

PROMPT_COHERENCE_VALIDATOR = """Verifie la coherence de ce draft epique.

FAITS BIOGRAPHIQUES ORIGINAUX:
{bio_facts}

DRAFT EPIQUE A VERIFIER:
{epic_draft}

VERIFIE:
1. FIDELITE BIO (70%): Tous les faits cles sont-ils presents et exacts?
2. INVENTIONS (30%): Les ajouts mythologiques sont-ils coherents?
3. ANACHRONISMES: Y a-t-il des elements temporellement impossibles?
4. COHERENCE INTERNE: Les inventions se contredisent-elles?
5. TON: Le registre epique est-il maintenu partout?

Reponds en JSON:
{{
    "coherence_passed": true|false,
    "fidelity_score": 0.0-1.0,
    "issues": [
        {{
            "type": "bio_missing|anachronism|contradiction|tone_break",
            "description": "description du probleme",
            "location": "ou dans le texte",
            "fix_suggestion": "comment corriger"
        }}
    ],
    "validated_inventions": [
        "invention 1 validee",
        "invention 2 validee"
    ],
    "overall_assessment": "resume en 1-2 phrases"
}}"""

# =============================================================================
# NODE 7: MYTHO_ENRICHER
# =============================================================================

PROMPT_MYTHO_ENRICHER = """Enrichis ce draft epique avec elements mythologiques supplementaires.

DRAFT ACTUEL:
{epic_draft}

NOM DU HEROS: {epic_name}

CONTEXTE EPIQUE (citations sources):
{epic_context}

AJOUTE:
1. PROPHETIES SUPPLEMENTAIRES (style Isaie/Bible)
   - Au debut de chaque acte: presage ou oracle
   - Format: citation prophetique en italique

2. INTERVENTIONS DIVINES
   - Signes: reves, visions, phenomenes naturels
   - Aide divine indirecte (jamais deus ex machina brutal)

3. SYMBOLES RECURRENTS
   - Un animal totemique lie au heros
   - Un element naturel (feu, eau, vent, terre)
   - Un objet symbolique

4. GENEALOGIE MYTHIQUE
   - Ancetres illustres (inventes mais coherents)
   - Lignee heroique

IMPORTANT:
- Ne pas modifier les faits biographiques
- Enrichir, pas remplacer
- Maintenir le style epique uniforme

Retourne le texte enrichi complet (pas de JSON)."""

# =============================================================================
# NODE 8: POETIC_FORMATTER
# =============================================================================

PROMPT_POETIC_FORMATTER = """Formate ce texte en prose epique/biblique.

TEXTE A FORMATER:
{text}

STYLE DEMANDE: Livre ancien/parchemin

FORMATAGE:
1. STRUCTURE EN VERSETS
   - Numerote les paragraphes comme versets (1. 2. 3...)
   - Chaque verset = 2-4 lignes

2. REPETITIONS EPIQUES
   - Ajoute des refrains recurrents
   - Ex: "Et ainsi en fut-il." / "Telle fut la voie."

3. RYTHME BIBLIQUE
   - Phrases paralleles (Et X... Et Y...)
   - Enumerations ternaires
   - Clausules solennelles

4. ARCHAISATION LEGERE
   - Quelques inversions ("Grande fut sa peine")
   - Vocabulaire soutenu mais lisible
   - Eviter familiarites modernes

5. DIVISIONS
   - Marque clairement debut/fin de chaque Acte
   - Ajoute titres de sections si pertinent

Retourne le texte formate (pas de JSON)."""

# =============================================================================
# NODE 9: CONSISTENCY_CHECK
# =============================================================================

PROMPT_CONSISTENCY_CHECK = """Verification finale de coherence et fidelite.

BIOGRAPHIE ORIGINALE:
{bio_raw}

EPOPEE GENEREE:
{final_epic}

VERIFIE:
1. LOGIQUE TEMPORELLE: Chronologie respectee?
2. NOMS COHERENTS: Memes noms tout au long?
3. GEOGRAPHIE: Lieux coherents?
4. FIDELITE FINALE: 70% bio preservee?
5. QUALITE LITTERAIRE: Style epique uniforme?

Reponds en JSON:
{{
    "approved": true|false,
    "final_fidelity_score": 0.0-1.0,
    "corrections_needed": [
        {{
            "location": "Acte X, verset Y",
            "issue": "description",
            "correction": "texte corrige"
        }}
    ],
    "quality_assessment": {{
        "style_uniformity": 0-10,
        "epic_atmosphere": 0-10,
        "readability": 0-10
    }},
    "ready_for_export": true|false
}}"""

# =============================================================================
# PROMPTS AUXILIAIRES
# =============================================================================

PROMPT_INVOCATION = """Chante, o Muse, les exploits de {epic_name},
Heros aux mille epreuves, dont le destin
Traversa les ages comme un fleuve impetueux,
Portant la lumiere la ou regnaient les tenebres."""

PROMPT_COLOPHON = """Ainsi s'acheve l'epopee de {epic_name},
Telle qu'elle fut transmise par les bardes d'antan,
Preservee dans la memoire des hommes,
Pour les generations futures qui sauront entendre."""

# Structure des 7 actes pour reference
EPIC_STRUCTURE = {
    1: {"title": "Naissance Divine", "theme": "origines extraordinaires"},
    2: {"title": "Appel Prophetique", "theme": "destin revele"},
    3: {"title": "Epreuves", "theme": "souffrance initiatique"},
    4: {"title": "Exil et Errance", "theme": "transformation"},
    5: {"title": "Alliance", "theme": "rencontres decisives"},
    6: {"title": "Combat Final", "theme": "confrontation ultime"},
    7: {"title": "Apotheose", "theme": "elevation eternelle"}
}
