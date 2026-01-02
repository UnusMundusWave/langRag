"""Fonctions de génération par section pour AstrologyGraph

À intégrer dans astrology_graph.py pour remplacer _generate_analysis()
"""

def _generate_section_1_vue_ensemble(self, state):
    """Section 1: Vue d'ensemble & dominantes"""
    logger.info("→ Generate Section 1: Vue d'ensemble...")

    birth_data = state.get("birth_data", {})
    chart_elements = state.get("chart_elements", {})
    interpretations = state.get("interpretations", {})

    # Formater données
    chart_text = self._format_chart_elements(chart_elements)
    interp_text = self._format_interpretations(interpretations)

    system_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en ANALYSE STRUCTURELLE.

MISSION: Générer Section 1 (VUE D'ENSEMBLE & DOMINANTES) uniquement.

RÈGLES:
1. Calcule précisément les répartitions (éléments, modalités, hémisphères)
2. Identifie configurations majeures (stelliums, grand trigone, T-carré, etc.)
3. Analyse dignités planétaires (domicile, exaltation, exil, chute)
4. Sois CONCRET: pourcentages exacts, exemples pratiques
5. Longueur: 800-1200 mots

STYLE: Professionnel, structuré, factuel."""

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

═══════════════════════════════════════════════════════════════════"""

    response = self.llm_client.generate(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=0.3,
        max_tokens=4096
    )

    state["section_1"] = response
    logger.info(f"✓ Section 1 générée ({len(response)} caractères)")
    return state


def _generate_section_2_configurations(self, state):
    """Section 2: Configurations majeures"""
    logger.info("→ Generate Section 2: Configurations majeures...")

    chart_elements = state.get("chart_elements", {})
    enriched = state.get("enriched_metadata", {})

    system_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en ASPECTS MAJEURS.

MISSION: Générer Section 2 (CONFIGURATIONS MAJEURES) uniquement.

RÈGLES:
1. Priorise aspects EXACTS (orbe < 1°) → configurations structurantes
2. Analyse planètes rétrogrades → dimension karmique
3. Différencie aspects appliquants vs séparants si disponible
4. Cite corpus entre guillemets quand disponible
5. Longueur: 800-1200 mots

STYLE: Professionnel, focalisé sur les configurations les plus puissantes."""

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

═══════════════════════════════════════════════════════════════════"""

    response = self.llm_client.generate(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=0.3,
        max_tokens=4096
    )

    state["section_2"] = response
    logger.info(f"✓ Section 2 générée ({len(response)} caractères)")
    return state


def _generate_section_3_planetes_personnelles(self, state):
    """Section 3: Planètes personnelles"""
    logger.info("→ Generate Section 3: Planètes personnelles...")

    chart_elements = state.get("chart_elements", {})
    interpretations = state.get("interpretations", {})

    system_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en PLANÈTES PERSONNELLES.

MISSION: Générer Section 3 (PLANÈTES PERSONNELLES) uniquement.

RÈGLES:
1. Analyse Soleil, Lune, Mercure, Vénus, Mars EN DÉTAIL
2. Pour chaque: signe, maison, aspects majeurs, signification concrète
3. Cite corpus entre guillemets
4. Explique comment ça se manifeste au quotidien
5. Longueur: 1000-1500 mots

STYLE: Pratique, concret, exemples de vie quotidienne."""

    planets = chart_elements.get("planets", {})
    personal = ["Soleil", "Lune", "Mercure", "Vénus", "Mars"]

    planets_text = ""
    for p in personal:
        if p in planets:
            data = planets[p]
            retro = " ℞" if data.get("retrograde") else ""
            planets_text += f"  - {p}: {data.get('sign', '?')} (Maison {data.get('house', '?')}){retro}\n"

    prompt = f"""PLANÈTES PERSONNELLES:
{planets_text}

INTERPRÉTATIONS CORPUS:
{interpretations}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 3 (FORMAT MARKDOWN):

# 3. PLANÈTES PERSONNELLES (Identité Consciente)

## 3.1 Soleil - Essence & Volonté
[Signe, maison, aspects, signification concrète, comment rayonner]

## 3.2 Lune - Émotions & Besoins
[Signe, maison, aspects, besoins émotionnels, sécurité]

## 3.3 Mercure - Mental & Communication
[Signe, maison, aspects, style de pensée, communication]

## 3.4 Vénus - Amour & Valeurs
[Signe, maison, aspects, style relationnel, ce qu'on valorise]

## 3.5 Mars - Action & Désir
[Signe, maison, aspects, style d'action, gestion de la colère]

═══════════════════════════════════════════════════════════════════"""

    response = self.llm_client.generate(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=0.35,
        max_tokens=4096
    )

    state["section_3"] = response
    logger.info(f"✓ Section 3 générée ({len(response)} caractères)")
    return state


def _generate_section_4_planetes_transpersonnelles(self, state):
    """Section 4: Planètes transpersonnelles"""
    logger.info("→ Generate Section 4: Planètes transpersonnelles...")

    chart_elements = state.get("chart_elements", {})
    interpretations = state.get("interpretations", {})

    system_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en PLANÈTES TRANSPERSONNELLES.

MISSION: Générer Section 4 (PLANÈTES TRANSPERSONNELLES) uniquement.

RÈGLES:
1. Analyse Jupiter, Saturne, Uranus, Neptune, Pluton EN DÉTAIL
2. Focus sur croissance, structure, transformation
3. Cite corpus entre guillemets
4. Explique l'évolution sur le long terme
5. Longueur: 1000-1500 mots

STYLE: Profond, évolutif, transformationnel."""

    planets = chart_elements.get("planets", {})
    transpersonal = ["Jupiter", "Saturne", "Uranus", "Neptune", "Pluton"]

    planets_text = ""
    for p in transpersonal:
        if p in planets:
            data = planets[p]
            retro = " ℞" if data.get("retrograde") else ""
            planets_text += f"  - {p}: {data.get('sign', '?')} (Maison {data.get('house', '?')}){retro}\n"

    prompt = f"""PLANÈTES TRANSPERSONNELLES:
{planets_text}

INTERPRÉTATIONS CORPUS:
{interpretations}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 4 (FORMAT MARKDOWN):

# 4. PLANÈTES TRANSPERSONNELLES (Évolution & Transformation)

## 4.1 Jupiter - Expansion & Abondance
[Signe, maison, aspects, domaines de croissance, opportunités]

## 4.2 Saturne - Structure & Discipline
[Signe, maison, aspects, leçons de vie, responsabilités]

## 4.3 Uranus - Changement & Innovation
[Signe, maison, aspects, domaines de révolution personnelle]

## 4.4 Neptune - Spiritualité & Dissolution
[Signe, maison, aspects, idéaux, sensibilité psychique]

## 4.5 Pluton - Transformation & Pouvoir
[Signe, maison, aspects, zones de métamorphose profonde]

═══════════════════════════════════════════════════════════════════"""

    response = self.llm_client.generate(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=0.35,
        max_tokens=4096
    )

    state["section_4"] = response
    logger.info(f"✓ Section 4 générée ({len(response)} caractères)")
    return state


def _generate_section_5_dynamiques_relationnelles(self, state):
    """Section 5: Dynamiques relationnelles (aspects détaillés)"""
    logger.info("→ Generate Section 5: Dynamiques relationnelles...")

    chart_elements = state.get("chart_elements", {})
    interpretations = state.get("interpretations", {})

    system_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en ASPECTS & DYNAMIQUES.

MISSION: Générer Section 5 (DYNAMIQUES RELATIONNELLES) uniquement.

RÈGLES:
1. Analyse TOUS les aspects listés
2. Groupe par type: conjonctions, oppositions, carrés, trigones, sextiles
3. Pour chaque: planètes, orbe exact, nature (harmonieux/tendu), signification
4. Cite corpus entre guillemets
5. Longueur: 1200-1800 mots

STYLE: Analytique, précis sur les orbes, pratique."""

    aspects = chart_elements.get("aspects", [])
    aspects_text = "\n".join([
        f"  - {a['planet1']} {a['aspect_type']} {a['planet2']} (orbe {a['orb']:.2f}°)"
        for a in aspects
    ])

    prompt = f"""ASPECTS COMPLETS:
{aspects_text}

INTERPRÉTATIONS CORPUS:
{interpretations}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 5 (FORMAT MARKDOWN):

# 5. DYNAMIQUES RELATIONNELLES (Aspects Détaillés)

## 5.1 Conjonctions (Fusion d'énergies)
[Liste et analyse chaque conjonction avec orbe]

## 5.2 Oppositions (Polarités à équilibrer)
[Liste et analyse chaque opposition avec orbe]

## 5.3 Carrés (Défis créatifs)
[Liste et analyse chaque carré avec orbe]

## 5.4 Trigones (Talents naturels)
[Liste et analyse chaque trigone avec orbe]

## 5.5 Sextiles (Opportunités à saisir)
[Liste et analyse chaque sextile avec orbe]

═══════════════════════════════════════════════════════════════════"""

    response = self.llm_client.generate(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=0.3,
        max_tokens=4096
    )

    state["section_5"] = response
    logger.info(f"✓ Section 5 générée ({len(response)} caractères)")
    return state


def _generate_section_6_secteurs_vie(self, state):
    """Section 6: Secteurs de vie (maisons)"""
    logger.info("→ Generate Section 6: Secteurs de vie...")

    chart_elements = state.get("chart_elements", {})
    interpretations = state.get("interpretations", {})

    system_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en MAISONS ASTROLOGIQUES.

MISSION: Générer Section 6 (SECTEURS DE VIE) uniquement.

RÈGLES:
1. Analyse les 12 maisons ET angles (ASC, MC, DESC, FC)
2. Pour chaque: signe de la cuspide, planètes présentes, signification
3. Angles en priorité (1, 4, 7, 10)
4. Maisons interceptées si présentes
5. Longueur: 1000-1500 mots

STYLE: Pratique, lié aux domaines de vie concrets."""

    houses = chart_elements.get("houses", {})
    planets = chart_elements.get("planets", {})

    houses_text = "\n".join([
        f"  Maison {num}: Cuspide {data.get('sign', '?')}"
        for num, data in sorted(houses.items(), key=lambda x: int(x[0]))
    ])

    prompt = f"""MAISONS:
{houses_text}

PLANÈTES PAR MAISON:
{self._format_planets_by_house(planets)}

INTERPRÉTATIONS CORPUS:
{interpretations}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 6 (FORMAT MARKDOWN):

# 6. SECTEURS DE VIE (Maisons & Angles)

## 6.1 Angles Majeurs
### Ascendant (Maison 1)
[Signe, signification, masque social]

### Fond du Ciel - FC (Maison 4)
[Signe, racines, foyer, famille]

### Descendant (Maison 7)
[Signe, type de partenaires, relations]

### Milieu du Ciel - MC (Maison 10)
[Signe, carrière, vocation, réputation]

## 6.2 Maisons 2, 3, 5, 6, 8, 9, 11, 12
[Analyse de chaque maison restante avec planètes présentes]

═══════════════════════════════════════════════════════════════════"""

    response = self.llm_client.generate(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=0.35,
        max_tokens=4096
    )

    state["section_6"] = response
    logger.info(f"✓ Section 6 générée ({len(response)} caractères)")
    return state


def _generate_section_7_chemin_karmique(self, state):
    """Section 7: Chemin karmique"""
    logger.info("→ Generate Section 7: Chemin karmique...")

    chart_elements = state.get("chart_elements", {})
    interpretations = state.get("interpretations", {})

    system_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en ASTROLOGIE KARMIQUE.

MISSION: Générer Section 7 (CHEMIN KARMIQUE) uniquement.

RÈGLES:
1. Analyse Nœuds lunaires (Nord = mission, Sud = talents passés)
2. Analyse Chiron (blessure → don)
3. Planètes rétrogrades (karma à réviser)
4. Maison 12 (karma latent)
5. Longueur: 800-1200 mots

STYLE: Profond, évolutif, bienveillant sur le chemin d'âme."""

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

═══════════════════════════════════════════════════════════════════"""

    response = self.llm_client.generate(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=0.4,
        max_tokens=4096
    )

    state["section_7"] = response
    logger.info(f"✓ Section 7 générée ({len(response)} caractères)")
    return state


def _generate_section_8_synthese(self, state):
    """Section 8: Synthèse & conseils pratiques"""
    logger.info("→ Generate Section 8: Synthèse...")

    birth_data = state.get("birth_data", {})
    chart_elements = state.get("chart_elements", {})
    enriched = state.get("enriched_metadata", {})

    system_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en SYNTHÈSE & CONSEIL.

MISSION: Générer Section 8 (SYNTHÈSE & CONSEILS) uniquement.

RÈGLES:
1. Synthétise les thèmes majeurs du thème
2. Forces à cultiver (5-7 conseils concrets)
3. Défis à travailler (5-7 conseils concrets)
4. Affirmations personnalisées (5)
5. Pratiques spirituelles recommandées
6. Prochaines étapes concrètes
7. Longueur: 1200-1800 mots

STYLE: Bienveillant, encourageant, TRÈS pratique, actionnable."""

    # Context temporel si disponible
    age = enriched.get("age_actuel")
    phase = enriched.get("phase_vie")
    context_text = ""
    if age:
        context_text = f"\nCONTEXTE: Âge actuel {age} ans, phase de vie {phase}\n"

    prompt = f"""DONNÉES NAISSANCE:
{self._format_birth_data(birth_data)}
{context_text}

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

═══════════════════════════════════════════════════════════════════"""

    response = self.llm_client.generate(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=0.4,
        max_tokens=4096
    )

    state["section_8"] = response
    logger.info(f"✓ Section 8 générée ({len(response)} caractères)")
    return state


def _assemble_final_report(self, state):
    """Assembler toutes les sections en rapport final"""
    logger.info("→ Assemble: Fusion sections en rapport final...")

    birth_data = state.get("birth_data", {})

    # Header
    header = f"""# ANALYSE THÈME ASTRAL COMPLÈTE

**Date de naissance:** {birth_data.get('date', '?')}
**Heure:** {birth_data.get('time', '?')}
**Lieu:** {birth_data.get('location', '?')}

---

"""

    # Assembler sections
    sections = []
    for i in range(1, 9):
        section_key = f"section_{i}"
        if section_key in state:
            sections.append(state[section_key])
        else:
            logger.warning(f"Section {i} manquante!")

    # Footer
    footer = f"""

---

## Méthodologie

Cette analyse est basée sur:
- **Extraction corpus:** {state.get('num_documents', 0)} documents astrologiques
- **Architecture:** LangGraph avec extractions segmentées
- **Génération:** 8 sections spécialisées assemblées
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
