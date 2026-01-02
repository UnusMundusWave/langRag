"""Générateur de 10,000 questions ultra-complexes pour analytics

Génère des questions astrologiques extrêmement détaillées combinant :
- Multi-planètes (3-5 simultanées)
- Multi-aspects (plusieurs configurations)
- Multi-maisons (secteurs de vie croisés)
- Contextes temporels (transits, progressions, révolutions)
- Thèmes psychologiques profonds
- Nuances karmiques/ésotériques
"""

import random
import json
from pathlib import Path

# ============================================================================
# COMPOSANTS ASTROLOGIQUES
# ============================================================================

PLANETES = [
    "Soleil", "Lune", "Mercure", "Vénus", "Mars",
    "Jupiter", "Saturne", "Uranus", "Neptune", "Pluton",
    "Chiron", "Nœud Nord", "Nœud Sud", "Lune Noire", "Lilith"
]

SIGNES = [
    "Bélier", "Taureau", "Gémeaux", "Cancer", "Lion", "Vierge",
    "Balance", "Scorpion", "Sagittaire", "Capricorne", "Verseau", "Poissons"
]

MAISONS = list(range(1, 13))

ASPECTS = [
    "conjonction", "opposition", "trigone", "carré", "sextile",
    "quinconce", "semi-sextile", "quintile", "bi-quintile",
    "sesqui-carré", "semi-carré"
]

THEMES_VIE = [
    "transformation intérieure", "développement spirituel", "relations amoureuses",
    "carrière professionnelle", "santé psychosomatique", "créativité artistique",
    "finances et prospérité", "famille et héritage", "communication authentique",
    "pouvoir personnel", "guérison karmique", "évolution de conscience",
    "sexualité sacrée", "mission de vie", "karma relationnel"
]

CONTEXTES_TEMPORELS = [
    "transit actuel de", "progression secondaire de", "révolution solaire avec",
    "retour de", "arc solaire de", "direction symbolique de",
    "transit réciproque de", "éclipse activant"
]

QUALITES_PSYCHO = [
    "blessure narcissique", "complexe d'abandon", "pattern de dépendance",
    "mécanisme de défense", "archétype de l'ombre", "projection inconsciente",
    "compulsion de répétition", "idéalisation excessive", "dissociation émotionnelle",
    "résistance au changement", "tendance autodestructrice", "besoin de contrôle"
]

DIMENSIONS_ESOTERIQUES = [
    "initiation chamanique", "éveil kundalini", "activation des chakras",
    "capacités médiumniques", "connexion aux guides spirituels", "voyage astral",
    "mémoires akashiques", "régressions de vies antérieures", "canal de channeling",
    "résonance vibratoire", "contrat d'âme", "champ morphique"
]

# ============================================================================
# GÉNÉRATEURS DE QUESTIONS COMPLEXES
# ============================================================================

def generate_multi_planet_question():
    """Questions avec 3-5 planètes simultanées"""
    num_planets = random.randint(3, 5)
    planets = random.sample(PLANETES, num_planets)
    signes_selected = random.sample(SIGNES, num_planets)
    theme = random.choice(THEMES_VIE)

    configs = [f"{p} en {s}" for p, s in zip(planets, signes_selected)]

    templates = [
        f"Comment l'interaction entre {', '.join(configs[:-1])} et {configs[-1]} influence-t-elle {theme} dans le contexte d'une personne ayant vécu des traumatismes transgénérationnels ?",
        f"Quelle est la dynamique subtile entre {', '.join(configs)} concernant {theme}, en tenant compte des influences rétrogrades et des aspects exactitudes multiples ?",
        f"Analyse la synergie complexe de {', '.join(configs)} pour {theme}, particulièrement lors de phases de crise existentielle et de transition majeure de vie.",
        f"Explique comment {', '.join(configs)} créent une configuration paradoxale affectant {theme}, avec focus sur les contradictions apparentes et leur résolution."
    ]

    return random.choice(templates)

def generate_multi_aspect_question():
    """Questions avec configurations d'aspects multiples"""
    planet1, planet2, planet3, planet4 = random.sample(PLANETES, 4)
    aspect1, aspect2, aspect3 = random.sample(ASPECTS, 3)
    maison1, maison2 = random.sample(MAISONS, 2)
    theme = random.choice(THEMES_VIE)

    templates = [
        f"Comment interpréter une configuration en T-carré impliquant {planet1} en {aspect1} avec {planet2}, tous deux en {aspect2} avec {planet3} en maison {maison1}, dans le contexte de {theme} et de blocages émotionnels profonds ?",
        f"Quelle est la signification d'un grand trigone entre {planet1}, {planet2} et {planet3}, perturbé par {planet4} formant un {aspect3} avec le sommet, pour {theme} lors d'un retour de Saturne ?",
        f"Analyse la dynamique d'un yod (doigt de Dieu) avec {planet1} au sommet, recevant des {aspect1} et {aspect2} de {planet2} et {planet3}, en lien avec {theme} et les schémas karmiques répétitifs.",
        f"Explique comment un stellium en maison {maison1} avec {planet1}, {planet2}, {planet3} en {aspect3} avec {planet4} en maison {maison2} impacte {theme}, particulièrement en période de crise initiatique."
    ]

    return random.choice(templates)

def generate_temporal_transit_question():
    """Questions avec contextes temporels complexes"""
    planet_transit = random.choice(PLANETES)
    planet_natal = random.choice([p for p in PLANETES if p != planet_transit])
    aspect = random.choice(ASPECTS)
    contexte = random.choice(CONTEXTES_TEMPORELS)
    theme = random.choice(THEMES_VIE)
    signe = random.choice(SIGNES)
    maison = random.choice(MAISONS)

    templates = [
        f"Lors d'un {contexte} {planet_transit} en {aspect} avec {planet_natal} natal en {signe} maison {maison}, comment se manifeste l'impact sur {theme}, en particulier pour quelqu'un en processus de deuil complexe ?",
        f"Quelle est l'influence du {contexte} {planet_transit} formant un {aspect} exact avec {planet_natal} natal, simultanément à une révolution lunaire activant la maison {maison}, sur {theme} et les cycles de transformation profonde ?",
        f"Comment naviguer les défis du {contexte} {planet_transit} en {aspect} avec {planet_natal} natal pendant une éclipse activant l'axe des nœuds lunaires, particulièrement concernant {theme} et les patterns d'auto-sabotage ?",
        f"Explique la synergie entre {contexte} {planet_transit} en {aspect} avec {planet_natal} natal et une progression secondaire de la Lune changeant de signe, en lien avec {theme} lors d'une crise de sens existentiel."
    ]

    return random.choice(templates)

def generate_psychological_depth_question():
    """Questions psychologiques profondes"""
    planet1, planet2 = random.sample(PLANETES, 2)
    aspect = random.choice(ASPECTS)
    qualite_psycho = random.choice(QUALITES_PSYCHO)
    theme = random.choice(THEMES_VIE)
    maison = random.choice(MAISONS)

    templates = [
        f"Comment le {aspect} entre {planet1} et {planet2} en maison {maison} se manifeste-t-il à travers un {qualite_psycho} dans le contexte de {theme}, particulièrement chez une personne ayant subi des traumas préverbaux ?",
        f"Quelle est la corrélation entre {planet1} en {aspect} avec {planet2} et le {qualite_psycho} affectant {theme}, en intégrant la perspective des dynamiques transgénérationnelles et de l'épigénétique psychologique ?",
        f"Analyse comment le {aspect} {planet1}-{planet2} active un {qualite_psycho} dans {theme}, avec focus sur les mécanismes de défense archaïques et les stratégies de compensation compensatoire.",
        f"Explique la connexion subtile entre {planet1} en {aspect} avec {planet2}, le {qualite_psycho} et {theme}, en tenant compte des processus d'individuation junguienne et d'intégration des parts dissociées."
    ]

    return random.choice(templates)

def generate_esoteric_shamanic_question():
    """Questions ésotériques/chamaniques avancées"""
    planet = random.choice(PLANETES)
    dimension = random.choice(DIMENSIONS_ESOTERIQUES)
    theme = random.choice(THEMES_VIE)
    aspect = random.choice(ASPECTS)
    planet2 = random.choice([p for p in PLANETES if p != planet])

    templates = [
        f"Comment {planet} en {aspect} avec {dimension} influence-t-il {theme} lors d'une cérémonie de guérison chamanique utilisant les plantes médecine, particulièrement pour l'intégration des traumatismes prénataux ?",
        f"Quelle est la dynamique entre {planet}, {dimension} et {theme} dans le contexte d'un travail énergétique profond de libération des mémoires cellulaires et des empreintes karmiques multi-dimensionnelles ?",
        f"Analyse comment {planet} en {aspect} avec {planet2} active {dimension} pour faciliter {theme}, en lien avec l'ouverture des portes interdimensionnelles et la récupération d'âme shamanique.",
        f"Explique la corrélation entre {planet}, {dimension} et {theme} lors d'une initiation spirituelle majeure, incluant la dissolution de l'ego et la renaissance symbolique à travers les archétypes transpersonnels."
    ]

    return random.choice(templates)

def generate_synastry_composite_question():
    """Questions synastrie/relations complexes"""
    planet1_p1 = random.choice(PLANETES)
    planet2_p1 = random.choice([p for p in PLANETES if p != planet1_p1])
    planet1_p2 = random.choice(PLANETES)
    aspect1, aspect2 = random.sample(ASPECTS, 2)
    maison = random.choice(MAISONS)
    theme = random.choice(THEMES_VIE)

    templates = [
        f"En synastrie, comment interpréter {planet1_p1} de la personne A en {aspect1} avec {planet1_p2} de B, tandis que {planet2_p1} de A forme un {aspect2} avec l'ascendant de B en maison {maison}, concernant {theme} et les dynamiques de codépendance émotionnelle ?",
        f"Quelle est la signification d'un thème composite avec {planet1_p1} en {aspect1} avec {planet2_p1}, simultanément à un {aspect2} entre {planet1_p2} de A et la Lune noire de B, pour {theme} dans une relation âme-soeur karmique avec patterns de séparation-réunion ?",
        f"Analyse les défis d'une synastrie montrant {planet1_p1} de A en {aspect1} avec {planet1_p2} de B en maison {maison}, avec un double-whammy impliquant {planet2_p1} et le Vertex, affectant {theme} et les contrats d'âme pré-incarnation.",
        f"Comment naviguer une relation où {planet1_p1} de A en {aspect1} avec {planet1_p2} de B crée une projection massive, tandis que {planet2_p1} en {aspect2} active {theme} à travers des dynamiques de pouvoir transgénérationnelles héritées ?"
    ]

    return random.choice(templates)

def generate_predictive_evolution_question():
    """Questions prédictives/évolutionnaires complexes"""
    planet = random.choice(PLANETES)
    aspect = random.choice(ASPECTS)
    contexte = random.choice(CONTEXTES_TEMPORELS)
    theme = random.choice(THEMES_VIE)
    maison = random.choice(MAISONS)

    templates = [
        f"Comment les prochains 5 ans seront-ils influencés par le {contexte} {planet} formant un {aspect} avec la maison {maison} natale, particulièrement pour {theme} dans le contexte d'une métamorphose existentielle profonde et d'un changement de paradigme de vie ?",
        f"Quelle est l'évolution probable de {theme} lors du {contexte} {planet} en {aspect} avec le Soleil progressé changeant de signe, combiné à l'activation des éclipses sur l'axe nodal, pour quelqu'un traversant une nuit noire de l'âme ?",
        f"Analyse les opportunités et défis du {contexte} {planet} en {aspect} avec la maison {maison}, en lien avec {theme} et les cycles de 7 ans de transformation saturnienne, particulièrement autour du pic de crise initiatique.",
        f"Explique comment le {contexte} {planet} activant un {aspect} avec l'axe Ascendant-Descendant catalyse {theme}, en intégrant les dimensions d'accélération du temps, de synchronicités accrues et de manifestation des potentiels latents."
    ]

    return random.choice(templates)

def generate_health_psychosomatic_question():
    """Questions santé psychosomatique"""
    planet1, planet2 = random.sample(PLANETES, 2)
    aspect = random.choice(ASPECTS)
    maison = random.choice([6, 8, 12])  # Maisons santé
    theme = random.choice(THEMES_VIE)

    templates = [
        f"Comment le {aspect} entre {planet1} et {planet2} en maison {maison} se manifeste-t-il dans le corps physique à travers des symptômes psychosomatiques liés à {theme}, particulièrement concernant les systèmes nerveux, endocrinien et immunitaire ?",
        f"Quelle est la corrélation entre {planet1} en {aspect} avec {planet2} en maison {maison} et les déséquilibres énergétiques affectant {theme}, en lien avec les méridiens d'acupuncture, les nadis yogiques et les centres énergétiques majeurs ?",
        f"Analyse comment {planet1} en {aspect} avec {planet2} peut créer des somatisations chroniques affectant {theme}, en intégrant la médecine traditionnelle chinoise, l'ayurveda et les correspondances organes-émotions en astrologie médicale.",
        f"Explique le lien entre {planet1} en {aspect} avec {planet2} en maison {maison} et les maladies auto-immunes ou inflammatoires chroniques liées à {theme}, avec focus sur la charge allostatique et le trauma somatique stocké dans les tissus."
    ]

    return random.choice(templates)

# ============================================================================
# GÉNÉRATEUR PRINCIPAL
# ============================================================================

def generate_mega_corpus(n=10000):
    """Génère n questions ultra-complexes"""

    generators = [
        generate_multi_planet_question,
        generate_multi_aspect_question,
        generate_temporal_transit_question,
        generate_psychological_depth_question,
        generate_esoteric_shamanic_question,
        generate_synastry_composite_question,
        generate_predictive_evolution_question,
        generate_health_psychosomatic_question
    ]

    questions = []

    print(f"Génération de {n:,} questions ultra-complexes...")

    for i in range(n):
        generator = random.choice(generators)
        question = generator()
        questions.append(question)

        if (i + 1) % 1000 == 0:
            print(f"  {i+1:,} / {n:,} questions générées...")

    print(f"\n[OK] {len(questions):,} questions generees avec succes !")

    return questions

def save_questions(questions, filepath="mega_questions_10k.json"):
    """Sauvegarde questions en JSON"""
    output_path = Path(__file__).parent / filepath

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(questions, f, ensure_ascii=False, indent=2)

    print(f"[OK] Questions sauvegardees : {output_path}")
    print(f"  Taille fichier : {output_path.stat().st_size / 1024 / 1024:.2f} MB")

    return output_path

if __name__ == "__main__":
    # Générer 10,000 questions
    questions = generate_mega_corpus(10000)

    # Sauvegarder
    filepath = save_questions(questions)

    # Stats
    print(f"\n[STATS] Statistiques")
    print(f"  Nombre total : {len(questions):,}")
    print(f"  Longueur moyenne : {sum(len(q) for q in questions) / len(questions):.0f} caracteres")
    print(f"  Question la plus courte : {min(len(q) for q in questions)} chars")
    print(f"  Question la plus longue : {max(len(q) for q in questions)} chars")

    # Exemples
    print(f"\n[EXEMPLES] Questions generees :\n")
    for i, q in enumerate(random.sample(questions, 5), 1):
        print(f"{i}. {q[:150]}..." if len(q) > 150 else f"{i}. {q}")
        print()
