"""Script MEGA pour analytics : corpus massif + stats complètes par ouvrage + analyse contexte

Fonctionnalités :
- 100+ queries longues et très variées
- Analyse COMPLÈTE par ouvrage (tous les documents)
- Évaluation taille contexte (tokens utilisés vs context window LLM)
- Détection saturation contexte

Usage:
    python scripts/populate_analytics_mega.py [--queries 100]
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager
from src.core.docstore_manager import DocStoreManager
from src.core.retriever_manager import SovereignRetriever, RetrievalMode
from src.analytics.rag_analytics import UsageTracker
import logging
import argparse
from collections import defaultdict, Counter
from datetime import datetime
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# CHARGEMENT MEGA CORPUS DE QUERIES (10,000 questions complexes depuis JSON)
# ============================================================================

def load_mega_questions():
    """Charge les 10,000 questions depuis mega_questions_10k.json"""
    json_path = Path(__file__).parent / "mega_questions_10k.json"

    if not json_path.exists():
        logger.error(f"Fichier de questions introuvable : {json_path}")
        logger.info("Génération du fichier avec generate_mega_questions.py...")
        import subprocess
        subprocess.run([sys.executable, str(Path(__file__).parent / "generate_mega_questions.py")])

    with open(json_path, 'r', encoding='utf-8') as f:
        questions = json.load(f)

    logger.info(f"✓ {len(questions):,} questions chargées depuis {json_path.name}")
    return questions

# OLD HARDCODED QUERIES (remplacé par JSON)
OLD_MEGA_QUERIES_BACKUP = [
    "Analyse approfondie du Soleil en Bélier : comment cette position influence-t-elle la personnalité, l'identité et la manière de s'affirmer dans le monde ? Quels sont les défis et opportunités ?",
    "Explique en détail la Lune en Cancer : quelle est l'influence sur les émotions, les besoins affectifs, la relation à la mère et au foyer ? Comment nourrir cette énergie lunaire ?",
    "Mercure en Gémeaux : comment cette position affecte-t-elle la communication, l'apprentissage, la curiosité intellectuelle et les relations fraternelles ? Quels sont les talents associés ?",
    "Vénus en Taureau : quelle est l'expression de l'amour, des valeurs, du rapport à l'argent et aux plaisirs sensoriels ? Comment cultiver cette Vénus terrestre ?",
    "Mars en Scorpion : comment se manifeste l'énergie d'action, le désir, la sexualité et la capacité de transformation ? Quelles sont les zones d'ombre à intégrer ?",
    "Soleil en Lion maison 5 : quel est l'impact sur la créativité, l'expression personnelle, les relations amoureuses et le rapport aux enfants ? Comment rayonner cette énergie solaire ?",
    "Lune en Poissons maison 12 : quelle est la nature de la sensibilité, de l'intuition, de la vie intérieure et du lien au spirituel ? Comment gérer cette porosité émotionnelle ?",
    "Mercure rétrograde en thème natal : quelles sont les implications sur la communication, la pensée, l'apprentissage et les transports ? Est-ce vraiment un handicap ou un don ?",
    "Vénus en Balance maison 7 : comment cette position influence-t-elle les relations de couple, les partenariats, le sens de l'esthétique et la recherche d'harmonie ?",
    "Mars en Capricorne maison 10 : quelle est l'énergie d'action dans la carrière, l'ambition professionnelle, le rapport à l'autorité et la réalisation sociale ?",

    # === PLANÈTES TRANSPERSONNELLES (Évolution spirituelle) ===
    "Jupiter en Sagittaire : comment cette position favorise-t-elle l'expansion de conscience, les voyages, l'enseignement, la philosophie et la quête de sens ?",
    "Saturne en Capricorne : quel est le rôle de cette planète maîtresse dans la structuration, la discipline, la patience, les limitations et la maturité spirituelle ?",
    "Uranus en Verseau : comment se manifeste l'énergie de révolution, d'innovation, de liberté et de rupture avec les conventions ? Quel est l'impact collectif ?",
    "Neptune en Poissons : quelle est l'influence sur la spiritualité, l'imaginaire, la compassion, la dissolution des frontières et le mysticisme ? Quels sont les pièges de l'illusion ?",
    "Pluton en Scorpion génération : comment cette position collective a-t-elle transformé les thèmes du pouvoir, de la sexualité, de la mort et de la renaissance ?",
    "Jupiter en maison 9 : comment cette position amplifie-t-elle les capacités d'enseignement, les voyages lointains, l'exploration philosophique et la foi ?",
    "Saturne en maison 10 : quel est l'impact sur la carrière, la réputation, les responsabilités professionnelles et le rapport à l'autorité parentale ?",
    "Uranus aspects avec planètes personnelles : comment les aspects d'Uranus déclenchent-ils des prises de conscience soudaines, des changements radicaux et des réveils spirituels ?",
    "Neptune en maison 12 : quelle est l'influence sur la vie intérieure, l'inconscient collectif, la médiumnité, les rêves et la connexion au divin ?",
    "Pluton transit conjoint Soleil natal : comment vivre cette transformation profonde de l'identité, cette mort-renaissance de l'ego et cette montée de pouvoir personnel ?",

    # === ASPECTS MAJEURS (Dynamiques relationnelles) ===
    "Conjonction Soleil-Lune en thème natal : quelle est la synergie entre conscient et inconscient, masculin et féminin, identité et émotions ? Comment intégrer cette fusion ?",
    "Opposition Mars-Saturne : comment gérer cette tension entre l'action impulsive et le contrôle, entre l'audace et la prudence, entre le désir et le devoir ?",
    "Trigone Vénus-Jupiter : quelle est l'expression de cette harmonie entre amour et expansion, beauté et abondance, plaisir et foi ? Comment cultiver cette chance ?",
    "Carré Mercure-Pluton : comment transformer cette tension entre la pensée superficielle et l'investigation profonde, entre communication et manipulation, en pouvoir mental ?",
    "Sextile Lune-Neptune : comment développer cette sensibilité psychique, cette imagination créatrice, cette compassion naturelle et ce lien au spirituel ?",
    "Grand trigone en signes d'eau : quelle est l'expression de ce talent naturel pour les émotions, l'intuition, l'empathie et la créativité artistique ?",
    "T-carré impliquant Saturne : comment gérer cette configuration de tension qui force à l'action, à la résolution de conflits et à la maturation accélérée ?",
    "Aspects harmoniques (sextiles, trigones) : comment repérer et cultiver ces facilités naturelles, ces talents innés et ces opportunités qui se présentent sans effort ?",
    "Aspects dissonants (carrés, oppositions) : comment transformer ces difficultés en leviers de croissance, ces tensions en moteurs d'évolution et ces conflits en sagesse ?",
    "Conjonction entre planètes personnelles et transpersonnelles : comment vivre cette fusion entre l'individuel et le collectif, entre le personnel et le spirituel ?",

    # === MAISONS ASTROLOGIQUES (Secteurs de vie) ===
    "Maison 1 et Ascendant : comment cette zone du thème définit-elle la personnalité apparente, le corps physique, l'attitude face à la vie et la première impression donnée ?",
    "Maison 7 et Descendant : quelle est l'influence sur les relations de couple, les partenariats d'affaires, les contrats, les ennemis déclarés et le miroir de l'autre ?",
    "Maison 10 et Milieu du Ciel : comment cette zone impacte-t-elle la carrière, la vocation, la réputation publique, les ambitions et le parent structurant ?",
    "Maison 4 et Fond du Ciel : quelle est l'influence sur le foyer, la famille d'origine, les racines, l'intimité, la vie privée et le parent nourricier ?",
    "Maison 8 : comment cette maison de transformation régit-elle la sexualité, la mort, l'héritage, les ressources partagées, l'occulte et la régénération ?",
    "Planètes en maison 5 : quel est l'impact sur la créativité, les loisirs, les amours romantiques, les enfants, la joie de vivre et l'expression spontanée ?",
    "Maison 11 : comment cette zone influence-t-elle les amitiés, les projets collectifs, les idéaux humanitaires, les réseaux sociaux et les espoirs futurs ?",
    "Maison 2 : quelle est l'influence sur les finances personnelles, les valeurs matérielles, l'estime de soi, les talents innés et la sécurité matérielle ?",
    "Maison 6 : comment cette maison régit-elle le travail quotidien, la santé, l'hygiène de vie, le service, les routines et les animaux domestiques ?",
    "Maison 3 : quel est l'impact sur la communication, l'apprentissage, les déplacements courts, la fratrie, le voisinage et la pensée concrète ?",

    # === CONCEPTS AVANCÉS (Astrologie karmique et évolutive) ===
    "Nœuds lunaires et axe karmique : comment l'axe Nœud Sud-Nœud Nord révèle-t-il les talents passés et la mission d'âme future ? Comment naviguer ce chemin d'évolution ?",
    "Chiron, le guérisseur blessé : quelle est la nature de la blessure primordiale, du don de guérison et de la voie de transformation offerte par Chiron en thème natal ?",
    "Part de Fortune : comment calculer et interpréter ce point arabe qui révèle les domaines de chance, d'abondance et d'épanouissement naturel dans la vie ?",
    "Retour de Saturne à 29 ans : quelle est la nature de ce passage initiatique majeur qui marque la maturité, la responsabilisation et le bilan des 30 premières années ?",
    "Progressions secondaires : comment cette technique prédictive révèle-t-elle l'évolution intérieure, la maturation psychologique et les cycles de transformation personnelle ?",
    "Transits planétaires : comment interpréter le passage des planètes lentes (Saturne, Uranus, Neptune, Pluton) sur les points sensibles du thème natal ?",
    "Thème natal complet : comment analyser de manière holistique l'ensemble des planètes, aspects, maisons et points sensibles pour dresser un portrait astrologique cohérent ?",
    "Synastrie et compatibilité amoureuse : comment comparer deux thèmes natals pour évaluer la compatibilité, les défis relationnels et les opportunités de croissance à deux ?",
    "Révolution solaire annuelle : comment interpréter le thème astral de l'année en cours, calculé pour le moment exact où le Soleil revient à sa position natale ?",
    "Dominantes planétaires et tempérament : comment identifier les planètes dominantes du thème pour comprendre le tempérament de base et les énergies prédominantes ?",

    # === ASTROLOGIE CHAMANIQUE ET SPIRITUELLE ===
    "Lune Noire Lilith : comment cette énergie de pouvoir féminin sauvage, de sexualité brute et de refus de soumission s'exprime-t-elle dans le thème natal ?",
    "Chiron et la blessure chamanique : comment transformer la blessure primordiale en don de guérison, en sagesse spirituelle et en capacité d'accompagnement des autres ?",
    "Neptune et le mysticisme : comment cette planète ouvre-t-elle les portes de la médiumnité, du channeling, de la vision spirituelle et de la dissolution de l'ego ?",
    "Pluton et les initiations de mort-renaissance : comment vivre consciemment les cycles plutoniens de destruction-régénération, de pouvoir personnel et de transformation alchimique ?",
    "Uranus et l'éveil de la Kundalini : comment cette planète électrique peut-elle déclencher des montées d'énergie spirituelle, des illuminations soudaines et des ouvertures de conscience ?",
    "Saturne en tant que maître initiatique : comment cette planète enseigne-t-elle la discipline spirituelle, la patience, le détachement et la sagesse à travers les épreuves ?",
    "Nœud Nord et destinée spirituelle : comment suivre l'appel du Nœud Nord pour accomplir sa mission d'âme, développer de nouvelles qualités et servir le collectif ?",
    "Maison 12 et l'inconscient collectif : comment cette maison des secrets, de la spiritualité et de la transcendance connecte-t-elle aux mémoires ancestrales et au divin ?",
    "Aspects Neptuniens et développement médiumnique : comment les aspects de Neptune aux planètes personnelles favorisent-ils les capacités psychiques, la clairvoyance et l'intuition ?",
    "Lune en Scorpion et intensité psychique : comment cette position lunaire offre-t-elle une profondeur émotionnelle extrême, un pouvoir de transformation et une connexion à l'occulte ?",

    # === PRÉDICTIF ET TIMING ===
    "Progressions secondaires et timing intérieur : comment cette technique révèle-t-elle les cycles de maturation psychologique à raison d'un jour = une année de vie ?",
    "Révolution solaire et thème de l'année : comment interpréter ce thème annuel pour anticiper les événements, les opportunités et les défis des 12 prochains mois ?",
    "Transits de Saturne : comment vivre ces périodes de tests, de responsabilisation, de limitations et de consolidation qui surviennent tous les 7 ans environ ?",
    "Transits de Jupiter : comment profiter de ces cycles d'expansion, d'opportunités, de chance et de croissance qui se renouvellent tous les 12 ans ?",
    "Éclipses solaires et lunaires : quelle est la signification de ces portails d'énergie qui déclenchent des changements rapides, des fins et des nouveaux départs ?",
    "Lunaison et cycles lunaires : comment utiliser les nouvelles lunes pour poser des intentions et les pleines lunes pour récolter, libérer et célébrer ?",
    "Rétrogradations planétaires : comment interpréter ces périodes de révision, d'intégration, de ralentissement et de travail intérieur pour chaque planète rétrograde ?",
    "Directions primaires : comment cette technique prédictive ancienne révèle-t-elle les événements majeurs de la vie à raison d'un degré = une année ?",
    "Transits lents de Pluton : comment vivre ces transformations profondes qui s'étendent sur plusieurs années et qui remodèlent complètement un secteur de vie ?",
    "Jupiter conjoint Ascendant transit : comment saisir cette opportunité d'expansion personnelle, de nouvelle visibilité sociale et de chance dans les entreprises ?",

    # === ÉSOTÉRIQUE ET SYMBOLISME ===
    "Part de Fortune et prospérité : comment ce point arabe calculé entre Soleil, Lune et Ascendant révèle-t-il les domaines de facilité, d'abondance naturelle et de bonheur ?",
    "Vertex et destinée karmique : quel est le rôle de ce point mathématique sensible dans les rencontres fatidiques, les événements prédestinés et les tournants majeurs ?",
    "Lilith Noire en maisons : comment l'énergie de Lilith, archétype du féminin sauvage et rebelle, s'exprime-t-elle différemment dans chacune des 12 maisons ?",
    "Lune Noire et sexualité sacrée : comment cette énergie peut-elle être transformée en pouvoir créateur, en sexualité consciente et en force de libération féminine ?",
    "Aspects karmiques dans le thème natal : comment identifier les configurations (nœuds lunaires, Saturne, Pluton) qui révèlent les leçons d'âme et les dettes karmiques ?",
    "Étoiles fixes majeures : comment les conjonctions aux étoiles Regulus, Algol, Sirius ou Antarès influencent-elles puissamment certains points du thème natal ?",
    "Degrés symboliques et degrés Sabian : comment ces systèmes de symbolisme enrichissent-ils l'interprétation de chaque degré zodiacal avec des images archétypales ?",
    "Planètes hors-limites : quelle est la signification des planètes qui dépassent la déclinaison de 23°27' et qui opèrent en dehors des règles conventionnelles ?",
    "Intercepted houses et signes interceptés : comment gérer ces maisons qui contiennent un signe entier et qui révèlent des domaines de vie bloqués ou inconscients ?",
    "Yods et Doigt de Dieu : comment cette configuration en sextile-quinconce-quinconce crée-t-elle une mission spéciale, un talent unique et un destin particulier ?",

    # === QUESTIONS LONGUES ET COMPLEXES ===
    "Comment intégrer de manière holistique l'ensemble des éléments d'un thème natal (planètes en signes et maisons, aspects majeurs, dominantes, axes nodaux) pour dresser un portrait astrologique complet et cohérent qui respecte la complexité et l'unicité de chaque individu ?",
    "Quelle est la différence fondamentale entre l'astrologie tropicale (basée sur les saisons et l'équinoxe de printemps) et l'astrologie sidérale (basée sur les constellations astronomiques), et laquelle choisir pour une pratique spirituelle authentique ?",
    "Comment l'astrologie peut-elle être utilisée comme outil de développement personnel, de connaissance de soi, de compréhension des cycles de vie et de navigation consciente des transits planétaires pour évoluer spirituellement ?",
    "Quelle est la relation entre l'astrologie et les autres systèmes symboliques (Tarot, Yi Jing, Kabbale, Alchimie) et comment ces traditions ésotériques peuvent-elles s'enrichir mutuellement dans une pratique intégrative ?",
    "Comment accompagner quelqu'un à travers un transit difficile (Saturne carré Soleil, Pluton opposé Lune, Uranus conjoint Ascendant) en tant que consultant astrologique ou thérapeute holistique formé à l'astrologie évolutive ?",
    "Quels sont les liens entre l'astrologie et la psychologie des profondeurs de Jung (archétypes, inconscient collectif, processus d'individuation) et comment utiliser l'astrologie comme carte de la psyché humaine ?",
    "Comment l'astrologie karmique et l'astrologie évolutive (école de Jeffrey Wolf Green) permettent-elles de comprendre les intentions de l'âme, les leçons de vie, les talents passés et la mission d'incarnation actuelle ?",
    "Quelle est la validité scientifique de l'astrologie selon les critères de la science moderne, et comment répondre aux critiques rationalistes tout en préservant la valeur symbolique et psychologique de cet art ancestral ?",
    "Comment pratiquer l'astrologie de manière éthique, responsable et empoudrante, en évitant le déterminisme, la prédiction fataliste et la dépendance du consultant envers l'astrologue ?",
    "Quels sont les meilleurs outils, logiciels, éphémérides et ressources pour calculer précisément un thème natal, suivre les transits en temps réel et approfondir sa pratique astrologique avec des données fiables et à jour ?"
]

def main():
    """Peupler base analytics avec MEGA corpus + stats complètes par ouvrage + analyse contexte"""

    parser = argparse.ArgumentParser(description="Mega analytics avec stats complètes")
    parser.add_argument("--queries", type=int, default=10000, help="Nombre de queries (défaut: 10000, max: 10000)")
    args = parser.parse_args()

    # Charger questions depuis JSON
    MEGA_QUERIES = load_mega_questions()

    num_queries = min(args.queries, len(MEGA_QUERIES))

    print("="*80)
    print("[MEGA ANALYTICS] 10,000 Questions Ultra-Complexes")
    print("="*80)
    print(f"Corpus total : {len(MEGA_QUERIES):,} questions")
    print(f"Queries a executer : {num_queries:,}")
    print(f"Retrieval : k=500 (Quick) / k=1000 (Deep)")
    print(f"Duree estimee : {num_queries * 0.25:.0f} secondes (~{num_queries * 0.25 / 60:.1f} minutes)")
    print("="*80)

    # Init composants
    logger.info("\nInitialisation composants RAG...")
    embedding_mgr = EmbeddingManager()
    vectorstore = create_vectorstore_manager(embedding_mgr, "hierarchical")
    docstore = DocStoreManager(config.DOCSTORE_DIR)
    retriever = SovereignRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        mode=RetrievalMode.CHILD_ONLY
    )

    # Init tracker
    analytics_db_path = config.PROJECT_ROOT / "data" / "analytics" / "usage_metrics.db"
    tracker = UsageTracker(db_path=analytics_db_path)

    logger.info(f"✓ Composants initialisés")

    # Obtenir context window LLM (auto-détection via LMStudioClient)
    try:
        from src.core.llm_client import LMStudioClient
        llm_client_tmp = LMStudioClient(verbose=False)
        context_window = llm_client_tmp.context_window
        logger.info(f"✓ Context window détecté : {context_window:,} tokens (modèle: {config.LM_STUDIO_MODEL})")
    except Exception as e:
        context_window = 32000  # Fallback conservateur
        logger.warning(f"⚠ Impossible de détecter context window, utilisation fallback : {context_window:,} tokens ({e})")

    # Obtenir total chunks pour coverage
    try:
        total_child_chunks = vectorstore.child_collection.count() if hasattr(vectorstore.child_collection, 'count') else 72355
    except:
        total_child_chunks = 72355

    logger.info(f"Total child chunks dans corpus : {total_child_chunks:,}")

    # Calcul nombre optimal de chunks récupérables
    avg_chunk_tokens = 419 / 4  # ~105 tokens/chunk
    reserved_tokens = 2000 + 8192  # System prompt + user query + output reserved
    available_tokens = context_window - reserved_tokens
    max_chunks_optimal = int(available_tokens / avg_chunk_tokens)

    print(f"\n{'='*80}")
    print(f"[STATS] Calcul Optimal Retrieval")
    print(f"{'='*80}")
    print(f"  Context window total : {context_window:,} tokens")
    print(f"  Tokens réservés (prompts+output) : {reserved_tokens:,} tokens")
    print(f"  Tokens disponibles pour chunks : {available_tokens:,} tokens")
    print(f"  Nombre OPTIMAL chunks récupérables : {max_chunks_optimal:,}")
    print(f"  Utilisation effective :")
    print(f"    - Mode Quick : k=500 (~{500*105:,} tokens = {500*105/context_window*100:.1f}% context)")
    print(f"    - Mode Deep  : k=1000 (~{1000*105:,} tokens = {1000*105/context_window*100:.1f}% context)")

    # Structures pour analytics
    all_doc_ids = Counter()  # doc_id -> nombre de fois récupéré
    context_sizes = []  # Tailles contextes en tokens
    query_lengths = []  # Longueurs queries en tokens

    # Exécuter queries
    print(f"\n{'='*80}")
    print(f"[EXECUTION] Exécution de {num_queries} queries MEGA...")
    print(f"{'='*80}\n")

    start_time = datetime.now()

    for i, query in enumerate(MEGA_QUERIES[:num_queries], 1):
        try:
            # Alterner modes et k OPTIMAL
            mode = "quick" if i % 2 == 0 else "deep"
            k = 500 if mode == "quick" else 1000  # Valeurs optimales pour 131k context

            # Retrieval
            results = retriever.retrieve(
                query=query,
                k=k,
                profile="astrology"
            )

            # Compter doc_ids
            for result in results:
                doc_id = result["metadata"].get("doc_id", "unknown")
                all_doc_ids[doc_id] += 1

            # Calculer taille contexte
            # Context = system prompt + user prompt + retrieved chunks + marge réponse
            query_tokens = len(query) // 4  # Approximation
            chunks_text = "".join([r.get("content", "") for r in results])
            chunks_tokens = len(chunks_text) // 4

            # Estimer system prompt (de quick_query)
            system_prompt_tokens = 176  # Mesuré dans logs

            # Total contexte utilisé
            total_context_tokens = system_prompt_tokens + query_tokens + chunks_tokens

            context_sizes.append(total_context_tokens)
            query_lengths.append(query_tokens)

            # Formatter chunks pour tracker
            chunks = []
            for result in results:
                chunks.append({
                    "chunk_id": result["metadata"].get("child_id") or result["metadata"].get("parent_id", "unknown"),
                    "parent_id": result["metadata"].get("parent_id", ""),
                    "doc_id": result["metadata"].get("doc_id", "unknown"),
                    "score": result.get("score", 0.0)
                })

            # Logger dans tracker
            tracker.log_retrieval(
                query=query,
                results=chunks,
                profile="astrology",
                mode=mode
            )

            # Progress
            if i % 10 == 0:
                elapsed = (datetime.now() - start_time).total_seconds()
                rate = i / elapsed
                eta = (num_queries - i) / rate
                print(f"  [{i}/{num_queries}] {mode.upper():5s} | Context: {total_context_tokens:6,} tokens | ETA: {eta:.0f}s")

        except Exception as e:
            logger.error(f"✗ Erreur query {i}: {e}")
            continue

    elapsed_total = (datetime.now() - start_time).total_seconds()

    # ============================================================================
    # STATISTIQUES FINALES
    # ============================================================================

    print(f"\n{'='*80}")
    print(f"[STATS] RÉSULTATS MEGA ANALYTICS")
    print(f"{'='*80}\n")

    # Stats générales
    stats = tracker.get_usage_stats()
    coverage = tracker.get_coverage_rate(vectorstore)

    print(f"[METRICS] Métriques Générales")
    print(f"{'-'*80}")
    print(f"  Total requêtes exécutées : {stats['total_queries']:,}")
    print(f"  Chunks uniques récupérés : {stats['unique_chunks_retrieved']:,}")
    print(f"  Taux coverage corpus     : {coverage*100:.2f}% ({stats['unique_chunks_retrieved']:,} / {total_child_chunks:,})")
    print(f"  Moyenne chunks/requête   : {stats['avg_chunks_per_query']:.1f}")
    print(f"  Total retrievals         : {stats['total_retrievals']:,}")
    print(f"  Temps d'exécution        : {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)")
    print(f"  Vitesse moyenne          : {stats['total_queries']/elapsed_total:.1f} queries/sec")

    # Stats contexte
    print(f"\n[CONTEXT] Analyse Taille Contexte (Context Window)")
    print(f"{'-'*80}")

    import numpy as np
    avg_context = np.mean(context_sizes)
    max_context = np.max(context_sizes)
    min_context = np.min(context_sizes)
    p95_context = np.percentile(context_sizes, 95)

    avg_query_tokens = np.mean(query_lengths)
    max_query_tokens = np.max(query_lengths)

    print(f"  Context window LLM       : {context_window:,} tokens")
    print(f"  Context moyen utilisé    : {avg_context:,.0f} tokens ({avg_context/context_window*100:.1f}% du window)")
    print(f"  Context max utilisé      : {max_context:,} tokens ({max_context/context_window*100:.1f}% du window)")
    print(f"  Context min utilisé      : {min_context:,} tokens ({min_context/context_window*100:.1f}% du window)")
    print(f"  Context P95              : {p95_context:,.0f} tokens ({p95_context/context_window*100:.1f}% du window)")
    print(f"  Query moyenne            : {avg_query_tokens:.0f} tokens")
    print(f"  Query max (la plus longue) : {max_query_tokens} tokens")

    # Analyse saturation
    reserved_for_response = 2048  # Tokens réservés pour la réponse LLM
    effective_window = context_window - reserved_for_response
    saturation_rate = avg_context / effective_window

    print(f"\n  [WARNING]  ANALYSE SATURATION")
    print(f"  {'-'*76}")
    print(f"  Tokens réservés réponse  : {reserved_for_response:,} tokens")
    print(f"  Context window effectif  : {effective_window:,} tokens")
    print(f"  Taux saturation moyen    : {saturation_rate*100:.1f}%")

    if saturation_rate > 0.9:
        print(f"  [CRITICAL] CRITIQUE : Saturation > 90% ! Risque de troncature contexte")
    elif saturation_rate > 0.7:
        print(f"  [ATTENTION] ATTENTION : Saturation > 70% ! Peu de marge pour réponse longue")
    elif saturation_rate > 0.5:
        print(f"  [OK] OK : Saturation modérée, marge confortable pour réponse")
    else:
        print(f"  [OK] EXCELLENT : Faible saturation, beaucoup de marge")

    # Décomposition contexte moyen
    avg_chunks_tokens = avg_context - system_prompt_tokens - avg_query_tokens
    print(f"\n  [DECOMPOSITION] Décomposition context moyen ({avg_context:.0f} tokens)")
    print(f"  {'-'*76}")
    print(f"  System prompt            : {system_prompt_tokens:,} tokens ({system_prompt_tokens/avg_context*100:.1f}%)")
    print(f"  User query               : {avg_query_tokens:.0f} tokens ({avg_query_tokens/avg_context*100:.1f}%)")
    print(f"  Retrieved chunks         : {avg_chunks_tokens:.0f} tokens ({avg_chunks_tokens/avg_context*100:.1f}%)")
    print(f"  Marge pour réponse       : {context_window - avg_context:.0f} tokens")

    # STATS COMPLÈTES PAR OUVRAGE
    print(f"\n[DOCUMENTS] STATISTIQUES COMPLÈTES PAR OUVRAGE")
    print(f"{'='*80}")
    print(f"{'Rang':<6} {'Document ID':<25} {'Chunks récupérés':>17} {'% du total':>11}")
    print(f"{'-'*80}")

    # Trier par nombre de chunks (décroissant)
    sorted_docs = sorted(all_doc_ids.items(), key=lambda x: x[1], reverse=True)

    total_chunks_retrieved = sum(all_doc_ids.values())

    for rank, (doc_id, count) in enumerate(sorted_docs, 1):
        percentage = count / total_chunks_retrieved * 100
        # Tronquer doc_id si trop long
        doc_id_display = doc_id[:24] if len(doc_id) <= 24 else doc_id[:21] + "..."
        print(f"{rank:<6} {doc_id_display:<25} {count:>17,} {percentage:>10.2f}%")

    print(f"{'-'*80}")
    print(f"{'TOTAL':<32} {total_chunks_retrieved:>17,} {100.0:>10.1f}%")
    print(f"{'-'*80}")
    print(f"Nombre total d'ouvrages distincts : {len(sorted_docs)}")

    # Top 5 chunks individuels
    print(f"\n🔥 Top 5 Chunks Individuels les Plus Utilisés")
    print(f"{'-'*80}")
    top_chunks = tracker.get_top_chunks(k=5)
    for i, chunk in enumerate(top_chunks, 1):
        print(f"  {i}. {chunk['chunk_id'][:30]}... - {chunk['retrieval_count']} utilisations (score: {chunk['avg_score']:.3f})")

    # Recommandations
    print(f"\n💡 RECOMMANDATIONS")
    print(f"{'='*80}")

    if saturation_rate > 0.7:
        print("  [WARNING]  OPTIMISATIONS RECOMMANDÉES :")
        print("  1. Réduire TOP_K_RETRIEVAL (actuellement 50-100 chunks)")
        print("  2. Activer filtrage sémantique post-retrieval")
        print("  3. Utiliser summarization des chunks longs")
        print("  4. Passer en mode PARENT_CONTEXT avec sélection intelligente")
        print("  5. Augmenter context window LLM si modèle le supporte")
    else:
        print("  ✅ Configuration actuelle optimale")
        print("  Contexte bien dimensionné, pas d'optimisation urgente nécessaire")

    print(f"\n📥 EXPORT DONNÉES")
    print(f"{'-'*80}")
    print(f"  → Interface Gradio : Tab 5 'Statistiques Avancées'")
    print(f"  → Export Excel : Onglet 'Export Données'")
    print(f"  → Database SQLite : {analytics_db_path}")

    print(f"\n{'='*80}")
    print(f"✅ MEGA ANALYTICS TERMINÉ")
    print(f"{'='*80}\n")

if __name__ == "__main__":
    main()
