"""Script pour générer données analytics AVEC génération LLM

Exécute queries complètes (retrieval + génération) pour tester pipeline end-to-end.
ATTENTION: Lent (~20-30 min pour 50 queries) car génération LLM.

Usage:
    python scripts/populate_analytics_with_llm.py [--queries 20]
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager
from src.core.docstore_manager import DocStoreManager
from src.core.retriever_manager import SovereignRetriever, RetrievalMode
from src.core.llm_client import LMStudioClient
from src.graphs.profiles.astrology_graph import AstrologyGraph
from src.analytics.rag_analytics import UsageTracker
import logging
import argparse
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Queries de test (échantillon)
TEST_QUERIES = [
    # Planètes personnelles
    "Que signifie le Soleil en Bélier ?",
    "Explique la Lune en Cancer",
    "Analyse Mercure en Gémeaux",
    "Décris Vénus en Taureau",
    "Que représente Mars en Scorpion ?",

    # Planètes transpersonnelles
    "Jupiter en Sagittaire expansion",
    "Saturne en Capricorne structure",
    "Uranus en Verseau révolution",
    "Neptune en Poissons spiritualité",
    "Pluton en Scorpion transformation",

    # Aspects
    "Conjonction Soleil Lune",
    "Opposition Mars Saturne",
    "Trigone Vénus Jupiter",
    "Carré Mercure Pluton",
    "Sextile Lune Neptune",

    # Maisons
    "Maison 1 ascendant personnalité",
    "Maison 7 relations partenariat",
    "Maison 10 carrière ambition",
    "Maison 4 foyer famille",
    "Maison 8 transformation mort",

    # Concepts avancés
    "Nœuds lunaires karma",
    "Chiron blessure guérison",
    "Retour de Saturne 29 ans",
    "Transits planétaires",
    "Thème natal interprétation",

    # Astrologie chamanique
    "Lune noire Lilith pouvoir féminin",
    "Chiron blessure chamanique",
    "Neptune mysticisme channeling",
    "Pluton mort renaissance initiation",
    "Uranus éveil kundalini",

    # Astrologie pratique
    "Saturne maître initiation",
    "Nœud nord destinée spirituelle",
    "Maison 12 inconscient collectif",
    "Aspects Neptuniens médiumnité",
    "Lune en Scorpion intensité psychique",

    # Synastrie
    "Synastrie compatibilité amoureuse",
    "Aspects de Vénus en synastrie",
    "Lune Mars en synastrie",
    "Compatibilité éléments signes",
    "Aspects dissonants en couple",

    # Prédictif
    "Progressions secondaires",
    "Révolution solaire annuelle",
    "Transits de Saturne",
    "Jupiter transit expansion",
    "Éclipses signification",

    # Ésotérique
    "Part de Fortune prospérité",
    "Vertex destinée karmique",
    "Lilith noire sexualité",
    "Lune Noire en maisons",
    "Aspects karmiques thème natal"
]

def main():
    """Peupler base analytics avec queries + génération LLM"""

    parser = argparse.ArgumentParser(description="Populate analytics with LLM generation")
    parser.add_argument("--queries", type=int, default=20, help="Nombre de queries à exécuter (défaut: 20)")
    args = parser.parse_args()

    num_queries = min(args.queries, len(TEST_QUERIES))

    logger.info("=== Peuplement données analytics AVEC LLM ===")
    logger.info(f"Nombre de queries : {num_queries}")
    logger.info(f"Durée estimée : {num_queries * 40} secondes (~{num_queries * 40 / 60:.1f} minutes)")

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
    llm_client = LMStudioClient(verbose=False)  # Désactiver verbose pour ne pas polluer logs
    astrology_graph = AstrologyGraph(retriever=retriever, llm_client=llm_client)

    # Init tracker
    analytics_db_path = config.PROJECT_ROOT / "data" / "analytics" / "usage_metrics.db"
    tracker = UsageTracker(db_path=analytics_db_path)

    logger.info(f"✓ Composants initialisés")
    logger.info(f"Database: {analytics_db_path}")

    # Exécuter queries
    logger.info(f"\n🚀 Exécution de {num_queries} queries avec génération LLM...\n")

    start_time = datetime.now()
    success_count = 0
    error_count = 0

    for i, query in enumerate(TEST_QUERIES[:num_queries], 1):
        try:
            logger.info(f"[{i}/{num_queries}] Query: {query[:60]}...")

            # Alterner modes Quick/Deep
            if i % 2 == 0:
                # Mode Quick
                result = astrology_graph.quick_query(
                    question=query,
                    birth_data={},
                    chart_elements={}
                )
            else:
                # Mode Deep
                result = astrology_graph.query(
                    question=query,
                    birth_data={},
                    chart_elements={}
                )

            # Tracking automatique via astrology_graph (retrieved_chunks dans result)
            # Mais on log manuellement pour être sûr
            if result.get("retrieved_chunks"):
                tracker.log_retrieval(
                    query=query,
                    results=result["retrieved_chunks"],
                    profile="astrology",
                    mode="quick" if i % 2 == 0 else "deep"
                )

            answer_preview = result.get("answer", "")[:80]
            logger.info(f"✓ Réponse générée: {answer_preview}...\n")

            success_count += 1

        except Exception as e:
            logger.error(f"✗ Erreur query {i}: {e}\n")
            error_count += 1
            continue

    elapsed = (datetime.now() - start_time).total_seconds()

    # Stats finales
    logger.info("\n" + "="*60)
    logger.info("=== Statistiques finales ===")
    logger.info("="*60)

    stats = tracker.get_usage_stats()

    print(f"\n📊 Données générées :")
    print(f"  - Total requêtes : {stats['total_queries']}")
    print(f"  - Queries réussies : {success_count}")
    print(f"  - Queries échouées : {error_count}")
    print(f"  - Chunks uniques : {stats['unique_chunks_retrieved']}")
    print(f"  - Avg chunks/query : {stats['avg_chunks_per_query']:.1f}")
    print(f"  - Total retrievals : {stats['total_retrievals']}")

    # Coverage
    coverage = tracker.get_coverage_rate(vectorstore)
    print(f"  - Coverage rate : {coverage*100:.2f}%")

    # Temps
    print(f"\n⏱️  Temps d'exécution :")
    print(f"  - Total : {elapsed:.1f} secondes ({elapsed/60:.1f} minutes)")
    print(f"  - Moyenne/query : {elapsed/num_queries:.1f} secondes")

    # Top chunks
    top_chunks = tracker.get_top_chunks(k=5)
    print(f"\n🔥 Top 5 chunks utilisés :")
    for i, chunk in enumerate(top_chunks, 1):
        print(f"  {i}. {chunk['chunk_id'][:20]}... - {chunk['retrieval_count']} utilisations (score: {chunk['avg_score']:.3f})")

    print(f"\n✅ Pipeline complet testé avec LLM !")
    print(f"→ Logs prompts LLM sauvegardés dans: data/logs/prompts/")
    print(f"→ Ouvrir interface Gradio → Tab 5 → 'Statistiques Avancées'")

if __name__ == "__main__":
    main()
