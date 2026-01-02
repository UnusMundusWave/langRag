"""Script pour générer données analytics de test

Exécute automatiquement 50 queries variées pour peupler usage_metrics.db
avec des données réalistes pour recherche analytics.

Usage:
    python scripts/populate_analytics_data.py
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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Queries de test variées (astrologie)
TEST_QUERIES = [
    # Planètes personnelles
    "Que signifie le Soleil en Bélier ?",
    "Explique la Lune en Cancer",
    "Analyse Mercure en Gémeaux",
    "Décris Vénus en Taureau",
    "Que représente Mars en Scorpion ?",
    "Interprète le Soleil en Lion",
    "Lune en Poissons signification",
    "Mercure rétrograde effets",
    "Vénus en Balance caractéristiques",
    "Mars en Capricorne énergie",

    # Planètes transpersonnelles
    "Jupiter en Sagittaire expansion",
    "Saturne en Capricorne structure",
    "Uranus en Verseau révolution",
    "Neptune en Poissons spiritualité",
    "Pluton en Scorpion transformation",
    "Jupiter en maison 9",
    "Saturne en maison 10",
    "Uranus aspects innovation",
    "Neptune maison 12 mystique",
    "Pluton pouvoir et contrôle",

    # Aspects
    "Conjonction Soleil Lune",
    "Opposition Mars Saturne",
    "Trigone Vénus Jupiter",
    "Carré Mercure Pluton",
    "Sextile Lune Neptune",
    "Grand trigone signification",
    "T-carré astrologie",
    "Aspects harmoniques",
    "Aspects dissonants difficultés",
    "Conjonction planètes personnelles",

    # Maisons
    "Maison 1 ascendant personnalité",
    "Maison 7 relations partenariat",
    "Maison 10 carrière ambition",
    "Maison 4 foyer famille",
    "Maison 8 transformation mort",
    "Planètes en maison 5 créativité",
    "Maison 11 amitiés projets",
    "Maison 2 argent valeurs",
    "Maison 6 travail santé",
    "Maison 3 communication fratrie",

    # Concepts avancés
    "Nœuds lunaires karma",
    "Chiron blessure guérison",
    "Part de Fortune",
    "Retour de Saturne 29 ans",
    "Progressions secondaires",
    "Transits planétaires",
    "Thème natal interprétation",
    "Synastrie compatibilité",
    "Révolution solaire annuelle",
    "Dominantes planétaires tempérament"
]

def main():
    """Peupler base analytics avec queries de test"""

    logger.info("=== Peuplement données analytics ===")

    # Init composants
    logger.info("Initialisation composants RAG...")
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
    logger.info(f"Database: {analytics_db_path}")

    # Exécuter queries
    logger.info(f"\nExécution de {len(TEST_QUERIES)} queries de test...")

    for i, query in enumerate(TEST_QUERIES, 1):
        try:
            # Alterner modes et k
            mode = "quick" if i % 2 == 0 else "deep"
            k = 50 if mode == "quick" else 100

            # Retrieval
            results = retriever.retrieve(
                query=query,
                k=k,
                profile="astrology"
            )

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

            logger.info(f"✓ [{i}/{len(TEST_QUERIES)}] {mode.upper()}: {query[:50]}... ({len(chunks)} chunks)")

        except Exception as e:
            logger.error(f"✗ Erreur query {i}: {e}")
            continue

    # Stats finales
    logger.info("\n=== Statistiques finales ===")
    stats = tracker.get_usage_stats()

    print(f"\n📊 Données générées :")
    print(f"  - Total requêtes : {stats['total_queries']}")
    print(f"  - Chunks uniques : {stats['unique_chunks_retrieved']}")
    print(f"  - Avg chunks/query : {stats['avg_chunks_per_query']:.1f}")
    print(f"  - Total retrievals : {stats['total_retrievals']}")

    # Coverage
    coverage = tracker.get_coverage_rate(vectorstore)
    print(f"  - Coverage rate : {coverage*100:.2f}%")

    # Top chunks
    top_chunks = tracker.get_top_chunks(k=5)
    print(f"\n🔥 Top 5 chunks utilisés :")
    for i, chunk in enumerate(top_chunks, 1):
        print(f"  {i}. {chunk['chunk_id'][:20]}... - {chunk['retrieval_count']} utilisations (score: {chunk['avg_score']:.3f})")

    print(f"\n✅ Données prêtes pour recherche analytics !")
    print(f"→ Ouvrir interface Gradio → Tab 5 → 'Statistiques Avancées'")

if __name__ == "__main__":
    main()
