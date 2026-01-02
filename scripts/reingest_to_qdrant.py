"""Ré-ingestion complète vers Qdrant (mode hiérarchique)

Script de migration ChromaDB → Qdrant via ré-ingestion documents sources.
Utilise semantic chunking SOTA (parent-child) + monitoring détaillé.

Usage:
  # Ré-ingestion complète avec reset
  python scripts/reingest_to_qdrant.py --reset

  # Profils spécifiques
  python scripts/reingest_to_qdrant.py --profiles astrology shamanic_healing

  # Sans reset (ajout incrémental)
  python scripts/reingest_to_qdrant.py

Performance attendue:
  - ChromaDB: 35 minutes pour 44k vecteurs
  - Qdrant: 3-7 minutes (5-10x plus rapide)
"""
import argparse
import logging
import time
from pathlib import Path
import sys
from datetime import datetime

# Ajout chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager
from src.ingestion.document_loader import DocumentLoader
from src.ingestion.semantic_chunking_sota import SemanticChunkerSOTA

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def check_qdrant_connection(client):
    """Vérifier que Qdrant est accessible

    Args:
        client: QdrantClient instance

    Returns:
        bool: True si connexion OK

    Raises:
        ConnectionError si Qdrant inaccessible
    """
    try:
        collections = client.get_collections()
        logger.info(f"✓ Qdrant accessible ({len(collections.collections)} collections)")
        return True
    except Exception as e:
        raise ConnectionError(
            f"Impossible de se connecter à Qdrant ({config.QDRANT_URL}). "
            f"Vérifiez que Docker est démarré: docker-compose up -d. "
            f"Erreur: {e}"
        )


def scan_profiles(data_dir: Path) -> dict:
    """Scanner data/raw/ pour détecter profils disponibles

    Args:
        data_dir: Chemin data/raw/

    Returns:
        Dict {profile_name: {path: Path, file_count: int}}

    Example:
        {
            "astrology": {
                "path": Path("data/raw/astrology"),
                "file_count": 15
            },
            "shamanic_healing": {
                "path": Path("data/raw/shamanic"),
                "file_count": 8
            }
        }
    """
    profiles = {}

    # Profils connus (correspondant à config.AVAILABLE_PROFILES)
    known_profiles = [
        "generic",
        "lawyer",
        "psychologist",
        "engineer",
        "journalist",
        "astrologer",  # Alias pour astrology
        "shamanic_healing"
    ]

    # Scanner chaque sous-dossier de data/raw/
    if not data_dir.exists():
        logger.warning(f"Répertoire {data_dir} introuvable")
        return profiles

    for item in data_dir.iterdir():
        if item.is_dir():
            # Normaliser nom (astrology = astrologer)
            profile_name = item.name.lower()
            if profile_name == "astro":
                profile_name = "astrologer"
            elif profile_name == "shamanic":
                profile_name = "shamanic_healing"

            # Compter fichiers supportés
            file_count = 0
            for ext in [".pdf", ".epub", ".txt", ".md"]:
                file_count += len(list(item.glob(f"**/*{ext}")))

            if file_count > 0:
                profiles[profile_name] = {
                    "path": item,
                    "file_count": file_count
                }

    return profiles


def ingest_profile(
    profile_name: str,
    profile_path: Path,
    vectorstore,
    embedding_manager,
    document_loader,
    semantic_chunker
) -> dict:
    """Ingérer documents d'un profil vers Qdrant

    Args:
        profile_name: Nom profil (ex: "astrology")
        profile_path: Chemin documents (ex: data/raw/astrology)
        vectorstore: QdrantVectorStoreManager (mode hiérarchique)
        embedding_manager: EmbeddingManager instance
        document_loader: DocumentLoader instance
        semantic_chunker: SemanticChunkerSOTA instance

    Returns:
        Dict stats:
            - documents_loaded: Nombre fichiers chargés
            - parent_count: Nombre parent chunks créés
            - child_count: Nombre child chunks créés
            - duration_seconds: Durée totale
            - vectors_per_second: Throughput
    """
    logger.info(f"\n{'=' * 70}")
    logger.info(f"  INGESTION PROFIL: {profile_name}")
    logger.info(f"{'=' * 70}")
    logger.info(f"Source: {profile_path}")

    start_time = time.time()

    # === 1. LOAD DOCUMENTS ===
    logger.info("\n[1/3] Chargement documents...")
    documents = document_loader.load_directory(profile_path, recursive=True)

    if not documents:
        logger.warning(f"Aucun document trouvé dans {profile_path}")
        return {
            "documents_loaded": 0,
            "parent_count": 0,
            "child_count": 0,
            "duration_seconds": 0,
            "vectors_per_second": 0
        }

    logger.info(f"✓ {len(documents)} documents chargés")

    # === 2. SEMANTIC CHUNKING (PARENT + CHILD) ===
    logger.info("\n[2/3] Chunking sémantique (parent-child)...")

    chunk_start = time.time()

    parent_texts = []
    parent_metas = []
    parent_ids = []

    child_texts = []
    child_metas = []
    child_ids = []

    # Chunking par document
    for doc_idx, document in enumerate(documents):
        # Détection format (MD/EPUB/PDF)
        try:
            parents, children = semantic_chunker.chunk_with_format_detection(
                documents=[document],
                profile=profile_name
            )

            # Agréger
            if parents:
                parent_texts.extend(parents["texts"])
                parent_metas.extend(parents["metadatas"])
                parent_ids.extend(parents["ids"])

            if children:
                child_texts.extend(children["texts"])
                child_metas.extend(children["metadatas"])
                child_ids.extend(children["ids"])

            logger.info(
                f"  Doc {doc_idx+1}/{len(documents)}: "
                f"{len(parents['texts']) if parents else 0} parents, "
                f"{len(children['texts']) if children else 0} children"
            )

        except Exception as e:
            logger.error(f"Erreur chunking document {doc_idx+1}: {e}")
            continue

    chunk_duration = time.time() - chunk_start

    logger.info(f"✓ Chunking terminé en {chunk_duration:.1f}s")
    logger.info(f"  Parents: {len(parent_texts)}")
    logger.info(f"  Children: {len(child_texts)}")

    if len(parent_texts) == 0 and len(child_texts) == 0:
        logger.warning("Aucun chunk créé, abandon ingestion")
        return {
            "documents_loaded": len(documents),
            "parent_count": 0,
            "child_count": 0,
            "duration_seconds": time.time() - start_time,
            "vectors_per_second": 0
        }

    # === 3. INDEXATION QDRANT ===
    logger.info("\n[3/3] Indexation Qdrant (batch + parallel)...")

    index_start = time.time()

    # Insertion parents
    if len(parent_texts) > 0:
        logger.info(f"→ Indexation {len(parent_texts)} parents...")
        vectorstore.add_parent_chunks(
            chunks=parent_texts,
            metadatas=parent_metas,
            parent_ids=parent_ids
        )

    # Insertion children
    if len(child_texts) > 0:
        logger.info(f"→ Indexation {len(child_texts)} children...")
        vectorstore.add_child_chunks(
            chunks=child_texts,
            metadatas=child_metas,
            child_ids=child_ids
        )

    index_duration = time.time() - index_start
    total_duration = time.time() - start_time
    total_vectors = len(parent_texts) + len(child_texts)
    vectors_per_sec = total_vectors / total_duration if total_duration > 0 else 0

    # Stats finales
    logger.info(f"\n{'=' * 70}")
    logger.info(f"  PROFIL {profile_name.upper()} - TERMINÉ")
    logger.info(f"{'=' * 70}")
    logger.info(f"Documents:        {len(documents)}")
    logger.info(f"Parents indexés:  {len(parent_texts)}")
    logger.info(f"Children indexés: {len(child_texts)}")
    logger.info(f"Total vecteurs:   {total_vectors}")
    logger.info(f"")
    logger.info(f"Durée chunking:   {chunk_duration:.1f}s")
    logger.info(f"Durée indexation: {index_duration:.1f}s")
    logger.info(f"Durée totale:     {total_duration:.1f}s")
    logger.info(f"Throughput:       {vectors_per_sec:.0f} vecteurs/s")
    logger.info(f"{'=' * 70}\n")

    return {
        "documents_loaded": len(documents),
        "parent_count": len(parent_texts),
        "child_count": len(child_texts),
        "duration_seconds": total_duration,
        "vectors_per_second": vectors_per_sec
    }


def verify_ingestion(vectorstore):
    """Vérifier counts post-ingestion

    Args:
        vectorstore: QdrantVectorStoreManager

    Returns:
        Dict {parent_count, child_count}
    """
    parent_count = vectorstore.client.count("parent_chunks").count
    child_count = vectorstore.client.count("child_chunks").count

    logger.info(f"\n{'=' * 70}")
    logger.info(f"  VÉRIFICATION FINALE")
    logger.info(f"{'=' * 70}")
    logger.info(f"Parent chunks totaux:  {parent_count:,}")
    logger.info(f"Child chunks totaux:   {child_count:,}")
    logger.info(f"Total vecteurs Qdrant: {parent_count + child_count:,}")
    logger.info(f"{'=' * 70}\n")

    return {
        "parent_count": parent_count,
        "child_count": child_count
    }


def run_performance_test(vectorstore, embedding_manager):
    """Test rapide de recherche post-ingestion

    Args:
        vectorstore: QdrantVectorStoreManager
        embedding_manager: EmbeddingManager

    Returns:
        Dict {query_latency_ms, results_count}
    """
    test_query = "What are the key concepts?"

    logger.info(f"\n{'=' * 70}")
    logger.info(f"  TEST PERFORMANCE RECHERCHE")
    logger.info(f"{'=' * 70}")
    logger.info(f"Query: '{test_query}'")

    start = time.time()

    try:
        results = vectorstore.search_children(test_query, k=5)
        latency_ms = (time.time() - start) * 1000
        results_count = len(results.get("documents", [[]])[0])

        logger.info(f"✓ Recherche réussie")
        logger.info(f"  Latence:   {latency_ms:.1f}ms")
        logger.info(f"  Résultats: {results_count}")
        logger.info(f"{'=' * 70}\n")

        return {
            "query_latency_ms": latency_ms,
            "results_count": results_count
        }

    except Exception as e:
        logger.error(f"Erreur test recherche: {e}")
        return {
            "query_latency_ms": -1,
            "results_count": 0
        }


def main():
    """Point d'entrée CLI"""

    parser = argparse.ArgumentParser(
        description="Ré-ingestion complète vers Qdrant (mode hiérarchique)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples:
  # Ré-ingestion complète avec reset
  python scripts/reingest_to_qdrant.py --reset

  # Profils spécifiques
  python scripts/reingest_to_qdrant.py --profiles astrology shamanic_healing

  # Sans reset (ajout incrémental)
  python scripts/reingest_to_qdrant.py

Configuration requise:
  - Docker Qdrant actif: docker-compose up -d
  - config.VECTORSTORE_BACKEND peut rester "chromadb" (factory gère switch)
        """
    )

    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset collections Qdrant avant ingestion (SUPPRIME données existantes)"
    )

    parser.add_argument(
        "--profiles",
        nargs="+",
        help="Profils à ingérer (défaut: tous les profils détectés dans data/raw/)"
    )

    args = parser.parse_args()

    # === BANNER ===
    print("\n" + "=" * 70)
    print("  RÉ-INGESTION VERS QDRANT (Mode Hiérarchique)")
    print("=" * 70)
    print(f"Qdrant URL:    {config.QDRANT_URL}")
    print(f"HNSW:          m={config.QDRANT_HNSW_M}, ef_construct={config.QDRANT_HNSW_EF_CONSTRUCT}")
    print(f"Monitoring:    {'Activé' if config.QDRANT_ENABLE_METRICS else 'Désactivé'}")
    print(f"Reset:         {'OUI (WARNING!)' if args.reset else 'Non (ajout incrémental)'}")
    print("=" * 70)
    print()

    # Confirmation si reset
    if args.reset:
        print("⚠️  WARNING: Reset va SUPPRIMER toutes les données Qdrant existantes!")
        confirmation = input("Continuer? (oui/non): ")
        if confirmation.lower() != "oui":
            print("Annulé.")
            return 0
        print()

    # === 1. INITIALISATION ===
    logger.info("[1/5] Initialisation composants...")

    try:
        # Embedding manager
        embedding_manager = EmbeddingManager()

        # Vectorstore: FORCER Qdrant via factory
        # Temporairement override config si nécessaire
        original_backend = config.VECTORSTORE_BACKEND
        config.VECTORSTORE_BACKEND = "qdrant"  # Force Qdrant mode

        vectorstore = create_vectorstore_manager(
            embedding_manager,
            collection_mode="hierarchical"
        )

        # Restaurer backend original (pour logs)
        config.VECTORSTORE_BACKEND = original_backend

        # Document loader & semantic chunker
        document_loader = DocumentLoader()
        semantic_chunker = SemanticChunkerSOTA(
            embedding_manager=embedding_manager,
            llm_client=None  # Pas de LLM pour analyse (utilise defaults)
        )

        # Vérifier connexion Qdrant
        check_qdrant_connection(vectorstore.client)

        logger.info("✓ Composants initialisés\n")

    except Exception as e:
        logger.error(f"Erreur initialisation: {e}", exc_info=True)
        print(f"\n[ERROR] {e}")
        return 1

    # === 2. RESET (SI DEMANDÉ) ===
    if args.reset:
        logger.info("[2/5] Reset collections Qdrant...")

        try:
            vectorstore.reset_collections()
            logger.info("✓ Collections Qdrant réinitialisées\n")

        except Exception as e:
            logger.error(f"Erreur reset: {e}", exc_info=True)
            print(f"\n[ERROR] Reset échoué: {e}")
            return 1
    else:
        logger.info("[2/5] Pas de reset (ajout incrémental)\n")

    # === 3. SCAN PROFILS ===
    logger.info("[3/5] Scan profils disponibles...")

    raw_data_dir = config.RAW_DATA_DIR
    available_profiles = scan_profiles(raw_data_dir)

    if not available_profiles:
        logger.error(f"Aucun profil trouvé dans {raw_data_dir}")
        print(f"\n[ERROR] Aucun document trouvé dans {raw_data_dir}")
        print("  Créez des sous-dossiers: data/raw/astrology/, data/raw/shamanic/, etc.")
        return 1

    # Filtrer profils si spécifiés
    if args.profiles:
        requested = set(args.profiles)
        available_profiles = {
            k: v for k, v in available_profiles.items()
            if k in requested
        }

        if not available_profiles:
            logger.error(f"Profils demandés introuvables: {args.profiles}")
            print(f"\n[ERROR] Profils introuvables: {args.profiles}")
            print(f"  Profils disponibles: {list(scan_profiles(raw_data_dir).keys())}")
            return 1

    logger.info(f"✓ {len(available_profiles)} profil(s) détecté(s)")
    for profile_name, info in available_profiles.items():
        logger.info(f"  - {profile_name:20s}: {info['file_count']:3d} fichier(s)")
    print()

    # === 4. INGESTION PAR PROFIL ===
    logger.info("[4/5] Ré-ingestion profils...")

    global_start = time.time()
    total_stats = {
        "documents": 0,
        "parents": 0,
        "children": 0
    }

    for profile_name, info in available_profiles.items():
        try:
            stats = ingest_profile(
                profile_name=profile_name,
                profile_path=info["path"],
                vectorstore=vectorstore,
                embedding_manager=embedding_manager,
                document_loader=document_loader,
                semantic_chunker=semantic_chunker
            )

            total_stats["documents"] += stats["documents_loaded"]
            total_stats["parents"] += stats["parent_count"]
            total_stats["children"] += stats["child_count"]

        except Exception as e:
            logger.error(f"Erreur ingestion profil {profile_name}: {e}", exc_info=True)
            print(f"\n[ERROR] Profil {profile_name} échoué: {e}")
            continue

    global_duration = time.time() - global_start

    # === 5. VÉRIFICATION ===
    logger.info("[5/5] Vérification finale...")

    final_counts = verify_ingestion(vectorstore)

    # Test performance
    perf_test = run_performance_test(vectorstore, embedding_manager)

    # === STATS GLOBALES ===
    total_vectors = total_stats["parents"] + total_stats["children"]
    global_throughput = total_vectors / global_duration if global_duration > 0 else 0

    print("\n" + "=" * 70)
    print("  RÉ-INGESTION TERMINÉE")
    print("=" * 70)
    print(f"Profils ingérés:      {len(available_profiles)}")
    print(f"Documents totaux:     {total_stats['documents']}")
    print(f"Parents indexés:      {total_stats['parents']:,}")
    print(f"Children indexés:     {total_stats['children']:,}")
    print(f"Total vecteurs:       {total_vectors:,}")
    print()
    print(f"Durée totale:         {global_duration:.1f}s ({global_duration/60:.1f} min)")
    print(f"Throughput global:    {global_throughput:.0f} vecteurs/s")
    print()
    print(f"Qdrant vérification:")
    print(f"  - Parents:          {final_counts['parent_count']:,}")
    print(f"  - Children:         {final_counts['child_count']:,}")
    print()
    print(f"Test recherche:")
    print(f"  - Latence:          {perf_test['query_latency_ms']:.1f}ms")
    print(f"  - Résultats:        {perf_test['results_count']}")
    print("=" * 70)
    print()

    # === PROCHAINES ÉTAPES ===
    print("Prochaines étapes:")
    print("  1. Basculer vers Qdrant en production:")
    print("     → Éditer config/config.py: VECTORSTORE_BACKEND = 'qdrant'")
    print()
    print("  2. Tester queries:")
    print("     → python scripts/query_rag.py --question 'Test query' --profile astrology")
    print()
    print("  3. Benchmarking ChromaDB vs Qdrant:")
    print("     → python scripts/benchmark_vectorstore.py")
    print()
    print("  4. Interface web:")
    print("     → http://localhost:6333/dashboard (Qdrant UI)")
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
