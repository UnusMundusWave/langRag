"""CLI ingestion documents dans ChromaDB"""
import argparse
import logging
from pathlib import Path
import sys

# Ajout chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager
from src.ingestion.document_loader import DocumentLoader
from src.ingestion.text_splitter import TextSplitterManager
from src.ingestion.indexer import IngestionPipeline
from src.ingestion.adaptive_splitter import AdaptiveTextSplitter
from src.ingestion.chunk_config import ChunkConfig, get_config_filename
from src.ingestion.llm_analyzer import LLMDocumentAnalyzer
from src.ingestion.semantic_chunking_sota import SemanticChunkerSOTA
from typing import Any

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def ingest_with_semantic_chunking(
    input_path: Path,
    profile: str,
    vectorstore: Any,
    embedding_manager: 'EmbeddingManager',
    batch_size: int,
    recursive: bool
) -> dict:
    """Ingest documents using SOTA semantic chunking (SYSTÉMATIQUE)

    Args:
        input_path: Directory or file to ingest
        profile: Target profile
        vectorstore: instance
        embedding_manager: EmbeddingManager for semantic similarity
        batch_size: Batch size for vectorstore indexing
        recursive: Scan subdirectories

    Returns:
        Stats dictionary
    """
    loader = DocumentLoader()

    # CHUNKING SÉMANTIQUE SOTA (systématique)
    semantic_chunker = SemanticChunkerSOTA(
        embedding_manager=embedding_manager,
        llm_client=None
    )

    # Load documents
    logger.info(f"Loading documents from {input_path}...")
    if input_path.is_dir():
        documents = loader.load_directory(input_path, recursive=recursive)
    else:
        documents = loader.load_document(input_path)

    if not documents:
        logger.warning("No documents loaded")
        return {
            "status": "error",
            "message": "No documents loaded",
            "documents_loaded": 0,
            "parents_created": 0,
            "children_created": 0,
            "profile": profile
        }

    logger.info(f"Loaded {len(documents)} document(s)")

    # CHUNKING SÉMANTIQUE avec détection de format (MD/EPUB/PDF/TXT)
    logger.info("Chunking sémantique SOTA en cours...")
    parent_chunks, child_chunks = semantic_chunker.chunk_with_format_detection(
        documents=documents,
        profile=profile
    )

    logger.info(
        f"Chunking sémantique terminé: "
        f"{len(parent_chunks)} parents, {len(child_chunks)} children "
        f"(ratio 1:{len(child_chunks)/max(len(parent_chunks), 1):.1f})"
    )

    # Enrich metadata with profile
    for chunk in parent_chunks:
        chunk.metadata["profile"] = profile
    for chunk in child_chunks:
        chunk.metadata["profile"] = profile

    # Convert to vectorstore format - PARENTS
    import uuid
    parent_texts = []
    parent_metas = []
    parent_ids = []

    for parent in parent_chunks:
        parent_texts.append(parent.page_content)
        parent_metas.append(parent.metadata)
        parent_ids.append(parent.metadata["parent_id"])

    # Convert to vectorstore format - CHILDREN
    child_texts = []
    child_metas = []
    child_ids = []

    for child in child_chunks:
        child_texts.append(child.page_content)
        child_metas.append(child.metadata)
        child_ids.append(str(uuid.uuid4()))

    # Index HIERARCHICAL: Parents + Children
    logger.info(f"Indexing hierarchical chunks to vectorstore...")

    # Index parents
    logger.info(f"  Indexing {len(parent_texts)} parent chunks...")
    for i in range(0, len(parent_texts), batch_size):
        batch_texts = parent_texts[i:i+batch_size]
        batch_metas = parent_metas[i:i+batch_size]
        batch_ids = parent_ids[i:i+batch_size]

        vectorstore.add_parent_chunks(batch_texts, batch_metas, batch_ids)

    # Index children
    logger.info(f"  Indexing {len(child_texts)} child chunks...")
    for i in range(0, len(child_texts), batch_size):
        batch_texts = child_texts[i:i+batch_size]
        batch_metas = child_metas[i:i+batch_size]
        batch_ids = child_ids[i:i+batch_size]

        vectorstore.add_child_chunks(batch_texts, batch_metas, batch_ids)

    return {
        "status": "success",
        "documents_loaded": len(documents),
        "parents_created": len(parent_chunks),
        "children_created": len(child_chunks),
        "chunks_created": len(parent_chunks) + len(child_chunks),  # Total
        "profile": profile
    }


def main():
    """Point d'entrée CLI ingestion"""

    # === Arguments CLI ===
    parser = argparse.ArgumentParser(
        description="Ingestion documents dans ChromaDB pour système RAG local",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples d'usage:
  # Ingestion basique
  python scripts/ingest_documents.py --input data/raw/demo --profile generic

  # Ingestion avec reset collection
  python scripts/ingest_documents.py --input data/raw/demo --profile lawyer --reset

  # Ingestion fichier unique
  python scripts/ingest_documents.py --input data/raw/demo/doc.pdf --profile engineer
        """
    )

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Chemin répertoire ou fichier documents (ex: data/raw/demo)"
    )

    parser.add_argument(
        "--profile",
        type=str,
        default="generic",
        choices=["generic", "lawyer", "psychologist", "engineer", "journalist", "astrologer", "shamanic_healing"],
        help="Profil métier (défaut: generic)"
    )

    parser.add_argument(
        "--reset",
        action="store_true",
        help="Réinitialiser collection ChromaDB avant ingestion (DANGER)"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Taille batches ingestion (défaut: 100)"
    )

    parser.add_argument(
        "--recursive",
        action="store_true",
        default=True,
        help="Scanner sous-dossiers (défaut: True)"
    )

    # REMOVED: --use-adaptive-chunking (now ALWAYS uses semantic chunking)

    args = parser.parse_args()

    # === Validation input ===
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Chemin introuvable: {input_path}")
        print(f"\nERREUR: Le chemin '{input_path}' n'existe pas.")
        return 1

    # === Affichage configuration ===
    print("=" * 60)
    print("  INGESTION DOCUMENTS - Système RAG Local")
    print("=" * 60)
    print(f"Input:        {input_path}")
    print(f"Type:         {'Répertoire' if input_path.is_dir() else 'Fichier'}")
    print(f"Profil:       {args.profile}")
    print(f"Chunking:     SÉMANTIQUE SOTA (systématique)")
    print(f"              - Breakpoints dynamiques (E5-large)")
    print(f"              - Détection format (MD/EPUB/PDF/TXT)")
    print(f"              - Hiérarchique (parents + children)")
    print(f"Batch size:   {args.batch_size}")
    print(f"Reset:        {'OUI (⚠️  SUPPRESSION COLLECTION)' if args.reset else 'Non'}")
    print("=" * 60)
    print()

    # === Confirmation reset ===
    if args.reset:
        print("⚠️  ATTENTION: Reset collection supprime TOUS les documents existants!")
        confirmation = input("Confirmer reset ? (OUI pour continuer) : ")
        if confirmation != "OUI":
            print("ANNULE.")
            return 0
        print()

    # === Initialisation composants ===
    print("[1/5] Initialisation composants...")
    try:
        embedding_manager = EmbeddingManager()
        vectorstore = create_vectorstore_manager(embedding_manager)
        loader = DocumentLoader()
        splitter = TextSplitterManager()
        pipeline = IngestionPipeline(vectorstore, loader, splitter)
        print("OK - Composants initialises\n")
    except Exception as e:
        logger.error(f"Erreur initialisation: {e}", exc_info=True)
        print(f"\nERREUR initialisation composants: {e}")
        return 1

    # === Reset si demandé ===
    if args.reset:
        print("[2/5] Reset collection ChromaDB...")
        try:
            vectorstore.reset_collection()
            # Recréer vectorstore
            vectorstore = create_vectorstore_manager(embedding_manager)
            print("OK - Collection reinitialisee\n")
        except Exception as e:
            logger.error(f"Erreur reset: {e}", exc_info=True)
            print(f"\nERREUR reset: {e}")
            return 1
    else:
        print("[2/5] Skip reset (collection existante préservée)\n")

    # === Ingestion ===
    print("[3/5] Ingestion documents avec chunking sémantique SOTA...")
    try:
        # TOUJOURS utiliser le chunking sémantique SOTA
        stats = ingest_with_semantic_chunking(
            input_path=input_path,
            profile=args.profile,
            vectorstore=vectorstore,
            embedding_manager=embedding_manager,
            batch_size=args.batch_size,
            recursive=args.recursive
        )

        if stats["status"] == "error":
            print(f"\nERREUR ingestion: {stats.get('message', 'unknown')}")
            return 1

        print("\nOK - Ingestion terminee\n")

    except Exception as e:
        logger.error(f"Erreur ingestion: {e}", exc_info=True)
        print(f"\nERREUR ingestion: {e}")
        return 1

    # === Vérification ===
    print("[4/5] Vérification collection...")
    collection_stats = vectorstore.get_collection_stats()
    print(f"OK - Collection: {collection_stats['document_count']} chunks totaux\n")

    # === Rapport final ===
    print("=" * 60)
    print("  RAPPORT INGESTION - CHUNKING SÉMANTIQUE SOTA")
    print("=" * 60)
    print(f"Status:           OK - {stats['status'].upper()}")
    print(f"Documents:        {stats['documents_loaded']} page(s) chargée(s)")
    print(f"Parents créés:    {stats['parents_created']}")
    print(f"Children créés:   {stats['children_created']}")
    print(f"Total chunks:     {stats['chunks_created']} (ratio 1:{stats['children_created']/max(stats['parents_created'],1):.1f})")
    print(f"Profil:           {stats['profile']}")
    print(f"Collection total: {collection_stats['document_count']} chunks")
    print("=" * 60)
    print()
    print("OK - Ingestion reussie!")
    print()
    print("Prochaines étapes:")
    print("  1. Lancer query RAG:")
    print(f"     python scripts/query_rag.py --profile {args.profile}")
    print()

    return 0


if __name__ == "__main__":
    exit(main())
