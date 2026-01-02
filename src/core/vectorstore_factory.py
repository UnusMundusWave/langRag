"""Factory pour création vectorstore manager (Qdrant)

Backend unique: Qdrant (ChromaDB supprimé).
"""
import logging
import sys
from pathlib import Path

# Ajout du chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.config import config

logger = logging.getLogger(__name__)


def create_vectorstore_manager(embedding_manager, collection_mode="hierarchical"):
    """Créer vectorstore manager Qdrant

    Args:
        embedding_manager: Instance EmbeddingManager
        collection_mode: "hierarchical" (parent+child) ou "legacy" (single)

    Returns:
        QdrantVectorStoreManager instance

    Example:
        from src.core.vectorstore_factory import create_vectorstore_manager
        vectorstore = create_vectorstore_manager(embedding_mgr, "hierarchical")
    """
    from src.core.vectorstore_manager_qdrant import QdrantVectorStoreManager

    logger.info(f"Creating Qdrant vectorstore manager (mode: {collection_mode})")

    return QdrantVectorStoreManager(
        embedding_manager=embedding_manager,
        collection_mode=collection_mode
    )


# === Test de factory ===
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    from src.core.embedding_manager import EmbeddingManager

    logger.info("=== Test VectorStore Factory ===")
    logger.info(f"Backend: Qdrant ({config.QDRANT_URL})")

    embedding_mgr = EmbeddingManager()
    vectorstore = create_vectorstore_manager(embedding_mgr, "hierarchical")

    logger.info(f"Type créé: {type(vectorstore).__name__}")
    logger.info(f"Mode: {vectorstore.collection_mode}")

    # Vérifier API
    assert hasattr(vectorstore, "add_parent_chunks"), "API incomplète: add_parent_chunks manquant"
    assert hasattr(vectorstore, "add_child_chunks"), "API incomplète: add_child_chunks manquant"
    assert hasattr(vectorstore, "search_children"), "API incomplète: search_children manquant"
    assert hasattr(vectorstore, "get_parent_by_ids"), "API incomplète: get_parent_by_ids manquant"

    logger.info("✓ API compatible validée")
    logger.info("=== Test terminé ===")
