"""Gestion embeddings avec nomic-embed-text-v1.5"""
from typing import List
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from langchain.embeddings.base import Embeddings
import logging
import sys
from pathlib import Path

# Ajout du chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.config import config

logger = logging.getLogger(__name__)


class SentenceTransformerEmbeddings(Embeddings):
    """LangChain Embeddings wrapper for SentenceTransformer

    Required for compatibility with LangChain components like SemanticChunker
    that expect the Embeddings interface (embed_documents, embed_query).
    """

    def __init__(self, model: SentenceTransformer, doc_prefix: str = "", query_prefix: str = ""):
        """Initialize wrapper

        Args:
            model: SentenceTransformer instance
            doc_prefix: Task-specific prefix for documents
            query_prefix: Task-specific prefix for queries
        """
        self.model = model
        self.doc_prefix = doc_prefix
        self.query_prefix = query_prefix

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed documents (LangChain interface)

        Args:
            texts: List of document texts

        Returns:
            List of embeddings (normalized)
        """
        prefixed_texts = [f"{self.doc_prefix}{text}" for text in texts]
        embeddings = self.model.encode(
            prefixed_texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        """Embed query (LangChain interface)

        Args:
            text: Query text

        Returns:
            Query embedding (normalized)
        """
        prefixed_text = f"{self.query_prefix}{text}"
        embedding = self.model.encode(
            [prefixed_text],
            convert_to_numpy=True,
            normalize_embeddings=True
        )[0]
        return embedding.tolist()


class EmbeddingManager:
    """Gestionnaire embeddings avec cache et préfixes task-specific

    nomic-embed-text-v1.5 REQUIERT des préfixes différents pour:
    - Documents: "search_document: <texte>"
    - Queries: "search_query: <texte>"

    Référence: https://huggingface.co/nomic-ai/nomic-embed-text-v1.5
    """

    def __init__(self):
        """Initialiser modèle embeddings

        Télécharge nomic-embed-text-v1.5 (~500MB) si absent du cache.
        Charge en RAM (~500MB) pour toute la session.
        """
        logger.info(f"Initialisation modèle {config.EMBEDDING_MODEL}...")
        logger.info(f"Device: {config.EMBEDDING_DEVICE}")
        logger.info(f"Cache: {config.MODEL_CACHE_DIR}")
        logger.info(f"Workers: {config.EMBEDDING_NUM_WORKERS} threads")

        # Créer cache directory si absent
        config.MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

        # Configurer PyTorch pour utiliser tous les threads logiques
        import torch
        torch.set_num_threads(config.EMBEDDING_NUM_WORKERS)
        logger.info(f"PyTorch threads: {torch.get_num_threads()}")

        # Charger modèle avec cache local
        self.model = SentenceTransformer(
            config.EMBEDDING_MODEL,
            device=config.EMBEDDING_DEVICE,
            cache_folder=str(config.MODEL_CACHE_DIR),
            trust_remote_code=True  # Requis pour certains modèles HuggingFace
        )

        logger.info(f"✓ Modèle chargé - dimension: {config.EMBEDDING_DIMENSION}")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed documents avec préfixe task-specific (passage: pour e5-large)

        Args:
            texts: Liste textes à embedder (chunks)

        Returns:
            Liste embeddings (dimension 1024 pour e5-large)

        Note:
            - Batch encoding automatique (batch_size configuré)
            - Progress bar si >100 documents
        """
        if not texts:
            return []

        # Ajouter préfixe requis pour documents
        prefixed_texts = [f"{config.EMBEDDING_DOC_PREFIX}{text}" for text in texts]

        logger.debug(f"Embedding {len(texts)} documents (batch_size={config.EMBEDDING_BATCH_SIZE}, workers={config.EMBEDDING_NUM_WORKERS})...")

        # Batch encoding avec parallélisation maximale
        # PyTorch utilise automatiquement le nombre de threads configuré via torch.set_num_threads()
        embeddings = self.model.encode(
            prefixed_texts,
            batch_size=config.EMBEDDING_BATCH_SIZE,
            show_progress_bar=len(texts) > 100,
            convert_to_numpy=True,
            normalize_embeddings=True  # Normalisation pour cosine similarity
        )

        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """Embed query avec préfixe task-specific (query: pour e5-large)

        Args:
            query: Question utilisateur

        Returns:
            Embedding (dimension 1024 pour e5-large)

        Note:
            Utiliser embed_query_cached() pour exploiter cache LRU
        """
        prefixed_query = f"{config.EMBEDDING_QUERY_PREFIX}{query}"

        logger.debug(f"Embedding query: '{query[:50]}...'")

        embedding = self.model.encode(
            [prefixed_query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )[0]

        return embedding.tolist()

    @lru_cache(maxsize=1000)
    def embed_query_cached(self, query: str) -> tuple:
        """Version cachée embed_query (immutable tuple pour LRU)

        Exploite RAM massive (64-128GB) pour cache 1000 queries (~6MB).
        Hit rate élevé pour questions récurrentes.

        Args:
            query: Question utilisateur

        Returns:
            Embedding as tuple (pour compatibilité LRU cache)
        """
        embedding = self.embed_query(query)
        return tuple(embedding)

    def get_cache_info(self) -> dict:
        """Statistiques cache LRU

        Returns:
            Dict avec hits, misses, size, maxsize
        """
        info = self.embed_query_cached.cache_info()
        return {
            "hits": info.hits,
            "misses": info.misses,
            "size": info.currsize,
            "maxsize": info.maxsize,
            "hit_rate": info.hits / (info.hits + info.misses) if (info.hits + info.misses) > 0 else 0
        }

    def get_embeddings_model(self) -> SentenceTransformerEmbeddings:
        """Get LangChain-compatible embeddings wrapper

        Returns:
            SentenceTransformerEmbeddings wrapper instance

        Note:
            Required for SemanticChunker which needs LangChain Embeddings interface.
            Returns wrapper that implements embed_documents() and embed_query() methods.
        """
        return SentenceTransformerEmbeddings(
            model=self.model,
            doc_prefix=config.EMBEDDING_DOC_PREFIX,
            query_prefix=config.EMBEDDING_QUERY_PREFIX
        )

    def get_raw_model(self) -> SentenceTransformer:
        """Get raw SentenceTransformer model (for internal use)

        Returns:
            SentenceTransformer model instance
        """
        return self.model


# Test module
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=== Test EmbeddingManager ===\n")

    # Initialisation
    manager = EmbeddingManager()

    # Test embed documents
    docs = ["Artificial intelligence is amazing", "Machine learning uses algorithms"]
    embeddings = manager.embed_documents(docs)
    print(f"✓ Documents embedded: {len(embeddings)} vecteurs de dimension {len(embeddings[0])}")

    # Test embed query
    query = "What is AI?"
    query_emb = manager.embed_query(query)
    print(f"✓ Query embedded: dimension {len(query_emb)}")

    # Test cache
    _ = manager.embed_query_cached(query)
    _ = manager.embed_query_cached(query)  # Hit cache
    cache_stats = manager.get_cache_info()
    print(f"✓ Cache stats: {cache_stats}")

    print("\n=== Test réussi ===")
