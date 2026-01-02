"""Cache TTL pour résultats de recherche vectorielle.

Implémente un cache singleton avec expiration automatique pour
les résultats de recherche vectorielle (search_children).

Usage:
    from src.core.retrieval_cache import RetrievalCache

    cache = RetrievalCache(max_size=500, ttl=3600)

    # Vérifier cache
    cached = cache.get(query_embedding, k=5, filter_dict={"profile": "astrology"})
    if cached:
        return cached

    # Sinon recherche et mise en cache
    results = vectorstore.search_children(...)
    cache.set(query_embedding, k=5, filter_dict, results)
"""
from cachetools import TTLCache
from typing import Optional, Dict, Any, Tuple, List
import hashlib
import json
import logging
import threading

logger = logging.getLogger(__name__)


class RetrievalCache:
    """Cache singleton avec TTL pour search_children().

    Thread-safe avec lock pour accès concurrent.

    Attributes:
        _cache: TTLCache interne
        _hits: Compteur de cache hits
        _misses: Compteur de cache misses
        _lock: Lock pour thread-safety
    """

    _instance: Optional['RetrievalCache'] = None
    _lock = threading.Lock()

    def __new__(cls, max_size: int = 500, ttl: int = 3600):
        """Pattern Singleton thread-safe.

        Args:
            max_size: Nombre maximum d'entrées en cache
            ttl: Time-to-live en secondes (défaut: 1h)
        """
        if cls._instance is None:
            with cls._lock:
                # Double-check locking
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._cache = TTLCache(maxsize=max_size, ttl=ttl)
                    cls._instance._hits = 0
                    cls._instance._misses = 0
                    cls._instance._cache_lock = threading.Lock()
                    logger.info(f"RetrievalCache initialisé (max_size={max_size}, ttl={ttl}s)")
        return cls._instance

    def _make_key(
        self,
        query_embedding: Tuple[float, ...],
        k: int,
        filter_dict: Optional[Dict]
    ) -> str:
        """Génère clé unique: hash(embedding + k + filters).

        Utilise les premiers 20 dims de l'embedding pour réduire
        la taille de la clé tout en maintenant l'unicité.

        Args:
            query_embedding: Vecteur d'embedding (tuple pour hashabilité)
            k: Nombre de résultats demandés
            filter_dict: Filtres de métadonnées

        Returns:
            Hash MD5 de la requête (32 caractères hex)
        """
        # Prendre les 20 premiers dims avec précision réduite
        emb_sample = tuple(round(x, 6) for x in query_embedding[:20])

        data = {
            "emb": emb_sample,
            "k": k,
            "filter": filter_dict
        }

        json_str = json.dumps(data, sort_keys=True)
        return hashlib.md5(json_str.encode()).hexdigest()

    def get(
        self,
        query_embedding: List[float],
        k: int,
        filter_dict: Optional[Dict] = None
    ) -> Optional[Dict]:
        """Récupère résultat du cache si présent.

        Args:
            query_embedding: Vecteur d'embedding de la requête
            k: Nombre de résultats demandés
            filter_dict: Filtres de métadonnées

        Returns:
            Résultats cachés ou None si cache miss
        """
        key = self._make_key(tuple(query_embedding), k, filter_dict)

        with self._cache_lock:
            result = self._cache.get(key)

            if result is not None:
                self._hits += 1
                logger.debug(f"Cache HIT (key={key[:8]}...)")
            else:
                self._misses += 1
                logger.debug(f"Cache MISS (key={key[:8]}...)")

            return result

    def set(
        self,
        query_embedding: List[float],
        k: int,
        filter_dict: Optional[Dict],
        results: Dict[str, Any]
    ) -> None:
        """Stocke résultat en cache.

        Args:
            query_embedding: Vecteur d'embedding de la requête
            k: Nombre de résultats demandés
            filter_dict: Filtres de métadonnées
            results: Résultats à cacher (format ChromaDB-compatible)
        """
        key = self._make_key(tuple(query_embedding), k, filter_dict)

        with self._cache_lock:
            self._cache[key] = results
            logger.debug(f"Cache SET (key={key[:8]}..., size={len(self._cache)})")

    def invalidate(self) -> None:
        """Vide le cache (après ré-indexation).

        À appeler lors de modifications du corpus documentaire.
        """
        with self._cache_lock:
            old_size = len(self._cache)
            self._cache.clear()
            self._hits = 0
            self._misses = 0
            logger.info(f"Cache invalidé ({old_size} entrées supprimées)")

    def stats(self) -> Dict[str, Any]:
        """Retourne statistiques du cache.

        Returns:
            Dict avec hits, misses, hit_rate, size, maxsize
        """
        with self._cache_lock:
            total = self._hits + self._misses
            return {
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total > 0 else 0.0,
                "size": len(self._cache),
                "maxsize": self._cache.maxsize,
                "ttl": self._cache.ttl
            }

    @classmethod
    def reset_instance(cls) -> None:
        """Reset le singleton (pour tests).

        Attention: À utiliser uniquement dans les tests!
        """
        with cls._lock:
            cls._instance = None
            logger.debug("RetrievalCache singleton reset")


# ============================================================================
# Fonction utilitaire
# ============================================================================

def get_retrieval_cache(max_size: int = 500, ttl: int = 3600) -> RetrievalCache:
    """Récupère l'instance du cache de retrieval.

    Factory function pour accès simplifié.

    Args:
        max_size: Taille max du cache
        ttl: Time-to-live en secondes

    Returns:
        Instance singleton du RetrievalCache
    """
    return RetrievalCache(max_size=max_size, ttl=ttl)


# ============================================================================
# Test Module
# ============================================================================

if __name__ == "__main__":
    import numpy as np

    print("=== Test RetrievalCache ===\n")

    # Reset pour test propre
    RetrievalCache.reset_instance()

    # Créer cache avec TTL court pour test
    cache = RetrievalCache(max_size=100, ttl=60)

    # Simuler embedding
    embedding = np.random.rand(1024).tolist()

    # Test cache miss
    result = cache.get(embedding, k=5, filter_dict={"profile": "astrology"})
    print(f"Premier accès (miss): {result}")

    # Stocker résultat
    fake_results = {
        "documents": [["doc1", "doc2"]],
        "metadatas": [[{"source": "test.pdf"}]],
        "distances": [[0.1, 0.2]]
    }
    cache.set(embedding, k=5, filter_dict={"profile": "astrology"}, results=fake_results)

    # Test cache hit
    result = cache.get(embedding, k=5, filter_dict={"profile": "astrology"})
    print(f"Deuxième accès (hit): {result is not None}")

    # Stats
    stats = cache.stats()
    print(f"\nStatistiques: {stats}")

    # Test invalidation
    cache.invalidate()
    print(f"\nAprès invalidation: {cache.stats()}")

    print("\n=== Test terminé ===")
