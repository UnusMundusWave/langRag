"""Gestion Qdrant avec Docker - API identique à VectorStoreManager

Migration ChromaDB → Qdrant pour performances 5-10x supérieures.
API 100% compatible, drop-in replacement via vectorstore_factory.
"""
import uuid
import time
from datetime import datetime
from typing import List, Dict, Optional
import logging
import sys
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    HnswConfigDiff,
    OptimizersConfigDiff,
    PayloadSchemaType
)

# Ajout du chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.config import config
from src.core.retrieval_cache import RetrievalCache

logger = logging.getLogger(__name__)

# Cache singleton pour recherches vectorielles
_retrieval_cache: Optional[RetrievalCache] = None


def get_retrieval_cache() -> Optional[RetrievalCache]:
    """Récupère le cache de recherche (lazy init)."""
    global _retrieval_cache
    if _retrieval_cache is None and config.RETRIEVAL_CACHE_ENABLED:
        _retrieval_cache = RetrievalCache(
            max_size=config.RETRIEVAL_CACHE_SIZE,
            ttl=config.RETRIEVAL_CACHE_TTL
        )
        logger.info(f"Cache retrieval initialisé (size={config.RETRIEVAL_CACHE_SIZE}, ttl={config.RETRIEVAL_CACHE_TTL}s)")
    return _retrieval_cache

# Namespace UUID pour génération déterministe des Point IDs
LANGRAG_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


class QdrantVectorStoreManager:
    """Gestionnaire Qdrant Docker (drop-in replacement ChromaDB)

    Architecture hiérarchique (parent + child chunks):
    - Mode "hierarchical": 2 collections (parent_chunks, child_chunks)
    - Mode "legacy": 1 collection (backward compatibility)

    Performance optimisée (HNSW agressif):
    - Insertion: 5-10x plus rapide que ChromaDB (35 min → 3-7 min pour 44k vecteurs)
    - Recherche: <50ms pour top-5 (qualité supérieure avec m=32, ef_construct=200)
    - Monitoring: Logs détaillés temps/batch si QDRANT_ENABLE_METRICS=True

    Référence: https://qdrant.tech/documentation/
    """

    def __init__(self, embedding_manager, collection_mode="hierarchical"):
        """Initialiser Qdrant avec Docker

        Args:
            embedding_manager: Instance EmbeddingManager pour générer embeddings
            collection_mode: "hierarchical" (parent+child) ou "legacy" (single)

        Mode hierarchical:
            - parent_chunks: Large semantic chunks (context holders)
            - child_chunks: Small retrieval chunks (search targets)
        """
        self.embedding_manager = embedding_manager
        self.collection_mode = collection_mode

        logger.info(f"Initialisation Qdrant (mode: {collection_mode})...")
        logger.info(f"URL: {config.QDRANT_URL}")
        logger.info(f"HNSW: m={config.QDRANT_HNSW_M}, ef_construct={config.QDRANT_HNSW_EF_CONSTRUCT}")

        # Client Qdrant (Docker) avec timeout élevé pour gros batches
        self.client = QdrantClient(
            url=config.QDRANT_URL,
            timeout=300  # 5 minutes pour upserts massifs (175K children)
        )

        # Test connexion
        try:
            collections_response = self.client.get_collections()
            logger.info(f"✓ Connexion Qdrant réussie ({len(collections_response.collections)} collections)")
        except Exception as e:
            logger.error(f"Erreur connexion Qdrant: {e}")
            raise

        if collection_mode == "hierarchical":
            # Mode hiérarchique: créer/vérifier 2 collections
            self._create_hierarchical_collections()

            logger.info(f"✓ Qdrant initialisé (mode hiérarchique)")
            parent_count = self.client.count("parent_chunks").count
            child_count = self.client.count("child_chunks").count
            logger.info(f"  Parent chunks: {parent_count}")
            logger.info(f"  Child chunks: {child_count}")

        else:
            # Mode legacy: collection unique
            self._create_legacy_collection()

            logger.info(f"✓ Qdrant initialisé (mode legacy)")
            count = self.client.count(config.CHROMA_COLLECTION_NAME).count
            logger.info(f"  Collection: {config.CHROMA_COLLECTION_NAME}")
            logger.info(f"  Documents existants: {count}")

    def _create_hierarchical_collections(self):
        """Créer collections parent_chunks + child_chunks avec HNSW optimisé

        HNSW Configuration (choix utilisateur: tuning agressif):
        - m=32 (double de standard 16): Plus de connexions, meilleure précision
        - ef_construct=200 (double de standard 100): Construction plus lente mais qualité supérieure

        Payload Indexes:
        - parent_id: Keyword (lookup rapide parent-child)
        - profile: Keyword (filtrage par profil: astrologer, lawyer, etc.)
        - doc_id: Keyword (requêtes par document)
        """
        # Configuration HNSW (choix utilisateur)
        hnsw_config = HnswConfigDiff(
            m=config.QDRANT_HNSW_M,
            ef_construct=config.QDRANT_HNSW_EF_CONSTRUCT,
            full_scan_threshold=10000  # Brute force si <10k vecteurs
        )

        optimizer_config = OptimizersConfigDiff(
            indexing_threshold=1000,  # Démarrer HNSW après 1000 vecteurs
            memmap_threshold=20000,   # Utiliser mmap pour >20k vecteurs
        )

        # === Collection parent_chunks ===
        if not self._collection_exists("parent_chunks"):
            logger.info("Création collection parent_chunks...")

            self.client.create_collection(
                collection_name="parent_chunks",
                vectors_config=VectorParams(
                    size=config.EMBEDDING_DIMENSION,  # 1024 pour multilingual-e5-large
                    distance=Distance.COSINE
                ),
                hnsw_config=hnsw_config,
                optimizers_config=optimizer_config
            )

            # Création indexes payload
            self.client.create_payload_index(
                collection_name="parent_chunks",
                field_name="parent_id",
                field_schema=PayloadSchemaType.KEYWORD
            )

            self.client.create_payload_index(
                collection_name="parent_chunks",
                field_name="profile",
                field_schema=PayloadSchemaType.KEYWORD
            )

            self.client.create_payload_index(
                collection_name="parent_chunks",
                field_name="doc_id",
                field_schema=PayloadSchemaType.KEYWORD
            )

            logger.info("✓ Collection parent_chunks créée")

        # === Collection child_chunks ===
        if not self._collection_exists("child_chunks"):
            logger.info("Création collection child_chunks...")

            self.client.create_collection(
                collection_name="child_chunks",
                vectors_config=VectorParams(
                    size=config.EMBEDDING_DIMENSION,
                    distance=Distance.COSINE
                ),
                hnsw_config=hnsw_config,
                optimizers_config=optimizer_config
            )

            # Création indexes payload
            self.client.create_payload_index(
                collection_name="child_chunks",
                field_name="parent_id",
                field_schema=PayloadSchemaType.KEYWORD
            )

            self.client.create_payload_index(
                collection_name="child_chunks",
                field_name="profile",
                field_schema=PayloadSchemaType.KEYWORD
            )

            self.client.create_payload_index(
                collection_name="child_chunks",
                field_name="doc_id",
                field_schema=PayloadSchemaType.KEYWORD
            )

            self.client.create_payload_index(
                collection_name="child_chunks",
                field_name="child_id",
                field_schema=PayloadSchemaType.KEYWORD
            )

            # Stocker version embedding
            self._store_embedding_version("child_chunks")

            logger.info("✓ Collection child_chunks créée")

    def _create_legacy_collection(self):
        """Créer collection legacy (single collection)"""
        if not self._collection_exists(config.CHROMA_COLLECTION_NAME):
            logger.info(f"Création collection {config.CHROMA_COLLECTION_NAME}...")

            hnsw_config = HnswConfigDiff(
                m=config.QDRANT_HNSW_M,
                ef_construct=config.QDRANT_HNSW_EF_CONSTRUCT,
                full_scan_threshold=10000
            )

            self.client.create_collection(
                collection_name=config.CHROMA_COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=config.EMBEDDING_DIMENSION,
                    distance=Distance.COSINE
                ),
                hnsw_config=hnsw_config
            )

            logger.info(f"✓ Collection {config.CHROMA_COLLECTION_NAME} créée")

    def _collection_exists(self, collection_name: str) -> bool:
        """Vérifier si collection existe"""
        try:
            self.client.get_collection(collection_name)
            return True
        except:
            return False

    # === Embedding Versioning ===

    def _get_version_point_id(self) -> str:
        """ID réservé pour le point de métadonnées de version."""
        return str(uuid.uuid5(LANGRAG_NAMESPACE, "__embedding_version__"))

    def _store_embedding_version(self, collection_name: str) -> None:
        """Stocke les métadonnées de version embedding dans la collection.

        Crée un point spécial avec vecteur zéro pour stocker:
        - embedding_model: Modèle utilisé
        - embedding_dimension: Dimension des vecteurs
        - schema_version: Version du schéma
        - created_at: Date de création
        """
        version_payload = {
            "embedding_model": config.EMBEDDING_MODEL,
            "embedding_dimension": config.EMBEDDING_DIMENSION,
            "schema_version": "2.0",
            "created_at": datetime.now().isoformat(),
            "_is_version_metadata": True  # Flag pour identifier ce point spécial
        }

        # Vecteur zéro (ne sera jamais retourné par recherche similarité)
        zero_vector = [0.0] * config.EMBEDDING_DIMENSION

        self.client.upsert(
            collection_name=collection_name,
            points=[
                PointStruct(
                    id=self._get_version_point_id(),
                    vector=zero_vector,
                    payload=version_payload
                )
            ]
        )
        logger.debug(f"Version embedding stockée dans {collection_name}: {config.EMBEDDING_MODEL}")

    def get_embedding_version(self, collection_name: str = "child_chunks") -> Optional[Dict]:
        """Récupère les métadonnées de version embedding.

        Returns:
            Dict avec embedding_model, dimension, created_at ou None
        """
        try:
            points = self.client.retrieve(
                collection_name=collection_name,
                ids=[self._get_version_point_id()],
                with_payload=True,
                with_vectors=False
            )
            if points:
                return points[0].payload
            return None
        except Exception as e:
            logger.debug(f"Version embedding non trouvée: {e}")
            return None

    def verify_embedding_compatibility(self) -> Dict:
        """Vérifie la compatibilité du modèle embedding avec les collections.

        Returns:
            Dict avec:
                - compatible: bool
                - stored_model: str ou None
                - current_model: str
                - warning: str si incompatible
        """
        result = {
            "compatible": True,
            "stored_model": None,
            "current_model": config.EMBEDDING_MODEL,
            "warning": None
        }

        version_info = self.get_embedding_version()

        if version_info is None:
            # Pas de version stockée = ancienne collection ou nouvelle
            result["warning"] = "Aucune version embedding stockée (collection legacy ou nouvelle)"
            return result

        stored_model = version_info.get("embedding_model", "unknown")
        result["stored_model"] = stored_model

        if stored_model != config.EMBEDDING_MODEL:
            result["compatible"] = False
            result["warning"] = (
                f"INCOMPATIBILITÉ EMBEDDING! "
                f"Collection: {stored_model}, Config: {config.EMBEDDING_MODEL}. "
                f"Ré-indexation requise."
            )
            logger.warning(result["warning"])

        return result

    def _generate_point_id(self, string_id: str) -> str:
        """Générer UUID déterministe pour Point ID

        Args:
            string_id: ID string (ex: "doc_001_parent_0")

        Returns:
            UUID string (toujours identique pour même input)

        Note:
            Qdrant utilise UUID pour Point IDs.
            uuid.uuid5 génère UUID déterministe via namespace+nom.
        """
        return str(uuid.uuid5(LANGRAG_NAMESPACE, string_id))

    def add_parent_chunks(
        self,
        chunks: List[str],
        metadatas: List[Dict],
        parent_ids: List[str]
    ) -> None:
        """Ajouter parent chunks (large semantic contexts)

        API identique à VectorStoreManager.add_parent_chunks().

        Args:
            chunks: Large parent chunks (2000+ chars)
            metadatas: Métadonnées (doc_id, parent_id, profile, semantic_boundary)
            parent_ids: IDs parents (ex: "doc_001_parent_0")

        Performance:
            - Batch size: 1000 vecteurs
            - Monitoring: Temps/batch si QDRANT_ENABLE_METRICS=True
        """
        if self.collection_mode != "hierarchical":
            raise ValueError("add_parent_chunks requires collection_mode='hierarchical'")

        if not chunks or not metadatas or not parent_ids:
            logger.warning("add_parent_chunks appelé avec listes vides")
            return

        logger.info(f"Indexing {len(chunks)} parent chunks...")

        # Batch processing - réduit à 200 pour éviter timeout Qdrant avec gros payloads
        BATCH_SIZE = 200
        total_chunks = len(chunks)
        total_batches = (total_chunks + BATCH_SIZE - 1) // BATCH_SIZE

        for batch_idx in range(total_batches):
            batch_start = batch_idx * BATCH_SIZE
            batch_end = min(batch_start + BATCH_SIZE, total_chunks)

            # Extract batch
            batch_chunks = chunks[batch_start:batch_end]
            batch_metadatas = metadatas[batch_start:batch_end]
            batch_ids = parent_ids[batch_start:batch_end]

            # Compute embeddings (GPU active)
            start_embed = time.time()
            batch_embeddings = self.embedding_manager.embed_documents(batch_chunks)
            embed_time = time.time() - start_embed

            # Convert to PointStruct for Qdrant
            points = []
            for i, (parent_id, text, embedding, metadata) in enumerate(
                zip(batch_ids, batch_chunks, batch_embeddings, batch_metadatas)
            ):
                # Générer UUID déterministe
                point_id = self._generate_point_id(parent_id)

                # Payload: metadata + text
                payload = {
                    "parent_id": parent_id,
                    "text": text,
                    **metadata
                }

                points.append(
                    PointStruct(
                        id=point_id,
                        vector=embedding,
                        payload=payload
                    )
                )

            # Upsert to Qdrant
            start_upsert = time.time()
            self.client.upsert(
                collection_name="parent_chunks",
                points=points
            )
            upsert_time = time.time() - start_upsert

            # Monitoring (si activé)
            if config.QDRANT_ENABLE_METRICS:
                total_time = embed_time + upsert_time
                rate = len(batch_chunks) / total_time if total_time > 0 else 0
                logger.info(
                    f"  Batch {batch_idx + 1}/{total_batches}: "
                    f"{len(batch_chunks)} parents en {total_time:.2f}s "
                    f"({rate:.0f} vec/s) - "
                    f"Embed: {embed_time:.2f}s, Upsert: {upsert_time:.2f}s"
                )
            else:
                logger.info(
                    f"  Batch {batch_idx + 1}/{total_batches}: "
                    f"Adding {len(batch_chunks)} parent chunks ({batch_start+1}-{batch_end}/{total_chunks})"
                )

        parent_count = self.client.count("parent_chunks").count
        logger.info(f"✓ {len(chunks)} parents indexés - Total: {parent_count}")

    def add_child_chunks(
        self,
        chunks: List[str],
        metadatas: List[Dict],
        child_ids: List[str]
    ) -> None:
        """Ajouter child chunks (small retrieval units)

        API identique à VectorStoreManager.add_child_chunks().

        Args:
            chunks: Small child chunks (400-512 tokens)
            metadatas: Métadonnées (parent_id, doc_id, profile, chunk_index)
            child_ids: IDs enfants (UUID)

        Performance:
            - Batch size: 1000 vecteurs
            - Monitoring: Temps/batch si QDRANT_ENABLE_METRICS=True
        """
        if self.collection_mode != "hierarchical":
            raise ValueError("add_child_chunks requires collection_mode='hierarchical'")

        if not chunks or not metadatas or not child_ids:
            logger.warning("add_child_chunks appelé avec listes vides")
            return

        logger.info(f"Indexing {len(chunks)} child chunks...")

        # Batch processing - 500 pour children (payloads plus petits que parents)
        BATCH_SIZE = 500
        total_chunks = len(chunks)
        total_batches = (total_chunks + BATCH_SIZE - 1) // BATCH_SIZE

        for batch_idx in range(total_batches):
            batch_start = batch_idx * BATCH_SIZE
            batch_end = min(batch_start + BATCH_SIZE, total_chunks)

            # Extract batch
            batch_chunks = chunks[batch_start:batch_end]
            batch_metadatas = metadatas[batch_start:batch_end]
            batch_ids = child_ids[batch_start:batch_end]

            # Compute embeddings (GPU active)
            start_embed = time.time()
            batch_embeddings = self.embedding_manager.embed_documents(batch_chunks)
            embed_time = time.time() - start_embed

            # Convert to PointStruct
            points = []
            for i, (child_id, text, embedding, metadata) in enumerate(
                zip(batch_ids, batch_chunks, batch_embeddings, batch_metadatas)
            ):
                # Générer UUID déterministe
                point_id = self._generate_point_id(child_id)

                # Payload: metadata + text
                payload = {
                    "child_id": child_id,
                    "text": text,
                    **metadata
                }

                points.append(
                    PointStruct(
                        id=point_id,
                        vector=embedding,
                        payload=payload
                    )
                )

            # Upsert to Qdrant
            start_upsert = time.time()
            self.client.upsert(
                collection_name="child_chunks",
                points=points
            )
            upsert_time = time.time() - start_upsert

            # Monitoring
            if config.QDRANT_ENABLE_METRICS:
                total_time = embed_time + upsert_time
                rate = len(batch_chunks) / total_time if total_time > 0 else 0
                logger.info(
                    f"  Batch {batch_idx + 1}/{total_batches}: "
                    f"{len(batch_chunks)} children en {total_time:.2f}s "
                    f"({rate:.0f} vec/s) - "
                    f"Embed: {embed_time:.2f}s, Upsert: {upsert_time:.2f}s"
                )
            else:
                logger.info(
                    f"  Batch {batch_idx + 1}/{total_batches}: "
                    f"Adding {len(batch_chunks)} child chunks ({batch_start+1}-{batch_end}/{total_chunks})"
                )

        child_count = self.client.count("child_chunks").count
        logger.info(f"✓ {len(chunks)} children indexés - Total: {child_count}")

        # Invalider le cache après indexation
        cache = get_retrieval_cache()
        if cache:
            cache.invalidate()
            logger.debug("Cache retrieval invalidé après indexation")

    def search_children(
        self,
        query: str,
        k: int = 5,
        filter_dict: Optional[Dict] = None
    ) -> Dict:
        """Recherche similarité sur child chunks avec cache TTL.

        API identique à VectorStoreManager.search_children().

        Args:
            query: Question utilisateur
            k: Nombre résultats
            filter_dict: Filtres métadonnées (ex: {"profile": "astrologer"})

        Returns:
            Dict avec format ChromaDB (nested lists):
                - documents: List[List[str]] - Textes children
                - metadatas: List[List[Dict]] - Métadonnées (inclus parent_id!)
                - distances: List[List[float]] - Distances
                - ids: List[List[str]] - IDs children (string, pas UUID)

        Note:
            Format retour identique à ChromaDB pour compatibilité 100%.
            Cache TTL activé si config.RETRIEVAL_CACHE_ENABLED=True.
        """
        if self.collection_mode != "hierarchical":
            raise ValueError("search_children requires collection_mode='hierarchical'")

        logger.debug(f"Child search: '{query[:50]}...' (top-{k})")

        # Embed query
        query_embedding = self.embedding_manager.embed_query(query)

        # Vérifier cache
        cache = get_retrieval_cache()
        if cache:
            cached_result = cache.get(query_embedding, k, filter_dict)
            if cached_result is not None:
                logger.debug("✓ Cache HIT pour recherche vectorielle")
                return cached_result

        # Convertir filter_dict en Filter Qdrant
        qdrant_filter = self._convert_filter(filter_dict)

        # Search child_chunks collection
        results = self.client.search(
            collection_name="child_chunks",
            query_vector=query_embedding,
            limit=k,
            query_filter=qdrant_filter,
            with_payload=True,
            with_vectors=False  # Pas besoin des vecteurs en retour
        )

        # Convertir résultats Qdrant en format ChromaDB
        chroma_format = self._convert_search_results_to_chroma(results)

        # Stocker en cache
        if cache:
            cache.set(query_embedding, k, filter_dict=filter_dict, results=chroma_format)
            logger.debug("Cache MISS - résultat stocké")

        # Logging
        if len(results) > 0:
            distances = [r.score for r in results[:3]]  # Qdrant score = 1 - distance
            logger.info(
                f"✓ Child retrieval: {len(results)} children "
                f"(scores: {[f'{s:.3f}' for s in distances]}...)"
            )

        return chroma_format

    def get_parent_by_ids(self, parent_ids: List[str]) -> Dict:
        """Récupérer parent chunks par IDs (payload filter, not point ID)

        API identique à VectorStoreManager.get_parent_by_ids().

        Note:
            Uses scroll with payload filter (parent_id) instead of point ID lookup.
            This is compatible with migrated data (numeric hash IDs) and new data (UUID5).

        Args:
            parent_ids: Liste IDs parents (ex: ["doc_001_parent_0", "doc_001_parent_1"])

        Returns:
            Dict avec format ChromaDB:
                - documents: List[str] - Textes parents
                - metadatas: List[Dict] - Métadonnées
                - ids: List[str] - IDs parents (string, pas UUID)
        """
        if self.collection_mode != "hierarchical":
            raise ValueError("get_parent_by_ids requires collection_mode='hierarchical'")

        if not parent_ids:
            return {"documents": [], "metadatas": [], "ids": []}

        # Fetch parents by scrolling with payload filter (handles both migrated and new data)
        # Use MatchAny to get multiple parent_ids in one query
        from qdrant_client.models import MatchAny

        results, _ = self.client.scroll(
            collection_name="parent_chunks",
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="parent_id",
                        match=MatchAny(any=parent_ids)
                    )
                ]
            ),
            limit=len(parent_ids) + 10,  # Small buffer
            with_payload=True,
            with_vectors=False
        )

        # Convertir en format ChromaDB
        # Note: Migrated data uses "content", new data uses "text"
        documents = [r.payload.get("content") or r.payload.get("text", "") for r in results]
        metadatas = [
            {k: v for k, v in r.payload.items() if k not in ("text", "content")}
            for r in results
        ]
        ids = [r.payload.get("parent_id", "") for r in results]

        logger.debug(f"Retrieved {len(documents)} parent chunks (from {len(parent_ids)} requested)")

        return {
            "documents": documents,
            "metadatas": metadatas,
            "ids": ids
        }

    def get_parents(
        self,
        filter_dict: Optional[Dict] = None,
        include: Optional[List[str]] = None
    ) -> Dict:
        """Get parent chunks by filter (ChromaDB-compatible API)

        Args:
            filter_dict: Filtres métadonnées (ex: {"doc_id": "doc_001", "profile": "astrologer"})
            include: Liste de champs à inclure ("documents", "metadatas")

        Returns:
            Dict format ChromaDB:
                - ids: List[str] - IDs parents
                - documents: List[str] - Textes (si "documents" in include)
                - metadatas: List[Dict] - Métadonnées (si "metadatas" in include)
        """
        if self.collection_mode != "hierarchical":
            raise ValueError("get_parents requires collection_mode='hierarchical'")

        include = include or []

        # Build Qdrant filter
        qdrant_filter = self._convert_filter(filter_dict)

        # Scroll through all matching points (up to 10000)
        results, _ = self.client.scroll(
            collection_name="parent_chunks",
            scroll_filter=qdrant_filter,
            limit=10000,
            with_payload=True,
            with_vectors=False
        )

        # Build response in ChromaDB format
        response = {
            "ids": [r.payload.get("parent_id", str(r.id)) for r in results]
        }

        if "documents" in include:
            # Note: Migrated data uses "content", new data uses "text"
            response["documents"] = [r.payload.get("content") or r.payload.get("text", "") for r in results]

        if "metadatas" in include:
            response["metadatas"] = [
                {k: v for k, v in r.payload.items() if k not in ("text", "content")}
                for r in results
            ]

        return response

    def get_children(
        self,
        filter_dict: Optional[Dict] = None,
        include: Optional[List[str]] = None
    ) -> Dict:
        """Get child chunks by filter (ChromaDB-compatible API)

        Args:
            filter_dict: Filtres métadonnées (ex: {"doc_id": "doc_001", "profile": "astrologer"})
            include: Liste de champs à inclure ("documents", "metadatas")

        Returns:
            Dict format ChromaDB:
                - ids: List[str] - IDs children
                - documents: List[str] - Textes (si "documents" in include)
                - metadatas: List[Dict] - Métadonnées (si "metadatas" in include)
        """
        if self.collection_mode != "hierarchical":
            raise ValueError("get_children requires collection_mode='hierarchical'")

        include = include or []

        # Build Qdrant filter
        qdrant_filter = self._convert_filter(filter_dict)

        # Scroll through all matching points (up to 10000)
        results, _ = self.client.scroll(
            collection_name="child_chunks",
            scroll_filter=qdrant_filter,
            limit=10000,
            with_payload=True,
            with_vectors=False
        )

        # Build response in ChromaDB format
        response = {
            "ids": [r.payload.get("child_id", str(r.id)) for r in results]
        }

        if "documents" in include:
            # Note: Migrated data uses "content", new data uses "text"
            response["documents"] = [r.payload.get("content") or r.payload.get("text", "") for r in results]

        if "metadatas" in include:
            response["metadatas"] = [
                {k: v for k, v in r.payload.items() if k not in ("text", "content")}
                for r in results
            ]

        return response

    def delete_parents(self, ids: List[str]) -> int:
        """Delete parent chunks by IDs

        Args:
            ids: Liste IDs parents à supprimer (ex: ["doc_001_parent_0"])

        Returns:
            Nombre de points supprimés
        """
        if self.collection_mode != "hierarchical":
            raise ValueError("delete_parents requires collection_mode='hierarchical'")

        if not ids:
            return 0

        # Convert string IDs to UUIDs
        point_ids = [self._generate_point_id(pid) for pid in ids]

        # Delete from Qdrant
        self.client.delete(
            collection_name="parent_chunks",
            points_selector=point_ids
        )

        logger.info(f"Deleted {len(ids)} parent chunks")
        return len(ids)

    def delete_children(self, ids: List[str]) -> int:
        """Delete child chunks by IDs

        Args:
            ids: Liste IDs children à supprimer

        Returns:
            Nombre de points supprimés
        """
        if self.collection_mode != "hierarchical":
            raise ValueError("delete_children requires collection_mode='hierarchical'")

        if not ids:
            return 0

        # Convert string IDs to UUIDs
        point_ids = [self._generate_point_id(cid) for cid in ids]

        # Delete from Qdrant
        self.client.delete(
            collection_name="child_chunks",
            points_selector=point_ids
        )

        logger.info(f"Deleted {len(ids)} child chunks")
        return len(ids)

    def reset_collections(self) -> None:
        """DANGER: Supprimer parent_chunks ET child_chunks

        Utilisé pour migration complète.
        """
        if self.collection_mode != "hierarchical":
            raise ValueError("reset_collections requires collection_mode='hierarchical'")

        logger.warning("RESET both parent_chunks and child_chunks collections")

        # Delete both collections
        try:
            self.client.delete_collection("parent_chunks")
            logger.info("✓ Collection parent_chunks supprimée")
        except:
            pass

        try:
            self.client.delete_collection("child_chunks")
            logger.info("✓ Collection child_chunks supprimée")
        except:
            pass

        # Recreate empty collections
        self._create_hierarchical_collections()

        # Invalider le cache
        cache = get_retrieval_cache()
        if cache:
            cache.invalidate()
            logger.debug("Cache retrieval invalidé après reset")

        logger.info("✓ Collections recréées (vides)")

    # === Helper Methods ===

    def _convert_filter(self, filter_dict: Optional[Dict]) -> Optional[Filter]:
        """Convertir filter_dict ChromaDB en Filter Qdrant

        Args:
            filter_dict: {"profile": "astrologer", "doc_id": "doc_001"}

        Returns:
            Qdrant Filter object ou None
        """
        if not filter_dict:
            return None

        conditions = [
            FieldCondition(
                key=key,
                match=MatchValue(value=value)
            )
            for key, value in filter_dict.items()
        ]

        return Filter(must=conditions)

    def _convert_search_results_to_chroma(self, qdrant_results) -> Dict:
        """Convertir résultats Qdrant en format ChromaDB

        Args:
            qdrant_results: List[ScoredPoint] from Qdrant

        Returns:
            Dict format ChromaDB (nested lists):
                {
                    "documents": [[doc1, doc2, ...]],
                    "metadatas": [[meta1, meta2, ...]],
                    "distances": [[dist1, dist2, ...]],
                    "ids": [[id1, id2, ...]]
                }

        Note:
            ChromaDB utilise nested lists (query batch).
            Qdrant scores: plus élevé = meilleur (inverse de distance).
        """
        # Note: Migrated data uses "content", new data uses "text"
        documents = [[r.payload.get("content") or r.payload.get("text", "") for r in qdrant_results]]
        metadatas = [[
            {k: v for k, v in r.payload.items() if k not in ("text", "content")}
            for r in qdrant_results
        ]]
        distances = [[r.score for r in qdrant_results]]  # Qdrant score (1-distance)
        ids = [[r.payload.get("child_id", r.payload.get("parent_id", "")) for r in qdrant_results]]

        return {
            "documents": documents,
            "metadatas": metadatas,
            "distances": distances,
            "ids": ids
        }


# === Test de connexion ===
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Test connexion
    from src.core.embedding_manager import EmbeddingManager

    logger.info("=== Test Qdrant VectorStore Manager ===")

    # Initialisation
    embedding_mgr = EmbeddingManager()
    qdrant_mgr = QdrantVectorStoreManager(embedding_mgr, collection_mode="hierarchical")

    logger.info("✓ Initialisation réussie")

    # Test counts
    parent_count = qdrant_mgr.client.count("parent_chunks").count
    child_count = qdrant_mgr.client.count("child_chunks").count

    logger.info(f"Parents: {parent_count}, Children: {child_count}")
    logger.info("=== Test terminé ===")
