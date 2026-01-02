"""Sovereign Retriever - Multi-level hierarchical retrieval

Implements the 3-tier retrieval architecture:
- Tier 3: Search child chunks (small retrieval units)
- Tier 2: Fetch parent chunks (large semantic contexts)
- Tier 1: Fetch full documents (complete source)

Supports 3 retrieval modes:
- CHILD_ONLY: Return child chunks (legacy compatibility)
- PARENT_CONTEXT: Return parent chunks (RECOMMENDED)
- FULL_DOCUMENT: Return full documents from DocStore

Usage:
    from src.core.retriever_manager import SovereignRetriever, RetrievalMode

    retriever = SovereignRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        mode=RetrievalMode.PARENT_CONTEXT
    )

    results = retriever.retrieve(
        query="What are astrological houses?",
        k=5,
        profile="astrologer"
    )

    for result in results:
        print(result["content"])
        print(result["score"])
"""
import logging
from typing import List, Dict, Optional
from enum import Enum
from config.config import config
from src.core.citation_manager import enrich_metadata_with_citation

logger = logging.getLogger(__name__)


class RetrievalMode(Enum):
    """Retrieval depth modes for hierarchical retrieval"""
    CHILD_ONLY = "child_only"           # Return child chunks (legacy)
    PARENT_CONTEXT = "parent_context"   # Return parent chunks (RECOMMENDED)
    FULL_DOCUMENT = "full_document"     # Return full docs from DocStore


class SovereignRetriever:
    """Hierarchical retriever with configurable depth

    Implements multi-level retrieval pattern:
    1. Search child chunks (similarity search)
    2. Extract parent_ids from results
    3. Fetch parent chunks OR full documents
    4. Return with proper scoring

    Modes:
    - CHILD_ONLY: Returns top-k child chunks (like v1/v2)
    - PARENT_CONTEXT: Returns parent chunks for better context (RECOMMENDED)
    - FULL_DOCUMENT: Returns entire source documents

    Features:
    - Dynamic mode switching
    - Profile-based filtering
    - Score propagation from child matches
    - Parent deduplication
    - Graceful degradation
    """

    def __init__(
        self,
        vectorstore,
        docstore: Optional['DocStoreManager'] = None,
        mode: RetrievalMode = RetrievalMode.PARENT_CONTEXT,
        llm_client: Optional['LMStudioClient'] = None
    ):
        """Initialize hierarchical retriever

        Args:
            vectorstore: with hierarchical collections
            docstore: DocStoreManager (required for FULL_DOCUMENT mode)
            mode: Retrieval depth (default: PARENT_CONTEXT)
            llm_client: Optional LMStudioClient for context window detection

        Raises:
            ValueError: If FULL_DOCUMENT mode without docstore
        """
        self.vectorstore = vectorstore
        self.docstore = docstore
        self.mode = mode
        self.llm_client = llm_client

        # Get context window for dynamic k limiting
        if llm_client and hasattr(llm_client, 'context_window'):
            self.context_window = llm_client.context_window
            logger.info(f"Using LLM context window: {self.context_window:,} tokens")
        elif config.LM_STUDIO_CONTEXT_WINDOW > 0:
            self.context_window = config.LM_STUDIO_CONTEXT_WINDOW
            logger.info(f"Using config context window: {self.context_window:,} tokens")
        else:
            # Fallback conservateur
            self.context_window = 8192
            logger.warning(f"No context window detected, using conservative fallback: {self.context_window:,} tokens")

        # Validate configuration
        if mode == RetrievalMode.FULL_DOCUMENT and not docstore:
            raise ValueError("FULL_DOCUMENT mode requires docstore")

        logger.info(f"SovereignRetriever initialized (mode: {mode.value})")

    def _calculate_optimal_k(
        self,
        k_requested: int,
        context_window: int
    ) -> int:
        """Calculate optimal k based on context window budget

        Args:
            k_requested: User requested k
            context_window: LLM context window size (tokens)

        Returns:
            Adjusted k that fits within context budget

        Example:
            Context: 131,072 tokens
            Mode: PARENT_CONTEXT
            Avg parent size: 4,788 tokens
            Budget (70%): 91,750 tokens
            Max k: 91,750 / 4,788 = 19 parents
        """
        # Calculate available context budget (70% by default)
        available_context = int(context_window * config.MAX_CONTEXT_RATIO)

        # Determine avg chunk size based on mode
        if self.mode == RetrievalMode.PARENT_CONTEXT:
            avg_chunk_tokens = config.AVG_PARENT_CHUNK_TOKENS
        else:  # CHILD_ONLY or FULL_DOCUMENT
            avg_chunk_tokens = config.AVG_CHILD_CHUNK_TOKENS

        # Calculate max chunks that fit
        max_k = available_context // avg_chunk_tokens

        # Return minimum of requested and max allowed
        optimal_k = min(k_requested, max_k)

        if optimal_k < k_requested:
            logger.warning(
                f"Context budget limit: reducing k from {k_requested} to {optimal_k} "
                f"(mode={self.mode.value}, context={context_window}, "
                f"budget={available_context} tokens, avg_chunk={avg_chunk_tokens} tokens)"
            )

        return optimal_k

    def retrieve(
        self,
        query: str,
        k: int = 5,
        profile: Optional[str] = None
    ) -> List[Dict]:
        """Retrieve documents with hierarchical depth

        Args:
            query: User query
            k: Number of results to return (will be adjusted based on context budget)
            profile: Optional profile filter (e.g., "astrologer")

        Returns:
            List of dicts with keys:
            - content: Retrieved text (child/parent/document)
            - metadata: Enriched metadata
            - score: Similarity score (0-1, higher is better)

        Example:
            results = retriever.retrieve(
                query="What are astrological houses?",
                k=5,
                profile="astrologer"
            )

            for r in results:
                print(f"Score: {r['score']:.3f}")
                print(f"Content: {r['content'][:100]}...")
                print(f"Source: {r['metadata']['source']}")
        """
        logger.info(f"=== RETRIEVAL START ===")
        logger.info(f"Query: '{query[:80]}{'...' if len(query) > 80 else ''}'")
        logger.info(f"Mode: {self.mode.value}")
        logger.info(f"Profile filter: {profile or 'None'}")
        logger.info(f"Requested k: {k}")

        # STEP 0: Calculate optimal k based on context budget
        optimal_k = self._calculate_optimal_k(k, self.context_window)
        if optimal_k < k:
            logger.info(f"→ Context budget limit: k reduced to {optimal_k} (max {optimal_k} chunks fit in {int(self.context_window * config.MAX_CONTEXT_RATIO):,} tokens)")
        else:
            logger.info(f"→ Using requested k={k} (fits within context budget)")

        # STEP 1: Search child chunks (always)
        filter_dict = {"profile": profile} if profile and profile != "generic" else None

        child_results = self.vectorstore.search_children(
            query=query,
            k=optimal_k,
            filter_dict=filter_dict
        )

        # Extract child data (including IDs for analytics tracking)
        child_docs = child_results['documents'][0]
        child_metas = child_results['metadatas'][0]
        child_distances = child_results['distances'][0]
        child_ids = child_results.get('ids', [[]])[0]  # ChromaDB always returns IDs

        # FALLBACK: If no results with profile filter, try without filter
        # SAUF pour les profils STRICTS qui doivent rester fidèles à leur corpus
        STRICT_PROFILES = ["shamanic_healing"]  # Profils sans fallback
        current_profile = filter_dict.get("profile") if filter_dict else None

        if not child_docs and filter_dict is not None:
            if current_profile in STRICT_PROFILES:
                # MODE STRICT: Pas de fallback - retourner liste vide
                logger.warning(f"STRICT MODE: No chunks found for profile '{current_profile}', NO fallback (corpus-only)")
            else:
                # Mode normal: fallback sans filtre
                logger.warning(f"No chunks found with profile filter {filter_dict}, retrying without filter...")

                child_results = self.vectorstore.search_children(
                    query=query,
                    k=optimal_k,
                    filter_dict=None  # No filter
                )

                child_docs = child_results['documents'][0]
                child_metas = child_results['metadatas'][0]
                child_distances = child_results['distances'][0]
                child_ids = child_results.get('ids', [[]])[0]

        if not child_docs:
            logger.warning(f"No child chunks found for query: {query[:50]}")
            logger.info(f"=== RETRIEVAL END (0 results) ===\n")
            return []

        logger.info(f"→ Found {len(child_docs)} child chunks (scores: {child_distances[0]:.3f} to {child_distances[-1]:.3f})")

        # STEP 2: Handle retrieval mode
        logger.info(f"Applying retrieval mode: {self.mode.value}")

        if self.mode == RetrievalMode.CHILD_ONLY:
            results = self._retrieve_child_only(child_docs, child_metas, child_distances, child_ids)
        elif self.mode == RetrievalMode.PARENT_CONTEXT:
            results = self._retrieve_parent_context(child_docs, child_metas, child_distances)
        elif self.mode == RetrievalMode.FULL_DOCUMENT:
            results = self._retrieve_full_document(child_docs, child_metas, child_distances)
        else:
            raise ValueError(f"Unknown retrieval mode: {self.mode}")

        logger.info(f"=== RETRIEVAL END ({len(results)} final chunks) ===\n")
        return results

    def _retrieve_child_only(
        self,
        child_docs: List[str],
        child_metas: List[Dict],
        child_distances: List[float],
        child_ids: List[str] = None
    ) -> List[Dict]:
        """CHILD_ONLY mode: Return child chunks directly

        Legacy compatibility mode. Returns small retrieval units.

        Args:
            child_docs: Child chunk texts
            child_metas: Child metadata
            child_distances: Similarity distances (0=identical, 2=opposite for cosine)
            child_ids: Child chunk IDs (for analytics tracking)

        Returns:
            List of result dicts with child_id in metadata for analytics
        """
        results = []

        # Handle missing child_ids (backward compatibility)
        if child_ids is None:
            child_ids = [None] * len(child_docs)

        for doc, meta, dist, chunk_id in zip(child_docs, child_metas, child_distances, child_ids):
            # Convert distance to similarity score (cosine: 1 - dist/2)
            score = 1 - (dist / 2)

            # Enrich metadata with child_id for analytics tracking
            enriched_meta = meta.copy()
            if chunk_id:
                enriched_meta["child_id"] = chunk_id

            # Add display_name citation
            enriched_meta = enrich_metadata_with_citation(enriched_meta)

            results.append({
                "content": doc,
                "metadata": enriched_meta,
                "score": max(0, min(1, score))  # Clamp to [0, 1]
            })

        logger.info(f"CHILD_ONLY: Returned {len(results)} child chunks")
        return results

    def _retrieve_parent_context(
        self,
        child_docs: List[str],
        child_metas: List[Dict],
        child_distances: List[float]
    ) -> List[Dict]:
        """PARENT_CONTEXT mode: Retrieve parent chunks for better context

        RECOMMENDED mode. Returns large semantic contexts while preserving
        child match scores.

        Args:
            child_docs: Child chunk texts (used for scoring)
            child_metas: Child metadata (contains parent_ids)
            child_distances: Child similarity distances

        Returns:
            List of parent chunk results
        """
        # Extract parent_ids (with deduplication tracking)
        parent_id_to_best_score = {}

        for meta, dist in zip(child_metas, child_distances):
            parent_id = meta.get("parent_id")
            if not parent_id:
                logger.warning(f"Child chunk missing parent_id: {meta}")
                continue

            # Track best (lowest distance) score for each parent
            score = 1 - (dist / 2)
            if parent_id not in parent_id_to_best_score or score > parent_id_to_best_score[parent_id]:
                parent_id_to_best_score[parent_id] = score

        # Get unique parent_ids (sorted by best score)
        parent_ids_sorted = sorted(
            parent_id_to_best_score.keys(),
            key=lambda pid: parent_id_to_best_score[pid],
            reverse=True
        )

        if not parent_ids_sorted:
            logger.warning("No valid parent_ids found in child results")
            return []

        logger.info(f"  → Deduplication: {len(child_metas)} child matches → {len(parent_ids_sorted)} unique parents")

        # Fetch parent chunks
        try:
            logger.info(f"  → Fetching {len(parent_ids_sorted)} parent chunks from vectorstore...")
            parent_data = self.vectorstore.get_parent_by_ids(parent_ids_sorted)
        except Exception as e:
            logger.error(f"Failed to fetch parents: {e}")
            # Fallback to child-only
            logger.warning("  → Fallback to CHILD_ONLY mode")
            return self._retrieve_child_only(child_docs, child_metas, child_distances)

        parent_docs = parent_data['documents']
        parent_metas = parent_data['metadatas']

        # Build results with enriched metadata
        results = []

        for parent_doc, parent_meta in zip(parent_docs, parent_metas):
            parent_id = parent_meta.get("parent_id")
            score = parent_id_to_best_score.get(parent_id, 0)

            # Enrich metadata with child match score
            enriched_meta = parent_meta.copy()
            enriched_meta["matched_child_score"] = score

            # Add display_name citation
            enriched_meta = enrich_metadata_with_citation(enriched_meta)

            results.append({
                "content": parent_doc,
                "metadata": enriched_meta,
                "score": max(0, min(1, score))
            })

        logger.info(
            f"PARENT_CONTEXT: Returned {len(results)} parent chunks "
            f"(from {len(child_metas)} child matches)"
        )

        return results

    def _retrieve_full_document(
        self,
        child_docs: List[str],
        child_metas: List[Dict],
        child_distances: List[float]
    ) -> List[Dict]:
        """FULL_DOCUMENT mode: Retrieve complete documents from DocStore

        Maximum context mode. Returns entire source documents.

        Args:
            child_docs: Child chunk texts (used for scoring)
            child_metas: Child metadata (contains doc_ids)
            child_distances: Child similarity distances

        Returns:
            List of full document results
        """
        if not self.docstore:
            logger.error("FULL_DOCUMENT mode requires docstore")
            # Fallback to parent context
            return self._retrieve_parent_context(child_docs, child_metas, child_distances)

        # Extract doc_ids (with deduplication tracking)
        doc_id_to_best_score = {}

        for meta, dist in zip(child_metas, child_distances):
            doc_id = meta.get("doc_id")
            if not doc_id:
                logger.warning(f"Child chunk missing doc_id: {meta}")
                continue

            # Track best score for each document
            score = 1 - (dist / 2)
            if doc_id not in doc_id_to_best_score or score > doc_id_to_best_score[doc_id]:
                doc_id_to_best_score[doc_id] = score

        # Get unique doc_ids (sorted by best score)
        doc_ids_sorted = sorted(
            doc_id_to_best_score.keys(),
            key=lambda did: doc_id_to_best_score[did],
            reverse=True
        )

        if not doc_ids_sorted:
            logger.warning("No valid doc_ids found in child results")
            return []

        # Fetch full documents from DocStore
        try:
            full_docs = self.docstore.get_documents_batch(doc_ids_sorted)
        except Exception as e:
            logger.error(f"Failed to fetch documents from DocStore: {e}")
            # Fallback to parent context
            return self._retrieve_parent_context(child_docs, child_metas, child_distances)

        # Build results
        results = []

        for doc_data in full_docs:
            if not doc_data:
                continue

            doc_id = doc_data["doc_id"]
            score = doc_id_to_best_score.get(doc_id, 0)

            # Enrich metadata
            enriched_meta = doc_data["metadata"].copy()
            enriched_meta["matched_via_children"] = True
            enriched_meta["matched_child_score"] = score

            # Add display_name citation
            enriched_meta = enrich_metadata_with_citation(enriched_meta)

            results.append({
                "content": doc_data["content"],
                "metadata": enriched_meta,
                "score": max(0, min(1, score))
            })

        logger.info(
            f"FULL_DOCUMENT: Returned {len(results)} documents "
            f"(from {len(child_metas)} child matches)"
        )

        return results

    def set_mode(self, mode: RetrievalMode) -> None:
        """Change retrieval mode dynamically

        Args:
            mode: New retrieval mode

        Raises:
            ValueError: If switching to FULL_DOCUMENT without docstore

        Example:
            retriever.set_mode(RetrievalMode.CHILD_ONLY)
            quick_results = retriever.retrieve("query", k=3)

            retriever.set_mode(RetrievalMode.PARENT_CONTEXT)
            detailed_results = retriever.retrieve("query", k=3)
        """
        if mode == RetrievalMode.FULL_DOCUMENT and not self.docstore:
            raise ValueError("Cannot switch to FULL_DOCUMENT mode without docstore")

        logger.info(f"Switching retrieval mode: {self.mode.value} → {mode.value}")
        self.mode = mode

    def __repr__(self) -> str:
        """String representation"""
        return (
            f"SovereignRetriever("
            f"mode={self.mode.value}, "
            f"has_docstore={self.docstore is not None})"
        )


# Example usage and testing
if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

    logging.basicConfig(level=logging.INFO)

    print("=== SovereignRetriever Demo ===\n")

    # This would require actual setup - shown for documentation
    print("Example usage:")
    print("""
    from src.core.embedding_manager import EmbeddingManager
    from src.core.vectorstore_factory import create_vectorstore_manager
    from src.core.docstore_manager import DocStoreManager
    from src.core.retriever_manager import SovereignRetriever, RetrievalMode

    # Initialize components
    emb_mgr = EmbeddingManager()
    vectorstore = create_vectorstore_manager(emb_mgr, collection_mode="hierarchical")
    docstore = DocStoreManager(Path("data/vectorstore/docstore"))

    # Create retriever
    retriever = SovereignRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        mode=RetrievalMode.PARENT_CONTEXT
    )

    # Retrieve
    results = retriever.retrieve(
        query="What are astrological houses?",
        k=5,
        profile="astrologer"
    )

    # Display results
    for i, result in enumerate(results):
        print(f"[{i+1}] Score: {result['score']:.3f}")
        print(f"    Content: {result['content'][:100]}...")
        print(f"    Source: {result['metadata']['source']}")
    """)

    print("\n=== Documentation complete ===")
