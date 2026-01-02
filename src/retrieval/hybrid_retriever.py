"""Hybrid Retriever - Combine BM25 lexical + Vector semantic search

Utilise BM25Okapi pour recherche lexicale et SovereignRetriever pour vector search,
puis fusionne les scores avec pondération configurable (alpha).

Principe:
- BM25 (lexical): Capture mots-clés exacts, acronymes, termes techniques
- Vector (semantic): Capture similarité sémantique, synonymes, concepts
- Fusion: α * vector_score + (1-α) * bm25_score (α=0.7 recommandé)

Usage:
    hybrid = HybridRetriever(vectorstore, sovereign_retriever, alpha=0.7)
    results = hybrid.retrieve("Prix iPhone?", k=10, profile="generic")
    # → Top-10 chunks avec scores fusionnés
"""

import logging
from typing import List, Dict, Optional
from rank_bm25 import BM25Okapi
import numpy as np

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Hybrid BM25 + Vector retrieval with weighted fusion

    Combine recherche lexicale (BM25) et sémantique (vector) pour améliorer
    le recall et la précision.

    Examples:
        >>> hybrid = HybridRetriever(vectorstore, sovereign_retriever, alpha=0.7)
        >>> hybrid.retrieve("Compare iPhone vs Samsung", k=10)
        [{"content": "...", "score": 0.85, "metadata": {...}}, ...]

        >>> # Alpha=1.0 → 100% vector (pas de BM25)
        >>> vector_only = HybridRetriever(vectorstore, sovereign, alpha=1.0)

        >>> # Alpha=0.0 → 100% BM25 (pas de vector)
        >>> bm25_only = HybridRetriever(vectorstore, sovereign, alpha=0.0)
    """

    def __init__(
        self,
        vectorstore_manager,
        sovereign_retriever,
        alpha: float = 0.7
    ):
        """Initialize Hybrid Retriever

        Args:
            vectorstore_manager: Existing ChromaDB/Qdrant manager
            sovereign_retriever: Existing SovereignRetriever (3-tier hierarchical)
            alpha: Weight for vector scores (1-alpha for BM25)
                   0.7 = 70% vector, 30% BM25 (recommended)
                   1.0 = vector only
                   0.0 = BM25 only
        """
        self.vectorstore = vectorstore_manager
        self.sovereign = sovereign_retriever
        self.alpha = alpha
        self.bm25_index = None  # Lazy build
        self.chunk_corpus = None  # Cache chunks for BM25
        logger.info(f"HybridRetriever initialized (alpha={alpha})")

    def retrieve(
        self,
        query: str,
        k: int = 10,
        profile: Optional[str] = None
    ) -> List[Dict]:
        """Hybrid search combining BM25 + vector

        Pipeline:
            1. Vector retrieval (k*2 over-retrieval)
            2. BM25 lexical search (k*2 over-retrieval)
            3. Weighted fusion (α * vector + (1-α) * BM25)
            4. Sort by fused score
            5. Return top-k

        Args:
            query: User query
            k: Number of final chunks to return
            profile: Optional profile filter (e.g., "astrology")

        Returns:
            Top-k chunks sorted by fused score

        Examples:
            >>> retrieve("Prix iPhone?", k=5)
            [{"content": "...", "score": 0.92, ...}, ...]
        """
        # STEP 1: Vector retrieval (over-retrieve for fusion)
        vector_results = self.sovereign.retrieve(
            query=query,
            k=k * 2,  # Over-retrieve
            profile=profile
        )

        # STEP 2: BM25 lexical search
        bm25_results = self._bm25_search(query, k=k * 2, profile=profile)

        # STEP 3: Weighted fusion
        fused_results = self._fuse_results(vector_results, bm25_results, k=k)

        return fused_results

    def _bm25_search(
        self,
        query: str,
        k: int,
        profile: Optional[str]
    ) -> List[Dict]:
        """BM25 lexical search on child chunks

        Args:
            query: User query
            k: Number of results to return
            profile: Optional profile filter

        Returns:
            Top-k chunks with BM25 scores
        """
        # Lazy build BM25 index (once)
        if self.bm25_index is None:
            self._build_bm25_index(profile)

        # Handle empty corpus (sentinel value from _build_bm25_index)
        if self.bm25_index == "empty" or not self.chunk_corpus:
            return []

        # Tokenize query (lowercase, split by spaces)
        query_tokens = query.lower().split()

        # BM25 scoring
        scores = self.bm25_index.get_scores(query_tokens)
        top_indices = np.argsort(scores)[-k:][::-1]

        # Build results matching SovereignRetriever format
        results = []
        for idx in top_indices:
            if idx >= len(self.chunk_corpus):
                continue  # Safety check

            chunk = self.chunk_corpus[idx]
            results.append({
                "content": chunk["content"],
                "metadata": chunk["metadata"].copy(),
                "score": float(scores[idx])
            })

        return results

    def _build_bm25_index(self, profile: Optional[str]):
        """Build BM25 index from vectorstore chunks (one-time setup)

        Args:
            profile: Optional profile filter
        """
        logger.debug(f"Building BM25 index (profile={profile})...")

        # Get ALL child chunks from vectorstore
        all_chunks = self.vectorstore.get_all_chunks(
            chunk_type="child",
            profile=profile
        )

        # Handle empty corpus - set to None and skip BM25 entirely
        if not all_chunks:
            logger.warning("BM25 index: No chunks found, skipping BM25 indexing")
            self.chunk_corpus = []
            self.bm25_index = "empty"  # Sentinel value to skip BM25 search
            return

        # Tokenize corpus (lowercase, split by spaces)
        tokenized_corpus = [
            chunk["content"].lower().split()
            for chunk in all_chunks
        ]

        # Build BM25
        self.bm25_index = BM25Okapi(tokenized_corpus)
        self.chunk_corpus = all_chunks  # Keep reference

        logger.debug(f"BM25 index built with {len(all_chunks)} chunks")

    def _fuse_results(
        self,
        vector_results: List[Dict],
        bm25_results: List[Dict],
        k: int
    ) -> List[Dict]:
        """Weighted score fusion (Reciprocal Rank Fusion variant)

        Normalize scores to [0,1], apply weighted average, sort by fused score

        Args:
            vector_results: Results from vector search
            bm25_results: Results from BM25 search
            k: Number of final chunks to return

        Returns:
            Top-k chunks sorted by fused score
        """
        # Build score maps
        vector_scores = {
            r["metadata"]["child_id"]: r["score"]
            for r in vector_results
        }
        bm25_scores = {
            r["metadata"]["child_id"]: r["score"]
            for r in bm25_results
        }

        # Normalize scores to [0, 1]
        vector_scores = self._normalize_scores(vector_scores)
        bm25_scores = self._normalize_scores(bm25_scores)

        # Union of all chunk IDs
        all_chunk_ids = set(vector_scores.keys()) | set(bm25_scores.keys())

        # Compute fused scores
        fused = {}
        for chunk_id in all_chunk_ids:
            v_score = vector_scores.get(chunk_id, 0.0)
            b_score = bm25_scores.get(chunk_id, 0.0)
            fused[chunk_id] = self.alpha * v_score + (1 - self.alpha) * b_score

        # Sort by fused score (descending)
        sorted_ids = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:k]

        # Build final results (get chunks from vector_results or bm25_results)
        chunk_map = {}
        for r in vector_results + bm25_results:
            chunk_id = r["metadata"]["child_id"]
            if chunk_id not in chunk_map:  # Keep first occurrence
                chunk_map[chunk_id] = r

        final_results = []
        for chunk_id, score in sorted_ids:
            if chunk_id not in chunk_map:
                continue  # Safety check

            chunk = chunk_map[chunk_id].copy()
            chunk["score"] = score
            chunk["metadata"]["fusion_type"] = "hybrid"
            final_results.append(chunk)

        return final_results

    @staticmethod
    def _normalize_scores(scores: Dict[str, float]) -> Dict[str, float]:
        """Min-max normalization to [0, 1]

        Args:
            scores: Dict {chunk_id: raw_score}

        Returns:
            Dict {chunk_id: normalized_score} in [0, 1]

        Examples:
            >>> _normalize_scores({"c1": 10, "c2": 5, "c3": 0})
            {"c1": 1.0, "c2": 0.5, "c3": 0.0}

            >>> _normalize_scores({"c1": 5, "c2": 5})
            {"c1": 1.0, "c2": 1.0}  # All equal → all 1.0

            >>> _normalize_scores({})
            {}  # Empty → empty
        """
        if not scores:
            return {}

        values = list(scores.values())
        min_val, max_val = min(values), max(values)

        # If all scores equal, normalize to 1.0
        if max_val == min_val:
            return {k: 1.0 for k in scores.keys()}

        # Min-max normalization
        return {
            k: (v - min_val) / (max_val - min_val)
            for k, v in scores.items()
        }
