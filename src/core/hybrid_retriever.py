"""Hybrid Retriever - BM25 + Dense (Qdrant) fusion

Combines sparse lexical search (BM25) with dense semantic search (embeddings)
using Reciprocal Rank Fusion (RRF) for improved retrieval quality.

Designed for roman_policier profile to capture both:
- Exact keyword matches (character names, locations, plot elements)
- Semantic similarity (themes, narrative patterns, twists)

Usage:
    from src.core.hybrid_retriever import HybridRetriever

    hybrid = HybridRetriever(
        vectorstore=vectorstore,
        docstore=docstore
    )

    # Build BM25 index from corpus
    hybrid.build_bm25_index(profile="roman_policier")

    # Search with hybrid fusion
    results = hybrid.search(
        query="meurtre dans un manoir avec alibi",
        k=50,
        profile="roman_policier"
    )
"""
import logging
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
import re

logger = logging.getLogger(__name__)

# Try to import rank_bm25, provide fallback
try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
    logger.info("✓ rank_bm25 available for hybrid search")
except ImportError:
    HAS_BM25 = False
    logger.warning("⚠ rank_bm25 not installed - hybrid search will use dense only")


class HybridRetriever:
    """Hybrid BM25 + Dense retriever with RRF fusion

    Features:
    - In-memory BM25 index (rank_bm25)
    - Dense search via Qdrant vectorstore
    - Reciprocal Rank Fusion (RRF) for combining rankings
    - Fallback to dense-only if BM25 unavailable
    - Profile-specific index building
    """

    def __init__(
        self,
        vectorstore,
        docstore: Optional['DocStoreManager'] = None,
        alpha: float = 0.5,
        rrf_k: int = 60
    ):
        """Initialize hybrid retriever

        Args:
            vectorstore: Qdrant vectorstore for dense search
            docstore: DocStoreManager for full document access
            alpha: Weight for dense vs BM25 (0.5 = equal, >0.5 = favor dense)
            rrf_k: RRF constant (default 60, standard value)
        """
        self.vectorstore = vectorstore
        self.docstore = docstore
        self.alpha = alpha
        self.rrf_k = rrf_k

        # BM25 index components
        self.bm25_index: Optional['BM25Okapi'] = None
        self.bm25_corpus: List[List[str]] = []  # Tokenized documents
        self.bm25_docs: List[Dict] = []  # Original docs with metadata
        self.bm25_profile: Optional[str] = None

        logger.info(f"HybridRetriever initialized (alpha={alpha}, rrf_k={rrf_k})")

    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization for BM25

        Args:
            text: Input text

        Returns:
            List of lowercase tokens
        """
        # Remove punctuation, lowercase, split on whitespace
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        tokens = text.split()
        # Remove very short tokens
        return [t for t in tokens if len(t) > 2]

    def build_bm25_index(self, profile: str = "roman_policier") -> int:
        """Build BM25 index from vectorstore chunks

        Fetches all chunks for the profile and builds an in-memory BM25 index.

        Args:
            profile: Profile to index (default: roman_policier)

        Returns:
            Number of documents indexed
        """
        if not HAS_BM25:
            logger.warning("rank_bm25 not installed - skipping BM25 index build")
            return 0

        logger.info(f"Building BM25 index for profile: {profile}")

        try:
            # Fetch all chunks for this profile from Qdrant
            from qdrant_client.models import Filter, FieldCondition, MatchValue

            # Get Qdrant client from vectorstore
            # Handle both attribute names: 'client' (QdrantVectorStoreManager) and 'qdrant_client' (legacy)
            client = getattr(self.vectorstore, 'client', None) or getattr(self.vectorstore, 'qdrant_client', None)
            if client is None:
                raise AttributeError("Vectorstore has no 'client' or 'qdrant_client' attribute")
            collection = getattr(self.vectorstore, 'child_collection', 'child_chunks')

            # Scroll through all points for this profile
            all_points = []
            offset = None
            batch_size = 1000

            while True:
                result = client.scroll(
                    collection_name=collection,
                    scroll_filter=Filter(
                        must=[
                            FieldCondition(
                                key="profile",
                                match=MatchValue(value=profile)
                            )
                        ]
                    ) if profile and profile != "generic" else None,
                    limit=batch_size,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False
                )

                points, next_offset = result
                all_points.extend(points)

                if next_offset is None:
                    break
                offset = next_offset

            logger.info(f"Fetched {len(all_points)} chunks for BM25 indexing")

            if not all_points:
                logger.warning(f"No chunks found for profile '{profile}'")
                return 0

            # Build corpus for BM25
            self.bm25_corpus = []
            self.bm25_docs = []

            for point in all_points:
                text = point.payload.get("text", "")
                if not text:
                    continue

                tokens = self._tokenize(text)
                if tokens:
                    self.bm25_corpus.append(tokens)
                    self.bm25_docs.append({
                        "id": point.id,
                        "text": text,
                        "metadata": point.payload
                    })

            # Create BM25 index
            if self.bm25_corpus:
                self.bm25_index = BM25Okapi(self.bm25_corpus)
                self.bm25_profile = profile
                logger.info(f"✓ BM25 index built: {len(self.bm25_corpus)} documents")
            else:
                logger.warning("No valid documents for BM25 index")
                return 0

            return len(self.bm25_corpus)

        except Exception as e:
            logger.error(f"Error building BM25 index: {e}")
            return 0

    def _search_bm25(self, query: str, k: int = 100) -> List[Tuple[Dict, float]]:
        """Search using BM25 index

        Args:
            query: Search query
            k: Number of results

        Returns:
            List of (doc, score) tuples
        """
        if not self.bm25_index or not HAS_BM25:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25_index.get_scores(query_tokens)

        # Get top-k indices
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self.bm25_docs[idx], scores[idx]))

        return results

    def _search_dense(
        self,
        query: str,
        k: int = 100,
        profile: Optional[str] = None
    ) -> List[Tuple[Dict, float]]:
        """Search using Qdrant dense embeddings

        Args:
            query: Search query
            k: Number of results
            profile: Optional profile filter

        Returns:
            List of (doc, score) tuples
        """
        filter_dict = {"profile": profile} if profile and profile != "generic" else None

        results = self.vectorstore.search_children(
            query=query,
            k=k,
            filter_dict=filter_dict
        )

        docs = results['documents'][0]
        metas = results['metadatas'][0]
        distances = results['distances'][0]
        ids = results.get('ids', [[]])[0]

        output = []
        for i, (text, meta, dist) in enumerate(zip(docs, metas, distances)):
            # Convert distance to similarity score (Qdrant uses cosine distance)
            score = 1.0 - dist if dist < 1.0 else 0.0
            doc_id = ids[i] if i < len(ids) else f"dense_{i}"

            output.append(({
                "id": doc_id,
                "text": text,
                "metadata": meta
            }, score))

        return output

    def _rrf_fusion(
        self,
        bm25_results: List[Tuple[Dict, float]],
        dense_results: List[Tuple[Dict, float]],
        k: int = 50
    ) -> List[Dict]:
        """Combine rankings using Reciprocal Rank Fusion (RRF)

        RRF score = sum(1 / (rrf_k + rank_i)) for each ranking

        Args:
            bm25_results: BM25 search results
            dense_results: Dense search results
            k: Number of results to return

        Returns:
            List of fused results with RRF scores
        """
        # Build RRF scores by document ID
        rrf_scores = defaultdict(float)
        doc_map = {}  # id -> doc

        # Score from BM25 ranking
        for rank, (doc, score) in enumerate(bm25_results, 1):
            doc_id = str(doc.get("id", f"bm25_{rank}"))
            rrf_scores[doc_id] += (1 - self.alpha) / (self.rrf_k + rank)
            doc_map[doc_id] = doc

        # Score from dense ranking
        for rank, (doc, score) in enumerate(dense_results, 1):
            doc_id = str(doc.get("id", f"dense_{rank}"))
            rrf_scores[doc_id] += self.alpha / (self.rrf_k + rank)
            if doc_id not in doc_map:
                doc_map[doc_id] = doc

        # Sort by RRF score
        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

        results = []
        for doc_id in sorted_ids[:k]:
            doc = doc_map[doc_id]
            results.append({
                "content": doc.get("text", ""),
                "metadata": doc.get("metadata", {}),
                "score": rrf_scores[doc_id],
                "id": doc_id
            })

        return results

    def search(
        self,
        query: str,
        k: int = 50,
        profile: Optional[str] = None,
        use_bm25: bool = True
    ) -> List[Dict]:
        """Hybrid search combining BM25 and dense retrieval

        Args:
            query: Search query
            k: Number of results to return
            profile: Optional profile filter
            use_bm25: Whether to use BM25 (set False for dense-only)

        Returns:
            List of dicts with keys: content, metadata, score
        """
        logger.info(f"=== HYBRID SEARCH ===")
        logger.info(f"Query: '{query[:80]}...'")
        logger.info(f"Profile: {profile}, k={k}")

        # Dense search (always)
        dense_results = self._search_dense(query, k=k * 2, profile=profile)
        logger.info(f"Dense search: {len(dense_results)} results")

        # BM25 search (if available and requested)
        bm25_results = []
        if use_bm25 and self.bm25_index and HAS_BM25:
            # Check if index matches profile
            if profile and self.bm25_profile != profile:
                logger.info(f"BM25 index profile mismatch ({self.bm25_profile} vs {profile}), rebuilding...")
                self.build_bm25_index(profile=profile)

            bm25_results = self._search_bm25(query, k=k * 2)
            logger.info(f"BM25 search: {len(bm25_results)} results")
        else:
            if not HAS_BM25:
                logger.info("BM25 not available, using dense-only")
            elif not self.bm25_index:
                logger.info("BM25 index not built, using dense-only")

        # Fusion
        if bm25_results:
            results = self._rrf_fusion(bm25_results, dense_results, k=k)
            logger.info(f"RRF fusion: {len(results)} results (alpha={self.alpha})")
        else:
            # Dense-only fallback
            results = [{
                "content": doc.get("text", ""),
                "metadata": doc.get("metadata", {}),
                "score": score,
                "id": doc.get("id", f"dense_{i}")
            } for i, (doc, score) in enumerate(dense_results[:k])]
            logger.info(f"Dense-only: {len(results)} results")

        return results

    def rerank(
        self,
        results: List[Dict],
        query: str,
        k: int = 50
    ) -> List[Dict]:
        """Rerank results using cross-encoder or enhanced scoring

        For now, uses simple score-based filtering. Can be extended with:
        - Cohere rerank API
        - Cross-encoder models
        - LLM-based relevance scoring

        Args:
            results: Search results to rerank
            query: Original query
            k: Number of results to return

        Returns:
            Reranked results
        """
        # Simple: sort by score and take top-k
        sorted_results = sorted(results, key=lambda x: x.get("score", 0), reverse=True)
        return sorted_results[:k]


# Convenience function
def create_hybrid_retriever(
    vectorstore,
    docstore=None,
    alpha: float = 0.5,
    profile: str = "roman_policier"
) -> HybridRetriever:
    """Create and initialize a HybridRetriever

    Args:
        vectorstore: Qdrant vectorstore
        docstore: Optional DocStoreManager
        alpha: Dense/BM25 weight balance
        profile: Profile to pre-build BM25 index for

    Returns:
        Initialized HybridRetriever
    """
    retriever = HybridRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        alpha=alpha
    )

    # Pre-build BM25 index
    if HAS_BM25:
        retriever.build_bm25_index(profile=profile)

    return retriever
