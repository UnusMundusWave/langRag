"""OptimizedRAG Pipeline - Orchestration complète du pipeline optimisé

Pipeline complet: Intent Router → Strategy Dispatch → Multi-Query → Hybrid/Vector → Reranker

Architecture 3-layers:
1. LAYER 1: Intent Router (classify query → strategy)
2. LAYER 2: Strategy Dispatch (vector/hybrid/decompose)
3. LAYER 3: Stack Pipeline (multi-query expansion + reranking)

Usage:
    pipeline = OptimizedRAGPipeline(
        intent_router=router,
        multi_query_gen=multi_query,
        hybrid_retriever=hybrid,
        sovereign_retriever=sovereign,
        reranker=reranker,
        vectorstore_manager=vectorstore
    )

    results = pipeline.retrieve("Prix iPhone?", k=5, profile="generic")
    # → Top-5 chunks reranked avec scores optimisés

    # Metrics
    metrics = pipeline.get_metrics()
    # → {"total_queries": 100, "latency_p95": 345ms, "strategy_distribution": {...}}
"""

import logging
from typing import List, Dict, Optional
import time
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)


class OptimizedRAGPipeline:
    """Complete optimized RAG pipeline with routing, multi-query, hybrid, reranking

    Orchestre tous les composants OptimizedRAG pour delivery d'un pipeline
    end-to-end optimisé.

    Examples:
        >>> pipeline = OptimizedRAGPipeline(...)
        >>> results = pipeline.retrieve("Compare iPhone vs Samsung", k=5)
        [{"content": "...", "score": 0.95, ...}, ...]

        >>> # Metrics
        >>> metrics = pipeline.get_metrics()
        {"total_queries": 100, "latency_p95": 345.2, ...}
    """

    def __init__(
        self,
        intent_router,
        multi_query_gen,
        hybrid_retriever,
        sovereign_retriever,
        reranker,
        vectorstore
    ):
        """Initialize OptimizedRAG Pipeline

        Args:
            intent_router: IntentRouter instance
            multi_query_gen: MultiQueryGenerator instance
            hybrid_retriever: HybridRetriever instance
            sovereign_retriever: SovereignRetriever instance (existing)
            reranker: CrossEncoderReranker instance
            vectorstore: VectorStore manager instance
        """
        self.router = intent_router
        self.multi_query = multi_query_gen
        self.hybrid = hybrid_retriever
        self.sovereign = sovereign_retriever
        self.reranker = reranker
        self.vectorstore = vectorstore

        # Metrics tracking
        self.metrics = {
            "total_queries": 0,
            "strategy_counts": {"vector": 0, "hybrid": 0, "decompose": 0},
            "latencies": []
        }

        logger.info("OptimizedRAGPipeline initialized")

    def retrieve(
        self,
        query: str,
        k: int = 5,
        profile: Optional[str] = None
    ) -> List[Dict]:
        """Full optimized retrieval pipeline

        Pipeline:
            1. LAYER 1: Intent Router → determine strategy
            2. LAYER 2: Strategy dispatch (vector/hybrid/decompose)
            3. LAYER 3: Multi-query expansion → Reranking

        Args:
            query: User query
            k: Number of final chunks to return
            profile: Profile filter (e.g., "astrology")

        Returns:
            Top-k reranked chunks

        Examples:
            >>> retrieve("Prix iPhone?", k=5, profile="generic")
            [{"content": "...", "score": 0.95, ...}, ...]

            >>> retrieve("iPhone vs Samsung", k=10)
            [{"content": "...", "score": 0.92, "metadata": {"fusion_type": "hybrid"}}, ...]
        """
        start_time = time.time()

        logger.info(f"=== OPTIMIZED RAG PIPELINE START ===")
        logger.info(f"Query: '{query[:80]}{'...' if len(query) > 80 else ''}'")
        logger.info(f"Profile: {profile or 'None'}")
        logger.info(f"Target k: {k}")
        logger.info("")

        # LAYER 1: INTENT ROUTING
        logger.info(f"LAYER 1: Intent Classification")
        intent_analysis = self.router.classify(query)
        self.metrics["strategy_counts"][intent_analysis.strategy] += 1

        logger.info(f"  → Detected {intent_analysis.n_intents} intent(s)")
        logger.info(f"  → Strategy: {intent_analysis.strategy.upper()}")
        if intent_analysis.n_intents > 1:
            logger.info(f"  → Subqueries: {intent_analysis.subqueries}")
        logger.info("")

        # LAYER 2: STRATEGY DISPATCH
        logger.info(f"LAYER 2: Strategy Dispatch ({intent_analysis.strategy})")
        if intent_analysis.strategy == "vector":
            raw_chunks = self._retrieve_vector(query, k=k * 4, profile=profile)

        elif intent_analysis.strategy == "hybrid":
            raw_chunks = self._retrieve_hybrid(query, k=k * 4, profile=profile)

        else:  # decompose
            raw_chunks = self._retrieve_decomposed(
                intent_analysis.subqueries,
                k=k * 4,
                profile=profile
            )
        logger.info(f"  → Retrieved {len(raw_chunks)} raw chunks")
        logger.info("")

        # LAYER 3: STACK PIPELINE
        logger.info(f"LAYER 3: Stack Pipeline (Multi-Query + Reranking)")

        # STEP 1: Multi-Query Expansion
        logger.info(f"  Step 3.1: Multi-Query Expansion")
        expanded_chunks = self._multi_query_expansion(query, raw_chunks, k=20)
        logger.info(f"    → Expanded to {len(expanded_chunks)} unique chunks")

        # STEP 2: Reranking (final precision boost)
        logger.info(f"  Step 3.2: CrossEncoder Reranking")
        logger.info(f"    → Reranking top-10 chunks to get final top-{k}")
        final_chunks = self.reranker.rerank(query, expanded_chunks[:10], top_k=k)

        # Metrics
        latency = (time.time() - start_time) * 1000  # ms
        self.metrics["latencies"].append(latency)
        self.metrics["total_queries"] += 1

        logger.info("")
        logger.info(f"=== PIPELINE END: {len(final_chunks)} final chunks, {latency:.1f}ms ===\n")

        return final_chunks

    def _retrieve_vector(
        self,
        query: str,
        k: int,
        profile: Optional[str]
    ) -> List[Dict]:
        """Simple vector search (70% of queries)

        Args:
            query: User query
            k: Number of chunks to retrieve
            profile: Profile filter

        Returns:
            Retrieved chunks
        """
        return self.sovereign.retrieve(query, k=k, profile=profile)

    def _retrieve_hybrid(
        self,
        query: str,
        k: int,
        profile: Optional[str]
    ) -> List[Dict]:
        """Hybrid BM25 + vector (20% of queries)

        Args:
            query: User query
            k: Number of chunks to retrieve
            profile: Profile filter

        Returns:
            Hybrid-fused chunks
        """
        return self.hybrid.retrieve(query, k=k, profile=profile)

    def _retrieve_decomposed(
        self,
        subqueries: List[str],
        k: int,
        profile: Optional[str]
    ) -> List[Dict]:
        """Parallel retrieval for decomposed queries (10% of queries)

        Args:
            subqueries: List of atomic subqueries
            k: Total number of chunks to retrieve
            profile: Profile filter

        Returns:
            Deduplicated union of chunks from all subqueries
        """
        with ThreadPoolExecutor(max_workers=len(subqueries)) as executor:
            futures = [
                executor.submit(
                    self.sovereign.retrieve,
                    sq,
                    k // len(subqueries),  # Split k across subqueries
                    profile
                )
                for sq in subqueries
            ]

            # Union results
            all_chunks = []
            for future in futures:
                all_chunks.extend(future.result())

            # Deduplicate by chunk_id (parent_id for PARENT_CONTEXT, child_id for CHILD_ONLY)
            seen = {}
            for chunk in all_chunks:
                chunk_id = chunk["metadata"].get("parent_id") or chunk["metadata"].get("child_id") or hash(chunk["content"][:100])
                if chunk_id not in seen or chunk["score"] > seen[chunk_id]["score"]:
                    seen[chunk_id] = chunk

            # Sort by score
            unique_sorted = sorted(seen.values(), key=lambda x: x["score"], reverse=True)

            return unique_sorted[:k]

    def _multi_query_expansion(
        self,
        query: str,
        base_chunks: List[Dict],
        k: int
    ) -> List[Dict]:
        """Multi-query expansion: generate variants → retrieve → union

        Args:
            query: Original user query
            base_chunks: Base chunks from strategy retrieval
            k: Number of chunks to return after expansion

        Returns:
            Expanded and deduplicated chunks
        """
        # Generate 3 query variants
        variants = self.multi_query.generate_variants(query, n=3)
        logger.info(f"    → Generated {len(variants)} query variants:")
        for i, variant in enumerate(variants):
            logger.info(f"       [{i+1}] '{variant[:70]}{'...' if len(variant) > 70 else ''}'")

        # Retrieve for each variant (skip original - already in base)
        all_chunks = list(base_chunks)  # Start with base
        logger.info(f"    → Starting with {len(base_chunks)} base chunks")

        for i, variant in enumerate(variants[1:], start=2):  # Skip original (already in base)
            variant_chunks = self.sovereign.retrieve(variant, k=7, profile=None)
            all_chunks.extend(variant_chunks)
            logger.info(f"       Variant [{i}]: +{len(variant_chunks)} chunks")

        # Deduplicate + keep top scores
        # Use parent_id or child_id depending on retrieval mode
        seen = {}
        for chunk in all_chunks:
            # Try parent_id first (PARENT_CONTEXT mode), then child_id (CHILD_ONLY mode)
            chunk_id = chunk["metadata"].get("parent_id") or chunk["metadata"].get("child_id") or hash(chunk["content"][:100])
            if chunk_id not in seen or chunk["score"] > seen[chunk_id]["score"]:
                seen[chunk_id] = chunk

        # Sort by score
        unique_sorted = sorted(seen.values(), key=lambda x: x["score"], reverse=True)

        logger.info(f"    → After deduplication: {len(all_chunks)} → {len(seen)} unique chunks")

        return unique_sorted[:k]

    def get_metrics(self) -> Dict:
        """Return performance metrics

        Returns:
            Metrics dict with:
            - total_queries: Total number of queries processed
            - strategy_distribution: Percentage by strategy
            - latency_p50/p95/p99/mean: Latency percentiles (ms)

        Examples:
            >>> metrics = pipeline.get_metrics()
            {
                "total_queries": 100,
                "strategy_distribution": {"vector": 70.0, "hybrid": 20.0, "decompose": 10.0},
                "latency_p50": 250.5,
                "latency_p95": 485.2,
                "latency_p99": 620.1,
                "latency_mean": 320.8
            }
        """
        if not self.metrics["latencies"]:
            return {}

        latencies = sorted(self.metrics["latencies"])
        n = len(latencies)

        return {
            "total_queries": self.metrics["total_queries"],
            "strategy_distribution": {
                k: (v / self.metrics["total_queries"] * 100) if self.metrics["total_queries"] > 0 else 0
                for k, v in self.metrics["strategy_counts"].items()
            },
            "latency_p50": latencies[n // 2],
            "latency_p95": latencies[int(n * 0.95)] if n > 1 else latencies[0],
            "latency_p99": latencies[int(n * 0.99)] if n > 1 else latencies[0],
            "latency_mean": sum(latencies) / n
        }
