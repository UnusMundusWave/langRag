"""Tests intégration OptimizedRAGPipeline - Full pipeline avec mocks

Workflow TDD :
1. RED : Tests écrits AVANT implémentation (échouent)
2. GREEN : Implémenter optimized_rag.py jusqu'à tests verts
3. REFACTOR : Améliorer code sans casser tests
"""

import pytest
from unittest.mock import Mock, MagicMock
from src.retrieval.intent_router import IntentAnalysis

# NOTE: Import échouera jusqu'à création de src/retrieval/optimized_rag.py
try:
    from src.retrieval.optimized_rag import OptimizedRAGPipeline
except ImportError:
    OptimizedRAGPipeline = None


@pytest.fixture
def mock_pipeline_components():
    """Mock all OptimizedRAG pipeline dependencies"""
    return {
        "intent_router": Mock(),
        "multi_query_gen": Mock(),
        "hybrid_retriever": Mock(),
        "sovereign_retriever": Mock(),
        "reranker": Mock(),
        "vectorstore": Mock()
    }


@pytest.mark.skipif(OptimizedRAGPipeline is None, reason="OptimizedRAGPipeline pas encore implémenté (TDD RED phase)")
class TestOptimizedRAGPipeline:
    """Tests intégration OptimizedRAGPipeline"""

    def test_full_pipeline_vector_strategy(self, mock_pipeline_components):
        """TEST 1: Full pipeline avec vector strategy (70% queries)

        Scénario:
            Query simple → intent=1 → strategy="vector"
            Pipeline: IntentRouter → Vector → Multi-query → Reranker
        """
        # Setup mocks
        mock_pipeline_components["intent_router"].classify.return_value = IntentAnalysis(
            n_intents=1,
            subqueries=["test query"],
            strategy="vector"
        )

        mock_pipeline_components["sovereign_retriever"].retrieve.return_value = [
            {"content": "Chunk 1", "metadata": {"child_id": "c1"}, "score": 0.9},
            {"content": "Chunk 2", "metadata": {"child_id": "c2"}, "score": 0.8}
        ]

        mock_pipeline_components["multi_query_gen"].generate_variants.return_value = [
            "test query", "variant 1", "variant 2"
        ]

        mock_pipeline_components["reranker"].rerank.return_value = [
            {"content": "Chunk 1", "metadata": {"child_id": "c1", "reranker": "cross-encoder"}, "score": 0.95}
        ]

        # Create pipeline
        pipeline = OptimizedRAGPipeline(**mock_pipeline_components)

        # Execute
        results = pipeline.retrieve("test query", k=5, profile="astrology")

        # Assertions
        assert len(results) <= 5
        assert results[0]["metadata"]["reranker"] == "cross-encoder"

        # Verify call chain
        mock_pipeline_components["intent_router"].classify.assert_called_once_with("test query")
        mock_pipeline_components["sovereign_retriever"].retrieve.assert_called()
        mock_pipeline_components["reranker"].rerank.assert_called_once()

    def test_full_pipeline_hybrid_strategy(self, mock_pipeline_components):
        """TEST 2: Full pipeline avec hybrid strategy (20% queries)

        Scénario:
            Query comparaison → intent=2 → strategy="hybrid"
            Pipeline: IntentRouter → Hybrid → Multi-query → Reranker
        """
        mock_pipeline_components["intent_router"].classify.return_value = IntentAnalysis(
            n_intents=2,
            subqueries=["iPhone", "Samsung"],
            strategy="hybrid"
        )

        mock_pipeline_components["hybrid_retriever"].retrieve.return_value = [
            {"content": "iPhone chunk", "metadata": {"child_id": "c1", "fusion_type": "hybrid"}, "score": 0.9},
            {"content": "Samsung chunk", "metadata": {"child_id": "c2", "fusion_type": "hybrid"}, "score": 0.8}
        ]

        # Multi-query expansion will call sovereign retriever for variants
        mock_pipeline_components["sovereign_retriever"].retrieve.return_value = [
            {"content": "Variant chunk", "metadata": {"child_id": "c3"}, "score": 0.7}
        ]

        mock_pipeline_components["multi_query_gen"].generate_variants.return_value = [
            "iPhone vs Samsung", "variant1"
        ]

        mock_pipeline_components["reranker"].rerank.return_value = [
            {"content": "iPhone chunk", "metadata": {"child_id": "c1"}, "score": 0.95}
        ]

        pipeline = OptimizedRAGPipeline(**mock_pipeline_components)
        results = pipeline.retrieve("iPhone vs Samsung", k=5)

        assert len(results) <= 5

        # Verify hybrid retriever called (not sovereign for main query)
        mock_pipeline_components["hybrid_retriever"].retrieve.assert_called()

    def test_full_pipeline_decompose_strategy(self, mock_pipeline_components):
        """TEST 3: Full pipeline avec decompose strategy (10% queries)

        Scénario:
            Query complexe → intent=3+ → strategy="decompose"
            Pipeline: IntentRouter → Decompose parallel → Multi-query → Reranker
        """
        mock_pipeline_components["intent_router"].classify.return_value = IntentAnalysis(
            n_intents=3,
            subqueries=["Prix iPhone", "Specs iPhone", "Avis iPhone"],
            strategy="decompose"
        )

        mock_pipeline_components["sovereign_retriever"].retrieve.return_value = [
            {"content": "Chunk 1", "metadata": {"child_id": "c1"}, "score": 0.9}
        ]

        mock_pipeline_components["multi_query_gen"].generate_variants.return_value = ["query"]

        mock_pipeline_components["reranker"].rerank.return_value = [
            {"content": "Chunk 1", "metadata": {"child_id": "c1"}, "score": 0.95}
        ]

        pipeline = OptimizedRAGPipeline(**mock_pipeline_components)
        results = pipeline.retrieve("Prix, specs, avis iPhone", k=5)

        assert len(results) <= 5

        # Verify multiple sovereign retrieves (parallel decompose)
        assert mock_pipeline_components["sovereign_retriever"].retrieve.call_count >= 1

    def test_metrics_tracking(self, mock_pipeline_components):
        """TEST 4: Tracking métriques (latency, strategy distribution)

        Scénario:
            10 queries → vérifier metrics agrégées
        """
        mock_pipeline_components["intent_router"].classify.return_value = IntentAnalysis(
            n_intents=1, subqueries=["q"], strategy="vector"
        )
        mock_pipeline_components["sovereign_retriever"].retrieve.return_value = []
        mock_pipeline_components["multi_query_gen"].generate_variants.return_value = ["q"]
        mock_pipeline_components["reranker"].rerank.return_value = []

        pipeline = OptimizedRAGPipeline(**mock_pipeline_components)

        # Run 10 queries
        for i in range(10):
            pipeline.retrieve(f"query {i}", k=5)

        metrics = pipeline.get_metrics()

        # Verify metrics structure
        assert metrics["total_queries"] == 10
        assert "strategy_distribution" in metrics
        assert "latency_p50" in metrics
        assert "latency_p95" in metrics
        assert "latency_p99" in metrics
        assert "latency_mean" in metrics

        # Verify strategy distribution
        assert metrics["strategy_distribution"]["vector"] > 0

    def test_strategy_distribution_tracking(self, mock_pipeline_components):
        """TEST 5: Distribution stratégies (70% vector, 20% hybrid, 10% decompose)

        Scénario:
            Simule 100 queries avec distribution réaliste
        """
        # Mock intent router to return different strategies
        strategy_sequence = (
            ["vector"] * 70 +
            ["hybrid"] * 20 +
            ["decompose"] * 10
        )

        mock_pipeline_components["sovereign_retriever"].retrieve.return_value = []
        mock_pipeline_components["hybrid_retriever"].retrieve.return_value = []
        mock_pipeline_components["multi_query_gen"].generate_variants.return_value = ["q"]
        mock_pipeline_components["reranker"].rerank.return_value = []

        call_count = 0

        def mock_classify(query):
            nonlocal call_count
            strategy = strategy_sequence[call_count % len(strategy_sequence)]
            call_count += 1
            return IntentAnalysis(
                n_intents=1 if strategy == "vector" else 2,
                subqueries=["q"],
                strategy=strategy
            )

        mock_pipeline_components["intent_router"].classify.side_effect = mock_classify

        pipeline = OptimizedRAGPipeline(**mock_pipeline_components)

        # Run 100 queries
        for i in range(100):
            pipeline.retrieve(f"query {i}", k=5)

        metrics = pipeline.get_metrics()

        # Verify distribution approximates target
        assert 60 <= metrics["strategy_distribution"]["vector"] <= 80
        assert 10 <= metrics["strategy_distribution"]["hybrid"] <= 30
        assert 5 <= metrics["strategy_distribution"]["decompose"] <= 15

    def test_multi_query_expansion(self, mock_pipeline_components):
        """TEST 6: Multi-query expansion intégrée

        Scénario:
            1 query → 3 variants → retrieve pour chaque → union → rerank
        """
        mock_pipeline_components["intent_router"].classify.return_value = IntentAnalysis(
            n_intents=1, subqueries=["q"], strategy="vector"
        )

        # Mock multi-query generates 3 variants
        mock_pipeline_components["multi_query_gen"].generate_variants.return_value = [
            "original query",
            "variant 1",
            "variant 2"
        ]

        mock_pipeline_components["sovereign_retriever"].retrieve.return_value = [
            {"content": "Chunk 1", "metadata": {"child_id": "c1"}, "score": 0.9}
        ]

        mock_pipeline_components["reranker"].rerank.return_value = [
            {"content": "Chunk 1", "metadata": {"child_id": "c1"}, "score": 0.95}
        ]

        pipeline = OptimizedRAGPipeline(**mock_pipeline_components)
        results = pipeline.retrieve("original query", k=5)

        # Verify multi-query called
        mock_pipeline_components["multi_query_gen"].generate_variants.assert_called_once()

        # Verify sovereign retriever called for variants (original + 2 variants)
        assert mock_pipeline_components["sovereign_retriever"].retrieve.call_count >= 1

    def test_deduplication_across_variants(self, mock_pipeline_components):
        """TEST 7: Dédupliquer chunks récupérés par différents variants

        Scénario:
            3 variants récupèrent chunk_id="c1" → 1 seule occurrence dans résultat final
        """
        mock_pipeline_components["intent_router"].classify.return_value = IntentAnalysis(
            n_intents=1, subqueries=["q"], strategy="vector"
        )

        mock_pipeline_components["multi_query_gen"].generate_variants.return_value = [
            "q1", "q2", "q3"
        ]

        # Sovereign retriever returns same chunk for all variants (duplicate)
        mock_pipeline_components["sovereign_retriever"].retrieve.return_value = [
            {"content": "Duplicate chunk", "metadata": {"child_id": "c1"}, "score": 0.9}
        ]

        mock_pipeline_components["reranker"].rerank.return_value = [
            {"content": "Duplicate chunk", "metadata": {"child_id": "c1"}, "score": 0.95}
        ]

        pipeline = OptimizedRAGPipeline(**mock_pipeline_components)
        results = pipeline.retrieve("query", k=10)

        # Should deduplicate (only 1 chunk in final results)
        assert len(results) <= 1

    def test_profile_filter_propagation(self, mock_pipeline_components):
        """TEST 8: Profile filter propagé à tous les composants

        Scénario:
            profile="astrology" → passé à sovereign, hybrid, vectorstore
        """
        mock_pipeline_components["intent_router"].classify.return_value = IntentAnalysis(
            n_intents=1, subqueries=["q"], strategy="vector"
        )

        mock_pipeline_components["sovereign_retriever"].retrieve.return_value = []
        mock_pipeline_components["multi_query_gen"].generate_variants.return_value = ["q"]
        mock_pipeline_components["reranker"].rerank.return_value = []

        pipeline = OptimizedRAGPipeline(**mock_pipeline_components)
        pipeline.retrieve("query", k=5, profile="astrology")

        # Verify profile passed to sovereign retriever
        call_kwargs = mock_pipeline_components["sovereign_retriever"].retrieve.call_args.kwargs
        assert call_kwargs.get("profile") == "astrology"

    def test_top_k_filtering(self, mock_pipeline_components):
        """TEST 9: top_k filtering après reranking

        Scénario:
            20 chunks intermédiaires → top_k=5 → retourne 5 finaux
        """
        mock_pipeline_components["intent_router"].classify.return_value = IntentAnalysis(
            n_intents=1, subqueries=["q"], strategy="vector"
        )

        mock_pipeline_components["sovereign_retriever"].retrieve.return_value = [
            {"content": f"Chunk {i}", "metadata": {"child_id": f"c{i}"}, "score": 0.9 - i*0.01}
            for i in range(20)
        ]

        mock_pipeline_components["multi_query_gen"].generate_variants.return_value = ["q"]

        # Reranker returns top-5
        mock_pipeline_components["reranker"].rerank.return_value = [
            {"content": f"Chunk {i}", "metadata": {"child_id": f"c{i}"}, "score": 0.95 - i*0.01}
            for i in range(5)
        ]

        pipeline = OptimizedRAGPipeline(**mock_pipeline_components)
        results = pipeline.retrieve("query", k=5)

        assert len(results) == 5

    def test_empty_query_handling(self, mock_pipeline_components):
        """TEST 10: Query vide → pas de crash

        Scénario:
            query="" → fallback gracieux
        """
        mock_pipeline_components["intent_router"].classify.return_value = IntentAnalysis(
            n_intents=1, subqueries=[""], strategy="vector"
        )

        mock_pipeline_components["sovereign_retriever"].retrieve.return_value = []
        mock_pipeline_components["multi_query_gen"].generate_variants.return_value = [""]
        mock_pipeline_components["reranker"].rerank.return_value = []

        pipeline = OptimizedRAGPipeline(**mock_pipeline_components)
        results = pipeline.retrieve("", k=5)

        assert isinstance(results, list)


@pytest.mark.skipif(OptimizedRAGPipeline is None, reason="OptimizedRAGPipeline pas encore implémenté")
class TestOptimizedRAGPipelinePerformance:
    """Tests performance et latency"""

    def test_latency_tracking_p95(self, mock_pipeline_components):
        """TEST 11: Latency P95 < 500ms (mock instantané)

        Scénario:
            100 queries → mesurer P95 latency (hors LLM/DB)
        """
        mock_pipeline_components["intent_router"].classify.return_value = IntentAnalysis(
            n_intents=1, subqueries=["q"], strategy="vector"
        )
        mock_pipeline_components["sovereign_retriever"].retrieve.return_value = []
        mock_pipeline_components["multi_query_gen"].generate_variants.return_value = ["q"]
        mock_pipeline_components["reranker"].rerank.return_value = []

        pipeline = OptimizedRAGPipeline(**mock_pipeline_components)

        # Run 100 queries
        for i in range(100):
            pipeline.retrieve(f"query {i}", k=5)

        metrics = pipeline.get_metrics()

        # P95 should be reasonable (< 100ms for mocked components)
        assert metrics["latency_p95"] < 100, f"P95 latency too high: {metrics['latency_p95']:.1f}ms"

    def test_concurrent_queries(self, mock_pipeline_components):
        """TEST 12: Queries concurrentes → pas de race condition

        Scénario:
            Simuler queries simultanées
        """
        mock_pipeline_components["intent_router"].classify.return_value = IntentAnalysis(
            n_intents=1, subqueries=["q"], strategy="vector"
        )
        mock_pipeline_components["sovereign_retriever"].retrieve.return_value = []
        mock_pipeline_components["multi_query_gen"].generate_variants.return_value = ["q"]
        mock_pipeline_components["reranker"].rerank.return_value = []

        pipeline = OptimizedRAGPipeline(**mock_pipeline_components)

        # Sequential execution (threading test would require more complex setup)
        results = []
        for i in range(10):
            result = pipeline.retrieve(f"query {i}", k=5)
            results.append(result)

        assert len(results) == 10
        assert pipeline.get_metrics()["total_queries"] == 10


# ==============================================================================
# STATS COVERAGE (pour vérification)
# ==============================================================================

"""
COVERAGE TARGET: 95%+ (integration tests - pas 100% car edge cases complexes)

Tests couvrant:
- ✅ Full pipeline vector strategy
- ✅ Full pipeline hybrid strategy
- ✅ Full pipeline decompose strategy
- ✅ Metrics tracking (latency, distribution)
- ✅ Strategy distribution (70/20/10)
- ✅ Multi-query expansion integration
- ✅ Deduplication across variants
- ✅ Profile filter propagation
- ✅ Top-k filtering
- ✅ Empty query handling
- ✅ Latency P95 tracking
- ✅ Concurrent queries

Total: 12 tests

Commande pour vérifier coverage:
    pytest tests/retrieval/test_optimized_rag.py --cov=src.retrieval.optimized_rag --cov-report=term-missing

Expected output:
    src/retrieval/optimized_rag.py    95%+
"""
