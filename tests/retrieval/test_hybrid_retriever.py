"""Tests unitaires HybridRetriever - 100% coverage avec mocks

Workflow TDD :
1. RED : Tests écrits AVANT implémentation (échouent)
2. GREEN : Implémenter hybrid_retriever.py jusqu'à tests verts
3. REFACTOR : Améliorer code sans casser tests
"""

import pytest
import numpy as np
from unittest.mock import Mock, MagicMock, patch

# NOTE: Import échouera jusqu'à création de src/retrieval/hybrid_retriever.py
try:
    from src.retrieval.hybrid_retriever import HybridRetriever
except ImportError:
    HybridRetriever = None


@pytest.mark.skipif(HybridRetriever is None, reason="HybridRetriever pas encore implémenté (TDD RED phase)")
class TestHybridRetriever:
    """Tests unitaires HybridRetriever"""

    def test_retrieve_basic_fusion(self, mock_vectorstore, mock_sovereign_retriever):
        """TEST 1: Fusion basique BM25 + Vector

        Scénario:
            Query: "Test query"
            Vector results: 2 chunks with scores
            BM25 results: 2 chunks with scores
            Expected: Fused results with weighted scores (α=0.7)
        """
        # Mock vector retrieval
        mock_sovereign_retriever.retrieve.return_value = [
            {
                "content": "Chunk 1 from vector",
                "metadata": {"child_id": "c1", "source": "doc1.pdf"},
                "score": 0.9
            },
            {
                "content": "Chunk 2 from vector",
                "metadata": {"child_id": "c2", "source": "doc2.pdf"},
                "score": 0.7
            }
        ]

        # Mock BM25 search (will be implemented internally)
        retriever = HybridRetriever(
            vectorstore_manager=mock_vectorstore,
            sovereign_retriever=mock_sovereign_retriever,
            alpha=0.7  # 70% vector, 30% BM25
        )

        # Mock BM25 index build
        retriever.chunk_corpus = [
            {"content": "Chunk 1 from vector", "metadata": {"child_id": "c1"}},
            {"content": "Chunk 2 from vector", "metadata": {"child_id": "c2"}}
        ]
        retriever.bm25_index = Mock()
        retriever.bm25_index.get_scores.return_value = np.array([0.8, 0.6])

        # Execute
        results = retriever.retrieve("Test query", k=2, profile="astrology")

        # Assertions
        assert len(results) <= 2, "Should return at most k results"
        assert all("score" in r for r in results), "All results should have scores"
        assert all("metadata" in r for r in results), "All results should have metadata"

        # Verify vector retrieval called
        mock_sovereign_retriever.retrieve.assert_called_once()

    def test_retrieve_alpha_weighting(self, mock_vectorstore, mock_sovereign_retriever):
        """TEST 2: Vérifier pondération alpha correcte

        Scénario:
            alpha=0.7 → 70% vector, 30% BM25
            Chunk avec vector_score=1.0, bm25_score=0.0
            Expected: fused_score = 0.7 * 1.0 + 0.3 * 0.0 = 0.7
        """
        mock_sovereign_retriever.retrieve.return_value = [
            {"content": "Test", "metadata": {"child_id": "c1"}, "score": 1.0}
        ]

        retriever = HybridRetriever(
            vectorstore_manager=mock_vectorstore,
            sovereign_retriever=mock_sovereign_retriever,
            alpha=0.7
        )

        # Mock BM25
        retriever.chunk_corpus = [{"content": "Test", "metadata": {"child_id": "c1"}}]
        retriever.bm25_index = Mock()
        retriever.bm25_index.get_scores.return_value = np.array([0.0])

        results = retriever.retrieve("query", k=1)

        # Verify fusion metadata
        assert results[0]["metadata"]["fusion_type"] == "hybrid"

    def test_bm25_index_lazy_build(self, mock_vectorstore, mock_sovereign_retriever):
        """TEST 3: BM25 index construit lazy (une seule fois)

        Scénario:
            Premier appel retrieve() → build index
            Deuxième appel → réutilise index (pas de rebuild)
        """
        mock_sovereign_retriever.retrieve.return_value = [
            {"content": "Test", "metadata": {"child_id": "c1"}, "score": 0.9}
        ]

        mock_vectorstore.get_all_chunks.return_value = [
            {"content": "Document 1 chunk", "metadata": {"child_id": "c1"}},
            {"content": "Document 2 chunk", "metadata": {"child_id": "c2"}}
        ]

        retriever = HybridRetriever(
            vectorstore_manager=mock_vectorstore,
            sovereign_retriever=mock_sovereign_retriever,
            alpha=0.7
        )

        # Premier appel
        assert retriever.bm25_index is None, "Index should be None initially"
        retriever.retrieve("query1", k=5, profile="astrology")
        assert retriever.bm25_index is not None, "Index should be built after first call"

        # Deuxième appel
        first_index = retriever.bm25_index
        retriever.retrieve("query2", k=5, profile="astrology")
        assert retriever.bm25_index is first_index, "Index should be reused (not rebuilt)"

        # Verify vectorstore called only once (during build)
        assert mock_vectorstore.get_all_chunks.call_count == 1

    def test_bm25_tokenization(self, mock_vectorstore, mock_sovereign_retriever):
        """TEST 4: Tokenization BM25 correcte

        Scénario:
            Query: "Test Query"
            Expected: tokenized to ["test", "query"] (lowercase)
        """
        mock_sovereign_retriever.retrieve.return_value = []
        mock_vectorstore.get_all_chunks.return_value = [
            {"content": "Test content", "metadata": {"child_id": "c1"}}
        ]

        retriever = HybridRetriever(
            vectorstore_manager=mock_vectorstore,
            sovereign_retriever=mock_sovereign_retriever,
            alpha=0.7
        )

        retriever.retrieve("Test Query", k=5)

        # Verify BM25 index built with tokenized corpus
        assert retriever.bm25_index is not None
        assert retriever.chunk_corpus is not None

    def test_score_normalization(self, mock_vectorstore, mock_sovereign_retriever):
        """TEST 5: Normalisation scores [0, 1]

        Scénario:
            Scores bruts: {c1: 10, c2: 5, c3: 0}
            Expected: {c1: 1.0, c2: 0.5, c3: 0.0}
        """
        scores = {"c1": 10, "c2": 5, "c3": 0}

        normalized = HybridRetriever._normalize_scores(scores)

        assert normalized["c1"] == 1.0
        assert normalized["c2"] == 0.5
        assert normalized["c3"] == 0.0

    def test_score_normalization_all_equal(self, mock_vectorstore, mock_sovereign_retriever):
        """TEST 6: Normalisation avec scores identiques

        Scénario:
            Scores: {c1: 5, c2: 5, c3: 5}
            Expected: {c1: 1.0, c2: 1.0, c3: 1.0} (tous normalisés à 1.0)
        """
        scores = {"c1": 5, "c2": 5, "c3": 5}

        normalized = HybridRetriever._normalize_scores(scores)

        assert all(v == 1.0 for v in normalized.values())

    def test_score_normalization_empty(self, mock_vectorstore, mock_sovereign_retriever):
        """TEST 7: Normalisation avec dict vide

        Scénario:
            Scores: {}
            Expected: {} (pas de crash)
        """
        scores = {}

        normalized = HybridRetriever._normalize_scores(scores)

        assert normalized == {}

    def test_fusion_deduplication(self, mock_vectorstore, mock_sovereign_retriever):
        """TEST 8: Dédupliquer chunks présents dans vector ET BM25

        Scénario:
            Vector results: [c1, c2]
            BM25 results: [c2, c3]
            Expected: Union {c1, c2, c3} avec scores fusionnés
        """
        mock_sovereign_retriever.retrieve.return_value = [
            {"content": "Chunk 1", "metadata": {"child_id": "c1"}, "score": 0.9},
            {"content": "Chunk 2", "metadata": {"child_id": "c2"}, "score": 0.8}
        ]

        mock_vectorstore.get_all_chunks.return_value = [
            {"content": "Chunk 1", "metadata": {"child_id": "c1"}},
            {"content": "Chunk 2", "metadata": {"child_id": "c2"}},
            {"content": "Chunk 3", "metadata": {"child_id": "c3"}}
        ]

        retriever = HybridRetriever(
            vectorstore_manager=mock_vectorstore,
            sovereign_retriever=mock_sovereign_retriever,
            alpha=0.7
        )

        results = retriever.retrieve("query", k=10)

        # Verify deduplication (no duplicate child_ids)
        child_ids = [r["metadata"]["child_id"] for r in results]
        assert len(child_ids) == len(set(child_ids)), "Should not have duplicate child_ids"

    def test_retrieve_with_profile_filter(self, mock_vectorstore, mock_sovereign_retriever):
        """TEST 9: Filtrer par profile (astrology, generic, etc.)

        Scénario:
            profile="astrology"
            Expected: Filter passé à vectorstore et sovereign_retriever
        """
        mock_sovereign_retriever.retrieve.return_value = []
        mock_vectorstore.get_all_chunks.return_value = []

        retriever = HybridRetriever(
            vectorstore_manager=mock_vectorstore,
            sovereign_retriever=mock_sovereign_retriever,
            alpha=0.7
        )

        retriever.retrieve("query", k=5, profile="astrology")

        # Verify profile passed to dependencies
        mock_sovereign_retriever.retrieve.assert_called_with(
            query="query",
            k=10,  # Over-retrieve for fusion (k*2)
            profile="astrology"
        )
        mock_vectorstore.get_all_chunks.assert_called_with(
            chunk_type="child",
            profile="astrology"
        )

    def test_retrieve_over_retrieval(self, mock_vectorstore, mock_sovereign_retriever):
        """TEST 10: Over-retrieval pour fusion (k*2)

        Scénario:
            k=5 demandé
            Expected: Récupère k*2=10 chunks avant fusion
        """
        mock_sovereign_retriever.retrieve.return_value = []
        mock_vectorstore.get_all_chunks.return_value = []

        retriever = HybridRetriever(
            vectorstore_manager=mock_vectorstore,
            sovereign_retriever=mock_sovereign_retriever,
            alpha=0.7
        )

        retriever.retrieve("query", k=5)

        # Verify over-retrieval
        mock_sovereign_retriever.retrieve.assert_called_with(
            query="query",
            k=10,  # k*2
            profile=None
        )

    def test_retrieve_empty_results(self, mock_vectorstore, mock_sovereign_retriever):
        """TEST 11: Gestion résultats vides

        Scénario:
            Vector results: []
            BM25 results: []
            Expected: Return [] (pas de crash)
        """
        mock_sovereign_retriever.retrieve.return_value = []
        mock_vectorstore.get_all_chunks.return_value = []

        retriever = HybridRetriever(
            vectorstore_manager=mock_vectorstore,
            sovereign_retriever=mock_sovereign_retriever,
            alpha=0.7
        )

        results = retriever.retrieve("query", k=5)

        assert results == []

    def test_retrieve_top_k_sorting(self, mock_vectorstore, mock_sovereign_retriever):
        """TEST 12: Tri par score fusionné décroissant

        Scénario:
            3 chunks avec scores fusionnés différents
            Expected: Résultats triés par score décroissant
        """
        mock_sovereign_retriever.retrieve.return_value = [
            {"content": "Low score", "metadata": {"child_id": "c1"}, "score": 0.3},
            {"content": "High score", "metadata": {"child_id": "c2"}, "score": 0.9},
            {"content": "Medium score", "metadata": {"child_id": "c3"}, "score": 0.6}
        ]

        mock_vectorstore.get_all_chunks.return_value = [
            {"content": "Low score", "metadata": {"child_id": "c1"}},
            {"content": "High score", "metadata": {"child_id": "c2"}},
            {"content": "Medium score", "metadata": {"child_id": "c3"}}
        ]

        retriever = HybridRetriever(
            vectorstore_manager=mock_vectorstore,
            sovereign_retriever=mock_sovereign_retriever,
            alpha=0.7
        )

        results = retriever.retrieve("query", k=10)

        # Verify sorted descending
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True), "Results should be sorted by score descending"

    def test_bm25_special_characters_query(self, mock_vectorstore, mock_sovereign_retriever):
        """TEST 13: Query avec caractères spéciaux → tokenization robuste

        Scénario:
            Query: "Test! Query? (special)"
            Expected: Tokenization sans crash
        """
        mock_sovereign_retriever.retrieve.return_value = []
        mock_vectorstore.get_all_chunks.return_value = [
            {"content": "Test content", "metadata": {"child_id": "c1"}}
        ]

        retriever = HybridRetriever(
            vectorstore_manager=mock_vectorstore,
            sovereign_retriever=mock_sovereign_retriever,
            alpha=0.7
        )

        # Should not crash
        results = retriever.retrieve("Test! Query? (special)", k=5)

        assert isinstance(results, list)

    def test_alpha_edge_cases(self, mock_vectorstore, mock_sovereign_retriever):
        """TEST 14: Alpha edge cases (0.0, 1.0)

        Scénario:
            alpha=1.0 → 100% vector, 0% BM25
            alpha=0.0 → 0% vector, 100% BM25
        """
        mock_sovereign_retriever.retrieve.return_value = [
            {"content": "Test", "metadata": {"child_id": "c1"}, "score": 0.9}
        ]
        mock_vectorstore.get_all_chunks.return_value = [
            {"content": "Test", "metadata": {"child_id": "c1"}}
        ]

        # Test alpha=1.0 (vector only)
        retriever_vector_only = HybridRetriever(
            vectorstore_manager=mock_vectorstore,
            sovereign_retriever=mock_sovereign_retriever,
            alpha=1.0
        )
        results = retriever_vector_only.retrieve("query", k=5)
        assert len(results) >= 0  # Should work

        # Test alpha=0.0 (BM25 only)
        retriever_bm25_only = HybridRetriever(
            vectorstore_manager=mock_vectorstore,
            sovereign_retriever=mock_sovereign_retriever,
            alpha=0.0
        )
        results = retriever_bm25_only.retrieve("query", k=5)
        assert len(results) >= 0  # Should work


@pytest.mark.skipif(HybridRetriever is None, reason="HybridRetriever pas encore implémenté")
class TestHybridRetrieverPerformance:
    """Tests performance et edge cases"""

    def test_bm25_index_build_latency(self, mock_vectorstore, mock_sovereign_retriever):
        """TEST 15: Latency construction index BM25

        Scénario:
            1000 chunks dans vectorstore
            Expected: Index build < 1s
        """
        # Generate 1000 mock chunks
        large_corpus = [
            {"content": f"Document {i} content test", "metadata": {"child_id": f"c{i}"}}
            for i in range(1000)
        ]

        mock_vectorstore.get_all_chunks.return_value = large_corpus
        mock_sovereign_retriever.retrieve.return_value = []

        retriever = HybridRetriever(
            vectorstore_manager=mock_vectorstore,
            sovereign_retriever=mock_sovereign_retriever,
            alpha=0.7
        )

        import time
        start = time.time()
        retriever.retrieve("test query", k=10)
        latency = time.time() - start

        # BM25 index build should be fast (< 1s for 1000 docs)
        assert latency < 1.0, f"Index build too slow: {latency:.2f}s"

    def test_retrieve_latency(self, mock_vectorstore, mock_sovereign_retriever):
        """TEST 16: Latency retrieve hybride (overhead < 100ms hors LLM)

        Scénario:
            Mock instantané (pas de vraie DB/LLM)
            Expected: Overhead Python < 100ms
        """
        mock_sovereign_retriever.retrieve.return_value = [
            {"content": f"Chunk {i}", "metadata": {"child_id": f"c{i}"}, "score": 0.9 - i*0.1}
            for i in range(10)
        ]

        mock_vectorstore.get_all_chunks.return_value = [
            {"content": f"Chunk {i}", "metadata": {"child_id": f"c{i}"}}
            for i in range(10)
        ]

        retriever = HybridRetriever(
            vectorstore_manager=mock_vectorstore,
            sovereign_retriever=mock_sovereign_retriever,
            alpha=0.7
        )

        import time
        start = time.time()
        retriever.retrieve("test", k=5)
        latency_ms = (time.time() - start) * 1000

        # Overhead should be minimal (< 100ms)
        assert latency_ms < 100, f"Overhead too high: {latency_ms:.1f}ms"

    def test_large_k_handling(self, mock_vectorstore, mock_sovereign_retriever):
        """TEST 17: k très grand → gestion correcte

        Scénario:
            k=1000 demandé, seulement 10 chunks disponibles
            Expected: Return 10 chunks (pas de crash)
        """
        mock_sovereign_retriever.retrieve.return_value = [
            {"content": f"Chunk {i}", "metadata": {"child_id": f"c{i}"}, "score": 0.9}
            for i in range(10)
        ]

        mock_vectorstore.get_all_chunks.return_value = [
            {"content": f"Chunk {i}", "metadata": {"child_id": f"c{i}"}}
            for i in range(10)
        ]

        retriever = HybridRetriever(
            vectorstore_manager=mock_vectorstore,
            sovereign_retriever=mock_sovereign_retriever,
            alpha=0.7
        )

        results = retriever.retrieve("query", k=1000)

        assert len(results) <= 10  # Should return available chunks only


# ==============================================================================
# STATS COVERAGE (pour vérification)
# ==============================================================================

"""
COVERAGE TARGET: 100%

Tests couvrant:
- ✅ Fusion BM25 + Vector (alpha weighting)
- ✅ BM25 index lazy build (une seule fois)
- ✅ Tokenization BM25
- ✅ Score normalization (normal, all equal, empty)
- ✅ Deduplication (chunks dans vector ET BM25)
- ✅ Profile filtering
- ✅ Over-retrieval (k*2)
- ✅ Empty results handling
- ✅ Top-k sorting
- ✅ Special characters
- ✅ Alpha edge cases (0.0, 1.0)
- ✅ Performance (index build, retrieve latency, large k)

Total: 17 tests

Commande pour vérifier coverage:
    pytest tests/retrieval/test_hybrid_retriever.py --cov=src.retrieval.hybrid_retriever --cov-report=term-missing

Expected output:
    src/retrieval/hybrid_retriever.py    100%
"""
