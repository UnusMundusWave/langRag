"""Tests unitaires CrossEncoderReranker - 100% coverage avec mocks

Workflow TDD :
1. RED : Tests écrits AVANT implémentation (échouent)
2. GREEN : Implémenter reranker.py jusqu'à tests verts
3. REFACTOR : Améliorer code sans casser tests
"""

import pytest
import numpy as np
from unittest.mock import Mock, MagicMock, patch

# NOTE: Import échouera jusqu'à création de src/retrieval/reranker.py
try:
    from src.retrieval.reranker import CrossEncoderReranker
except ImportError:
    CrossEncoderReranker = None


@pytest.mark.skipif(CrossEncoderReranker is None, reason="CrossEncoderReranker pas encore implémenté (TDD RED phase)")
class TestCrossEncoderReranker:
    """Tests unitaires CrossEncoderReranker"""

    @patch('src.retrieval.reranker.CrossEncoder')
    def test_rerank_basic(self, mock_cross_encoder_class):
        """TEST 1: Reranking basique de 5 chunks

        Scénario:
            Query: "Test query"
            5 chunks avec scores vector
            Expected: Reranked avec scores CrossEncoder
        """
        # Mock CrossEncoder model
        mock_model = Mock()
        mock_model.predict.return_value = np.array([0.9, 0.7, 0.5, 0.3, 0.1])
        mock_cross_encoder_class.return_value = mock_model

        reranker = CrossEncoderReranker(model_name="test-model")

        chunks = [
            {"content": "Chunk 1", "metadata": {"child_id": "c1"}, "score": 0.8},
            {"content": "Chunk 2", "metadata": {"child_id": "c2"}, "score": 0.7},
            {"content": "Chunk 3", "metadata": {"child_id": "c3"}, "score": 0.6},
            {"content": "Chunk 4", "metadata": {"child_id": "c4"}, "score": 0.5},
            {"content": "Chunk 5", "metadata": {"child_id": "c5"}, "score": 0.4}
        ]

        results = reranker.rerank("Test query", chunks, top_k=5)

        # Assertions
        assert len(results) == 5, "Should return top_k results"
        assert all("score" in r for r in results), "All results should have scores"
        assert all("metadata" in r for r in results), "All results should have metadata"

        # Verify CrossEncoder called
        mock_model.predict.assert_called_once()
        call_args = mock_model.predict.call_args[0][0]
        assert len(call_args) == 5, "Should predict for all 5 chunks"
        assert all(pair[0] == "Test query" for pair in call_args), "All pairs should have query"

    @patch('src.retrieval.reranker.CrossEncoder')
    def test_rerank_top_k_filtering(self, mock_cross_encoder_class):
        """TEST 2: Filtrer top-k résultats (k=3 sur 10 chunks)

        Scénario:
            10 chunks, top_k=3
            Expected: Retourne seulement 3 meilleurs scores
        """
        mock_model = Mock()
        mock_model.predict.return_value = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.5, 0.05])
        mock_cross_encoder_class.return_value = mock_model

        reranker = CrossEncoderReranker()

        chunks = [
            {"content": f"Chunk {i}", "metadata": {"child_id": f"c{i}"}, "score": 0.5}
            for i in range(10)
        ]

        results = reranker.rerank("query", chunks, top_k=3)

        # Should return only top 3
        assert len(results) == 3

        # Verify sorted descending
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    @patch('src.retrieval.reranker.CrossEncoder')
    def test_rerank_score_ordering(self, mock_cross_encoder_class):
        """TEST 3: Tri par score CrossEncoder décroissant

        Scénario:
            Chunks avec scores désordonnés
            Expected: Résultats triés par score CrossEncoder (pas vector)
        """
        mock_model = Mock()
        # Scores inversés par rapport aux chunks
        mock_model.predict.return_value = np.array([0.3, 0.7, 0.9, 0.1])
        mock_cross_encoder_class.return_value = mock_model

        reranker = CrossEncoderReranker()

        chunks = [
            {"content": "Low CE score", "metadata": {"child_id": "c1"}, "score": 0.9},  # Vector high
            {"content": "Medium CE score", "metadata": {"child_id": "c2"}, "score": 0.7},
            {"content": "High CE score", "metadata": {"child_id": "c3"}, "score": 0.5},
            {"content": "Lowest CE score", "metadata": {"child_id": "c4"}, "score": 0.3}
        ]

        results = reranker.rerank("query", chunks, top_k=4)

        # Verify sorted by CrossEncoder score (c3 first with 0.9)
        assert results[0]["metadata"]["child_id"] == "c3", "Highest CE score should be first"
        assert results[0]["score"] == 0.9
        assert results[-1]["metadata"]["child_id"] == "c4", "Lowest CE score should be last"

    @patch('src.retrieval.reranker.CrossEncoder')
    def test_rerank_empty_chunks(self, mock_cross_encoder_class):
        """TEST 4: Gestion chunks vides

        Scénario:
            chunks = []
            Expected: Return [] (pas de crash)
        """
        mock_model = Mock()
        mock_cross_encoder_class.return_value = mock_model

        reranker = CrossEncoderReranker()

        results = reranker.rerank("query", [], top_k=5)

        assert results == []
        # CrossEncoder should NOT be called
        mock_model.predict.assert_not_called()

    @patch('src.retrieval.reranker.CrossEncoder')
    def test_rerank_top_k_larger_than_chunks(self, mock_cross_encoder_class):
        """TEST 5: top_k > nombre chunks disponibles

        Scénario:
            3 chunks, top_k=10
            Expected: Retourne les 3 chunks (pas de crash)
        """
        mock_model = Mock()
        mock_model.predict.return_value = np.array([0.9, 0.7, 0.5])
        mock_cross_encoder_class.return_value = mock_model

        reranker = CrossEncoderReranker()

        chunks = [
            {"content": f"Chunk {i}", "metadata": {"child_id": f"c{i}"}, "score": 0.5}
            for i in range(3)
        ]

        results = reranker.rerank("query", chunks, top_k=10)

        assert len(results) == 3  # Should return all available

    @patch('src.retrieval.reranker.CrossEncoder')
    def test_rerank_metadata_preservation(self, mock_cross_encoder_class):
        """TEST 6: Préserver metadata originales

        Scénario:
            Chunks avec metadata complexes
            Expected: Metadata préservées + ajout "reranker" key
        """
        mock_model = Mock()
        mock_model.predict.return_value = np.array([0.9, 0.7])
        mock_cross_encoder_class.return_value = mock_model

        reranker = CrossEncoderReranker()

        chunks = [
            {
                "content": "Chunk 1",
                "metadata": {
                    "child_id": "c1",
                    "source": "doc1.pdf",
                    "page": 5,
                    "custom_field": "value1"
                },
                "score": 0.8
            },
            {
                "content": "Chunk 2",
                "metadata": {
                    "child_id": "c2",
                    "source": "doc2.pdf",
                    "page": 10
                },
                "score": 0.7
            }
        ]

        results = reranker.rerank("query", chunks, top_k=2)

        # Verify metadata preserved
        assert results[0]["metadata"]["child_id"] == "c1"
        assert results[0]["metadata"]["source"] == "doc1.pdf"
        assert results[0]["metadata"]["page"] == 5
        assert results[0]["metadata"]["custom_field"] == "value1"

        # Verify reranker metadata added
        assert results[0]["metadata"]["reranker"] == "cross-encoder"
        assert results[1]["metadata"]["reranker"] == "cross-encoder"

    @patch('src.retrieval.reranker.CrossEncoder')
    def test_rerank_special_characters_content(self, mock_cross_encoder_class):
        """TEST 7: Chunks avec caractères spéciaux → pas de crash

        Scénario:
            Content: émojis, accents, unicode
            Expected: Pas de crash, reranking fonctionne
        """
        mock_model = Mock()
        mock_model.predict.return_value = np.array([0.9, 0.7])
        mock_cross_encoder_class.return_value = mock_model

        reranker = CrossEncoderReranker()

        chunks = [
            {"content": "Chunk avec émojis 🔥🚀", "metadata": {"child_id": "c1"}, "score": 0.8},
            {"content": "Chunk avec accents éàç", "metadata": {"child_id": "c2"}, "score": 0.7}
        ]

        results = reranker.rerank("Query avec émojis 🔥", chunks, top_k=2)

        assert len(results) == 2
        assert isinstance(results, list)

    @patch('src.retrieval.reranker.CrossEncoder')
    def test_rerank_default_model_name(self, mock_cross_encoder_class):
        """TEST 8: Vérifier model name par défaut

        Scénario:
            Pas de model_name fourni
            Expected: Utilise "cross-encoder/ms-marco-MiniLM-L-6-v2"
        """
        mock_model = Mock()
        mock_cross_encoder_class.return_value = mock_model

        reranker = CrossEncoderReranker()

        # Verify default model loaded
        mock_cross_encoder_class.assert_called_once_with("cross-encoder/ms-marco-MiniLM-L-6-v2")

    @patch('src.retrieval.reranker.CrossEncoder')
    def test_rerank_custom_model_name(self, mock_cross_encoder_class):
        """TEST 9: Model name custom

        Scénario:
            model_name="custom-model"
            Expected: Load custom model
        """
        mock_model = Mock()
        mock_cross_encoder_class.return_value = mock_model

        reranker = CrossEncoderReranker(model_name="custom-model")

        mock_cross_encoder_class.assert_called_once_with("custom-model")

    @patch('src.retrieval.reranker.CrossEncoder')
    def test_rerank_query_chunk_pairing(self, mock_cross_encoder_class):
        """TEST 10: Vérifier paires (query, chunk) correctes

        Scénario:
            Query: "Test query"
            3 chunks
            Expected: 3 paires [[query, chunk1], [query, chunk2], [query, chunk3]]
        """
        mock_model = Mock()
        mock_model.predict.return_value = np.array([0.9, 0.7, 0.5])
        mock_cross_encoder_class.return_value = mock_model

        reranker = CrossEncoderReranker()

        chunks = [
            {"content": "Chunk A content", "metadata": {"child_id": "c1"}, "score": 0.8},
            {"content": "Chunk B content", "metadata": {"child_id": "c2"}, "score": 0.7},
            {"content": "Chunk C content", "metadata": {"child_id": "c3"}, "score": 0.6}
        ]

        reranker.rerank("Test query", chunks, top_k=3)

        # Verify pairs
        call_args = mock_model.predict.call_args[0][0]
        assert call_args[0] == ["Test query", "Chunk A content"]
        assert call_args[1] == ["Test query", "Chunk B content"]
        assert call_args[2] == ["Test query", "Chunk C content"]


@pytest.mark.skipif(CrossEncoderReranker is None, reason="CrossEncoderReranker pas encore implémenté")
class TestCrossEncoderRerankerPerformance:
    """Tests performance et edge cases"""

    @patch('src.retrieval.reranker.CrossEncoder')
    def test_rerank_latency(self, mock_cross_encoder_class):
        """TEST 11: Latency overhead (hors CrossEncoder)

        Scénario:
            Mock instantané, mesure overhead Python
            Expected: < 50ms overhead
        """
        mock_model = Mock()
        mock_model.predict.return_value = np.array([0.9, 0.7, 0.5])
        mock_cross_encoder_class.return_value = mock_model

        reranker = CrossEncoderReranker()

        chunks = [
            {"content": f"Chunk {i}", "metadata": {"child_id": f"c{i}"}, "score": 0.5}
            for i in range(10)
        ]

        import time
        start = time.time()
        reranker.rerank("query", chunks, top_k=5)
        latency_ms = (time.time() - start) * 1000

        # Overhead should be minimal (< 50ms)
        assert latency_ms < 50, f"Overhead too high: {latency_ms:.1f}ms"

    @patch('src.retrieval.reranker.CrossEncoder')
    def test_rerank_large_batch(self, mock_cross_encoder_class):
        """TEST 12: Batch de 100 chunks → gestion correcte

        Scénario:
            100 chunks, top_k=10
            Expected: Pas de crash, retourne 10 meilleurs
        """
        mock_model = Mock()
        mock_model.predict.return_value = np.random.rand(100)
        mock_cross_encoder_class.return_value = mock_model

        reranker = CrossEncoderReranker()

        chunks = [
            {"content": f"Chunk {i}", "metadata": {"child_id": f"c{i}"}, "score": 0.5}
            for i in range(100)
        ]

        results = reranker.rerank("query", chunks, top_k=10)

        assert len(results) == 10
        assert all("score" in r for r in results)


# ==============================================================================
# STATS COVERAGE (pour vérification)
# ==============================================================================

"""
COVERAGE TARGET: 100%

Tests couvrant:
- ✅ Reranking basique
- ✅ Top-k filtering
- ✅ Score ordering (tri décroissant)
- ✅ Empty chunks handling
- ✅ top_k > len(chunks)
- ✅ Metadata preservation
- ✅ Special characters (émojis, accents)
- ✅ Default model name
- ✅ Custom model name
- ✅ Query-chunk pairing
- ✅ Performance (latency, large batch)

Total: 12 tests

Commande pour vérifier coverage:
    pytest tests/retrieval/test_reranker.py --cov=src.retrieval.reranker --cov-report=term-missing

Expected output:
    src/retrieval/reranker.py    100%
"""
