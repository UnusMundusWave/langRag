"""Tests unitaires IntentRouter - 100% coverage avec mocks

Workflow TDD :
1. RED : Tests écrits AVANT implémentation (échouent)
2. GREEN : Implémenter intent_router.py jusqu'à tests verts
3. REFACTOR : Améliorer code sans casser tests
"""

import pytest
import json
from unittest.mock import Mock
from pydantic import ValidationError


# NOTE: Import échouera jusqu'à création de src/retrieval/intent_router.py
# C'est VOULU dans le workflow TDD (RED phase)
try:
    from src.retrieval.intent_router import IntentRouter, IntentAnalysis
except ImportError:
    # Stubs temporaires pour que pytest ne crash pas avant implémentation
    IntentRouter = None
    IntentAnalysis = None


@pytest.mark.skipif(IntentRouter is None, reason="IntentRouter pas encore implémenté (TDD RED phase)")
class TestIntentRouter:
    """Tests unitaires IntentRouter"""

    def test_classify_simple_query(self, mock_llm):
        """TEST 1: Query simple → n_intents=1, strategy=vector

        Scénario:
            Query: "Prix de l'iPhone?"
            Expected: 1 intent, strategy vector, pas de décomposition
        """
        # Mock LLM response
        mock_llm.generate.return_value = json.dumps({
            "n_intents": 1,
            "subqueries": ["Prix de l'iPhone?"],
            "strategy": "vector"
        })

        router = IntentRouter(mock_llm)
        result = router.classify("Prix de l'iPhone?")

        # Assertions
        assert isinstance(result, IntentAnalysis), "Should return IntentAnalysis object"
        assert result.n_intents == 1, "Simple query should have 1 intent"
        assert result.strategy == "vector", "Simple query should use vector strategy"
        assert len(result.subqueries) == 1, "Should have 1 subquery"
        assert result.subqueries[0] == "Prix de l'iPhone?"

        # Verify LLM was called correctly
        mock_llm.generate.assert_called_once()
        call_kwargs = mock_llm.generate.call_args.kwargs
        assert "Prix de l'iPhone?" in call_kwargs["prompt"]
        assert call_kwargs["temperature"] == 0.1, "Should use low temperature for consistency"
        assert call_kwargs["max_tokens"] == 200

    def test_classify_comparison_query(self, mock_llm):
        """TEST 2: Query comparaison → n_intents=2, strategy=hybrid

        Scénario:
            Query: "iPhone vs Samsung?"
            Expected: 2 intents, strategy hybrid, 2 subqueries
        """
        mock_llm.generate.return_value = json.dumps({
            "n_intents": 2,
            "subqueries": ["iPhone caractéristiques", "Samsung caractéristiques"],
            "strategy": "hybrid"
        })

        router = IntentRouter(mock_llm)
        result = router.classify("iPhone vs Samsung?")

        assert result.n_intents == 2
        assert result.strategy == "hybrid"
        assert len(result.subqueries) == 2

    def test_classify_complex_multi_criteria_query(self, mock_llm):
        """TEST 3: Query complexe → n_intents=3+, strategy=decompose

        Scénario:
            Query: "Prix, specs, avis iPhone"
            Expected: 3 intents, strategy decompose, 3 subqueries décomposées
        """
        mock_llm.generate.return_value = json.dumps({
            "n_intents": 3,
            "subqueries": [
                "Prix iPhone",
                "Spécifications techniques iPhone",
                "Avis utilisateurs iPhone"
            ],
            "strategy": "decompose"
        })

        router = IntentRouter(mock_llm)
        result = router.classify("Prix, specs, avis iPhone")

        assert result.n_intents == 3
        assert result.strategy == "decompose"
        assert len(result.subqueries) == 3
        assert all(isinstance(sq, str) for sq in result.subqueries)

    def test_classify_astrology_simple_query(self, mock_llm):
        """TEST 4: Query astrologie simple → vector strategy

        Scénario:
            Query: "Quelle est l'influence de Saturne en maison 10?"
            Expected: 1 intent, vector
        """
        mock_llm.generate.return_value = json.dumps({
            "n_intents": 1,
            "subqueries": ["Quelle est l'influence de Saturne en maison 10?"],
            "strategy": "vector"
        })

        router = IntentRouter(mock_llm)
        result = router.classify("Quelle est l'influence de Saturne en maison 10?")

        assert result.n_intents == 1
        assert result.strategy == "vector"

    def test_classify_astrology_comparison_query(self, mock_llm):
        """TEST 5: Query astrologie comparaison → hybrid strategy

        Scénario:
            Query: "Compare Mars en Bélier vs Mars en Balance"
            Expected: 2 intents, hybrid
        """
        mock_llm.generate.return_value = json.dumps({
            "n_intents": 2,
            "subqueries": ["Mars en Bélier", "Mars en Balance"],
            "strategy": "hybrid"
        })

        router = IntentRouter(mock_llm)
        result = router.classify("Compare Mars en Bélier vs Mars en Balance")

        assert result.n_intents == 2
        assert result.strategy == "hybrid"
        assert "Mars en Bélier" in result.subqueries
        assert "Mars en Balance" in result.subqueries

    def test_classify_astrology_complex_query(self, mock_llm):
        """TEST 6: Query astrologie complexe → decompose strategy

        Scénario:
            Query: "Saturne maison 10: signification, défis, opportunités"
            Expected: 3+ intents, decompose, 3 subqueries
        """
        mock_llm.generate.return_value = json.dumps({
            "n_intents": 3,
            "subqueries": [
                "Saturne maison 10 signification",
                "Saturne maison 10 défis",
                "Saturne maison 10 opportunités"
            ],
            "strategy": "decompose"
        })

        router = IntentRouter(mock_llm)
        result = router.classify("Saturne maison 10: signification, défis, opportunités")

        assert result.n_intents == 3
        assert result.strategy == "decompose"
        assert len(result.subqueries) == 3

    def test_classify_invalid_json_fallback(self, mock_llm):
        """TEST 7: JSON invalide → fallback gracieux vers vector

        Scénario:
            LLM retourne JSON malformé
            Expected: Fallback vers strategy vector, pas de crash
        """
        mock_llm.generate.return_value = "INVALID JSON {{{{"

        router = IntentRouter(mock_llm)
        result = router.classify("Test query")

        # Should fallback gracefully without crashing
        assert result.n_intents == 1, "Fallback should default to 1 intent"
        assert result.strategy == "vector", "Fallback should use vector strategy"
        assert result.subqueries == ["Test query"], "Fallback should use original query"

    def test_classify_missing_fields_fallback(self, mock_llm):
        """TEST 8: JSON incomplet → fallback gracieux

        Scénario:
            LLM retourne JSON valide mais champs manquants
            Expected: ValidationError → fallback vers vector
        """
        # JSON valide mais manque "subqueries"
        mock_llm.generate.return_value = json.dumps({
            "n_intents": 2,
            "strategy": "hybrid"
            # "subqueries" missing!
        })

        router = IntentRouter(mock_llm)
        result = router.classify("Test query")

        # Should fallback gracefully
        assert result.n_intents == 1
        assert result.strategy == "vector"
        assert result.subqueries == ["Test query"]

    def test_classify_extra_text_in_response(self, mock_llm):
        """TEST 9: LLM ajoute texte avant/après JSON → extraction robuste

        Scénario:
            LLM retourne: "Voici l'analyse: {JSON} (fin)"
            Expected: Extraire JSON correctement OU fallback
        """
        # JSON valide noyé dans du texte
        mock_llm.generate.return_value = """
        Voici mon analyse de la query:
        {"n_intents": 1, "subqueries": ["test"], "strategy": "vector"}
        C'est tout!
        """

        router = IntentRouter(mock_llm)
        result = router.classify("test query")

        # Should either extract JSON OR fallback gracefully (no crash)
        assert isinstance(result, IntentAnalysis)
        assert result.strategy in ["vector", "hybrid", "decompose"]

    def test_classify_latency_tracking(self, mock_llm):
        """TEST 10: Vérifier que classify est rapide (< 100ms hors LLM)

        Note: Mock LLM est instantané, donc teste seulement overhead Python
        """
        mock_llm.generate.return_value = json.dumps({
            "n_intents": 1,
            "subqueries": ["test"],
            "strategy": "vector"
        })

        router = IntentRouter(mock_llm)

        import time
        start = time.time()
        router.classify("test query")
        latency_ms = (time.time() - start) * 1000

        # Intent routing overhead should be minimal (< 100ms)
        # Real latency vient du LLM (mocké ici)
        assert latency_ms < 100, f"Routing overhead too high: {latency_ms:.1f}ms"

    def test_classify_empty_query(self, mock_llm):
        """TEST 11: Query vide → fallback sans crash

        Scénario:
            Query: ""
            Expected: Pas de crash, fallback vers vector
        """
        mock_llm.generate.return_value = json.dumps({
            "n_intents": 1,
            "subqueries": [""],
            "strategy": "vector"
        })

        router = IntentRouter(mock_llm)
        result = router.classify("")

        assert isinstance(result, IntentAnalysis)
        assert result.strategy == "vector"

    def test_classify_very_long_query(self, mock_llm):
        """TEST 12: Query très longue → gestion correcte

        Scénario:
            Query: 500+ caractères
            Expected: Classifiée correctement, pas de troncature
        """
        long_query = "Compare " + " vs ".join([f"Item{i}" for i in range(50)])  # ~500 chars

        mock_llm.generate.return_value = json.dumps({
            "n_intents": 2,
            "subqueries": [long_query[:100], long_query[100:200]],
            "strategy": "hybrid"
        })

        router = IntentRouter(mock_llm)
        result = router.classify(long_query)

        assert result.n_intents >= 1
        assert len(result.subqueries) > 0

    def test_build_prompt_contains_examples(self, mock_llm):
        """TEST 13: Prompt contient exemples astrologie

        Vérifie que le prompt généré contient des exemples pertinents
        """
        router = IntentRouter(mock_llm)
        prompt = router._build_prompt()

        # Should contain astrology examples from plan
        assert "Saturne en maison 10" in prompt
        assert "Mars en Bélier" in prompt or "Bélier" in prompt
        assert "JSON" in prompt
        assert "n_intents" in prompt
        assert "strategy" in prompt
        assert "vector" in prompt
        assert "hybrid" in prompt
        assert "decompose" in prompt

    def test_pydantic_validation_strict(self):
        """TEST 14: Pydantic validation stricte des types

        Vérifie que IntentAnalysis valide correctement les types
        """
        # Valid data
        valid = IntentAnalysis(
            n_intents=2,
            subqueries=["q1", "q2"],
            strategy="hybrid"
        )
        assert valid.n_intents == 2

        # Invalid strategy
        with pytest.raises(ValidationError):
            IntentAnalysis(
                n_intents=1,
                subqueries=["q"],
                strategy="INVALID_STRATEGY"  # Should fail
            )

        # Invalid n_intents type
        with pytest.raises(ValidationError):
            IntentAnalysis(
                n_intents="not an int",  # Should fail
                subqueries=["q"],
                strategy="vector"
            )


@pytest.mark.skipif(IntentRouter is None, reason="IntentRouter pas encore implémenté")
class TestIntentRouterEdgeCases:
    """Tests edge cases et robustesse"""

    def test_classify_special_characters(self, mock_llm):
        """TEST 15: Query avec caractères spéciaux → pas de crash"""
        mock_llm.generate.return_value = json.dumps({
            "n_intents": 1,
            "subqueries": ["test"],
            "strategy": "vector"
        })

        router = IntentRouter(mock_llm)
        special_query = "Query avec émojis 🔥 et accents é à ç"

        result = router.classify(special_query)
        assert isinstance(result, IntentAnalysis)

    def test_classify_multilingual_query(self, mock_llm):
        """TEST 16: Query multilingue → gestion correcte"""
        mock_llm.generate.return_value = json.dumps({
            "n_intents": 1,
            "subqueries": ["test"],
            "strategy": "vector"
        })

        router = IntentRouter(mock_llm)
        multilingual = "What is the price? 价格是多少? ¿Cuál es el precio?"

        result = router.classify(multilingual)
        assert isinstance(result, IntentAnalysis)

    def test_llm_timeout_fallback(self, mock_llm):
        """TEST 17: LLM timeout → fallback gracieux

        Scénario:
            LLM.generate() raise Exception
            Expected: Catch exception, fallback vers vector
        """
        mock_llm.generate.side_effect = TimeoutError("LLM timeout")

        router = IntentRouter(mock_llm)

        # Should handle exception gracefully
        result = router.classify("test query")

        assert result.n_intents == 1
        assert result.strategy == "vector"
        assert result.subqueries == ["test query"]


# ==============================================================================
# STATS COVERAGE (pour vérification)
# ==============================================================================

"""
COVERAGE TARGET: 100%

Tests couvrant:
- ✅ Simple queries (1 intent)
- ✅ Comparison queries (2 intents)
- ✅ Complex queries (3+ intents)
- ✅ Astrology domain queries
- ✅ JSON parsing (valid, invalid, incomplete)
- ✅ Fallback gracieux (errors, timeouts, malformed)
- ✅ Edge cases (empty, long, special chars, multilingual)
- ✅ Pydantic validation
- ✅ Prompt construction
- ✅ Latency overhead

Total: 17 tests

Commande pour vérifier coverage:
    pytest tests/retrieval/test_intent_router.py --cov=src/retrieval/intent_router --cov-report=term-missing

Expected output:
    src/retrieval/intent_router.py    100%
"""
