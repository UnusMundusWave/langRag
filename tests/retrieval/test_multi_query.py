"""Tests unitaires MultiQueryGenerator - 100% coverage avec mocks

Workflow TDD :
1. RED : Tests écrits AVANT implémentation (échouent)
2. GREEN : Implémenter multi_query.py jusqu'à tests verts
3. REFACTOR : Améliorer code sans casser tests
"""

import pytest
import json
from unittest.mock import Mock

# NOTE: Import échouera jusqu'à création de src/retrieval/multi_query.py
try:
    from src.retrieval.multi_query import MultiQueryGenerator
except ImportError:
    MultiQueryGenerator = None


@pytest.mark.skipif(MultiQueryGenerator is None, reason="MultiQueryGenerator pas encore implémenté (TDD RED phase)")
class TestMultiQueryGenerator:
    """Tests unitaires MultiQueryGenerator"""

    def test_generate_variants_basic(self, mock_llm):
        """TEST 1: Génération basique de 3 variantes

        Scénario:
            Query: "Prix iPhone?"
            n=3
            Expected: [query_original, variant1, variant2]
        """
        mock_llm.generate.return_value = json.dumps([
            "Combien coûte l'iPhone?",
            "Quel est le tarif de l'iPhone?"
        ])

        generator = MultiQueryGenerator(mock_llm)
        variants = generator.generate_variants("Prix iPhone?", n=3)

        # Assertions
        assert len(variants) == 3, "Should return n=3 variants"
        assert variants[0] == "Prix iPhone?", "First variant should be original query"
        assert "coûte" in variants[1] or "tarif" in variants[2], "Should contain reformulations"

        # Verify LLM called correctly
        mock_llm.generate.assert_called_once()
        call_kwargs = mock_llm.generate.call_args.kwargs
        assert "Prix iPhone?" in call_kwargs["prompt"]
        assert call_kwargs["temperature"] == 0.7, "Should use medium temperature for diversity"
        assert call_kwargs["max_tokens"] == 150

    def test_generate_variants_custom_n(self, mock_llm):
        """TEST 2: Génération avec n personnalisé (n=5)

        Scénario:
            Query: "Test query"
            n=5
            Expected: 5 variants (original + 4 reformulations)
        """
        mock_llm.generate.return_value = json.dumps([
            "Variant 1",
            "Variant 2",
            "Variant 3",
            "Variant 4"
        ])

        generator = MultiQueryGenerator(mock_llm)
        variants = generator.generate_variants("Test query", n=5)

        assert len(variants) == 5
        assert variants[0] == "Test query"

    def test_generate_variants_astrology_query(self, mock_llm):
        """TEST 3: Reformulation query astrologie

        Scénario:
            Query: "Quelle est l'influence de Saturne en maison 10?"
            Expected: Reformulations sémantiquement équivalentes
        """
        mock_llm.generate.return_value = json.dumps([
            "Comment Saturne en maison 10 influence-t-il?",
            "Saturne maison 10: quelle signification?"
        ])

        generator = MultiQueryGenerator(mock_llm)
        variants = generator.generate_variants("Quelle est l'influence de Saturne en maison 10?", n=3)

        assert len(variants) == 3
        assert variants[0] == "Quelle est l'influence de Saturne en maison 10?"
        # Variants should mention key terms
        all_variants_text = " ".join(variants)
        assert "Saturne" in all_variants_text
        assert "maison 10" in all_variants_text or "maison" in all_variants_text

    def test_generate_variants_invalid_json_fallback(self, mock_llm):
        """TEST 4: JSON invalide → fallback vers query originale

        Scénario:
            LLM retourne JSON malformé
            Expected: Fallback gracieux, return [original_query]
        """
        mock_llm.generate.return_value = "INVALID JSON [[[["

        generator = MultiQueryGenerator(mock_llm)
        variants = generator.generate_variants("Test query", n=3)

        # Fallback: should return at least original query
        assert len(variants) >= 1
        assert variants[0] == "Test query"

    def test_generate_variants_empty_response(self, mock_llm):
        """TEST 5: LLM retourne liste vide → fallback

        Scénario:
            LLM retourne: []
            Expected: Fallback vers [original_query]
        """
        mock_llm.generate.return_value = json.dumps([])

        generator = MultiQueryGenerator(mock_llm)
        variants = generator.generate_variants("Test query", n=3)

        assert len(variants) >= 1
        assert variants[0] == "Test query"

    def test_generate_variants_partial_response(self, mock_llm):
        """TEST 6: LLM retourne moins de variants que demandé

        Scénario:
            n=5 demandé, LLM retourne seulement 2 variants
            Expected: [original, variant1, variant2] (3 total)
        """
        mock_llm.generate.return_value = json.dumps([
            "Variant 1",
            "Variant 2"
        ])

        generator = MultiQueryGenerator(mock_llm)
        variants = generator.generate_variants("Original query", n=5)

        # Should return original + partial variants
        assert len(variants) == 3  # original + 2 variants
        assert variants[0] == "Original query"

    def test_generate_variants_llm_timeout(self, mock_llm):
        """TEST 7: LLM timeout → fallback gracieux

        Scénario:
            LLM.generate() raise Exception
            Expected: Catch exception, return [original_query]
        """
        mock_llm.generate.side_effect = TimeoutError("LLM timeout")

        generator = MultiQueryGenerator(mock_llm)
        variants = generator.generate_variants("Test query", n=3)

        assert len(variants) == 1
        assert variants[0] == "Test query"

    def test_generate_variants_special_characters(self, mock_llm):
        """TEST 8: Query avec caractères spéciaux → pas de crash

        Scénario:
            Query: "Query avec émojis 🔥 et accents éàç"
            Expected: Gestion correcte, pas de crash
        """
        mock_llm.generate.return_value = json.dumps([
            "Variant 1 avec émojis",
            "Variant 2 avec accents"
        ])

        generator = MultiQueryGenerator(mock_llm)
        special_query = "Query avec émojis 🔥 et accents éàç"

        variants = generator.generate_variants(special_query, n=3)

        assert len(variants) == 3
        assert variants[0] == special_query

    def test_generate_variants_very_long_query(self, mock_llm):
        """TEST 9: Query très longue → gestion correcte

        Scénario:
            Query: 500+ caractères
            Expected: Pas de troncature, variants générés
        """
        long_query = "Compare " + " vs ".join([f"Item{i}" for i in range(50)])  # ~500 chars

        mock_llm.generate.return_value = json.dumps([
            "Variant 1",
            "Variant 2"
        ])

        generator = MultiQueryGenerator(mock_llm)
        variants = generator.generate_variants(long_query, n=3)

        assert len(variants) == 3
        assert variants[0] == long_query

    def test_generate_variants_n_equals_1(self, mock_llm):
        """TEST 10: n=1 → retourne seulement query originale

        Scénario:
            n=1 (pas de variants demandés)
            Expected: [original_query] sans appel LLM
        """
        generator = MultiQueryGenerator(mock_llm)
        variants = generator.generate_variants("Test query", n=1)

        assert len(variants) == 1
        assert variants[0] == "Test query"
        # LLM should NOT be called if n=1
        mock_llm.generate.assert_not_called()

    def test_generate_variants_deduplication(self, mock_llm):
        """TEST 11: Dédupliquer variants identiques

        Scénario:
            LLM retourne variants avec doublons
            Expected: Doublons supprimés
        """
        mock_llm.generate.return_value = json.dumps([
            "Variant A",
            "Variant A",  # Duplicate!
            "Variant B"
        ])

        generator = MultiQueryGenerator(mock_llm)
        variants = generator.generate_variants("Original", n=4)

        # Should deduplicate
        unique_variants = list(set(variants))
        assert len(unique_variants) == len(variants), "Should not have duplicates"

    def test_generate_variants_prompt_format(self, mock_llm):
        """TEST 12: Vérifier format du prompt LLM

        Vérifie que le prompt demande des reformulations en JSON
        """
        mock_llm.generate.return_value = json.dumps(["Variant 1"])

        generator = MultiQueryGenerator(mock_llm)
        generator.generate_variants("Test query", n=2)

        # Verify prompt contains key instructions
        call_kwargs = mock_llm.generate.call_args.kwargs
        prompt = call_kwargs["prompt"]
        assert "reformul" in prompt.lower() or "variation" in prompt.lower()
        assert "JSON" in prompt
        assert "Test query" in prompt


@pytest.mark.skipif(MultiQueryGenerator is None, reason="MultiQueryGenerator pas encore implémenté")
class TestMultiQueryGeneratorPerformance:
    """Tests performance et edge cases"""

    def test_generate_variants_latency(self, mock_llm):
        """TEST 13: Vérifier latency overhead (hors LLM)

        Mock LLM instantané, mesure overhead Python
        """
        mock_llm.generate.return_value = json.dumps(["V1", "V2"])

        generator = MultiQueryGenerator(mock_llm)

        import time
        start = time.time()
        generator.generate_variants("Test", n=3)
        latency_ms = (time.time() - start) * 1000

        # Overhead should be minimal (< 50ms)
        assert latency_ms < 50, f"Overhead too high: {latency_ms:.1f}ms"

    def test_generate_variants_empty_query(self, mock_llm):
        """TEST 14: Query vide → pas de crash

        Scénario:
            Query: ""
            Expected: Pas de crash, fallback gracieux
        """
        mock_llm.generate.return_value = json.dumps([])

        generator = MultiQueryGenerator(mock_llm)
        variants = generator.generate_variants("", n=3)

        assert isinstance(variants, list)
        assert len(variants) >= 1

    def test_generate_variants_multilingual(self, mock_llm):
        """TEST 15: Query multilingue → gestion correcte

        Scénario:
            Query: Mix anglais/français/chinois
            Expected: Pas de crash Unicode
        """
        mock_llm.generate.return_value = json.dumps([
            "English variant",
            "Variante française"
        ])

        generator = MultiQueryGenerator(mock_llm)
        multilingual = "What is the price? Quel est le prix? 价格是多少?"

        variants = generator.generate_variants(multilingual, n=3)

        assert len(variants) == 3
        assert variants[0] == multilingual


# ==============================================================================
# STATS COVERAGE (pour vérification)
# ==============================================================================

"""
COVERAGE TARGET: 100%

Tests couvrant:
- ✅ Génération basique variants (n=3, n=5)
- ✅ Queries astrologie
- ✅ JSON parsing (valid, invalid, empty, partial)
- ✅ Fallback gracieux (errors, timeouts)
- ✅ Edge cases (empty, long, special chars, multilingual)
- ✅ Deduplication
- ✅ Performance (latency overhead)
- ✅ n=1 (no LLM call)
- ✅ Prompt format validation

Total: 15 tests

Commande pour vérifier coverage:
    pytest tests/retrieval/test_multi_query.py --cov=src.retrieval.multi_query --cov-report=term-missing

Expected output:
    src/retrieval/multi_query.py    100%
"""
