"""
Tests unitaires pour validation génération LLM avec retry.

Tests TDD (RED phase) - Ces tests échoueront jusqu'à implémentation de generation_validator.py
"""

import pytest
import logging
from unittest.mock import patch, MagicMock
import time

# Imports à tester (n'existent pas encore - phase RED)
from src.core.generation_validator import (
    validate_generation_response,
    generate_with_retry,
    GenerationTooShortError,
    GenerationFailedError
)


class TestValidateGenerationResponse:
    """Tests pour validate_generation_response()"""

    def test_detect_empty_generation(self):
        """Test 1: Valide détection réponse vide du LLM"""
        response = ""
        expected_length = 2400  # Section typique: 800 mots * 3 chars

        with pytest.raises(GenerationTooShortError) as exc:
            validate_generation_response(response, expected_length, "Section 1")

        assert "0 caractères" in str(exc.value) or "0 caractere" in str(exc.value)
        assert "Section 1" in str(exc.value)

    def test_detect_too_short_generation(self):
        """Test 2: Valide détection réponse trop courte (< 50% attendu)"""
        response = "Réponse trop courte."  # 21 chars
        expected_length = 2400

        with pytest.raises(GenerationTooShortError) as exc:
            validate_generation_response(response, expected_length, "Section 3")

        # Vérifie que message contient longueur actuelle et attendue
        exc_str = str(exc.value)
        assert "caractère" in exc_str or "caractere" in exc_str
        assert "Section 3" in exc_str
        # Devrait mentionner que c'est trop court
        assert "2400" in exc_str or "attendu" in exc_str.lower()

    def test_accept_valid_generation(self):
        """Test 3: Valide qu'une réponse valide passe la validation"""
        response = "A" * 2500  # 2500 chars > 2400 attendus
        expected_length = 2400

        # Ne devrait PAS lever d'exception
        result = validate_generation_response(response, expected_length, "Section 2")

        assert result == response
        assert len(result) >= expected_length

    def test_log_generation_metrics(self, caplog):
        """Test 7: Valide logging métriques (tentatives, temps, longueur)"""
        response = "A" * 2500

        with caplog.at_level(logging.INFO):
            validate_generation_response(response, 2400, "Section 1")

        # Vérifier logs
        log_text = caplog.text.lower()
        assert "section 1" in log_text
        assert "2500" in caplog.text
        assert "2400" in caplog.text
        # Doit indiquer succès
        assert "[ok]" in log_text or "valide" in log_text


class TestGenerateWithRetry:
    """Tests pour generate_with_retry()"""

    @patch('src.core.llm_client.LMStudioClient')
    def test_retry_success_after_failure(self, MockClient):
        """Test 4: Valide retry après échec puis succès"""
        # Setup mock
        mock_instance = MockClient.return_value
        # 1er appel: vide, 2e appel: succès
        mock_instance.generate.side_effect = ["", "A" * 2500]

        result = generate_with_retry(
            llm_client=mock_instance,
            prompt="Test prompt",
            expected_length=2400,
            section_name="Section 1",
            max_retries=3
        )

        assert len(result) >= 2400
        assert mock_instance.generate.call_count == 2  # 1 échec + 1 succès

    @patch('src.core.llm_client.LMStudioClient')
    def test_retry_max_exceeded(self, MockClient):
        """Test 5: Valide exception après 3 échecs consécutifs"""
        # Setup mock
        mock_instance = MockClient.return_value
        # Tous les appels retournent chaîne vide
        mock_instance.generate.return_value = ""

        with pytest.raises(GenerationFailedError) as exc:
            generate_with_retry(
                llm_client=mock_instance,
                prompt="Test prompt",
                expected_length=2400,
                section_name="Section 1",
                max_retries=3
            )

        assert mock_instance.generate.call_count == 3  # 3 tentatives
        assert "3 tentatives" in str(exc.value) or "3" in str(exc.value)

    @patch('time.sleep')
    @patch('src.core.llm_client.LMStudioClient')
    def test_exponential_backoff_timing(self, MockClient, mock_sleep):
        """Test 6: Valide délais exponentiels entre retries: 1s, 2s, 4s"""
        # Setup mock
        mock_instance = MockClient.return_value
        mock_instance.generate.return_value = ""

        with pytest.raises(GenerationFailedError):
            generate_with_retry(
                llm_client=mock_instance,
                prompt="Test",
                expected_length=2400,
                section_name="Section 1",
                max_retries=3
            )

        # Vérifier appels sleep: 1s, 2s (pas de sleep après dernier échec)
        assert mock_sleep.call_count == 2  # Pas de sleep après dernier échec

        # Extraire délais des appels
        call_args = [call[0][0] for call in mock_sleep.call_args_list]
        assert call_args[0] == 1  # 1er retry: 1s
        assert call_args[1] == 2  # 2e retry: 2s
