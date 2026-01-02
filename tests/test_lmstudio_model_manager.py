"""Tests for LM Studio Model Manager (TDD approach)

Test what we want BEFORE implementing it.
"""
import pytest
from unittest.mock import Mock, patch
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


class TestLMStudioModelManager:
    """Test suite for LM Studio model management"""

    def test_list_available_models_returns_list(self):
        """Test that list_available_models returns a list of model IDs"""
        from src.core.lmstudio_model_manager import LMStudioModelManager

        manager = LMStudioModelManager(api_url="http://localhost:1234/v1")
        models = manager.list_available_models()

        # Should return a list
        assert isinstance(models, list)
        # Should have models (we know LM Studio has models loaded)
        assert len(models) > 0
        # Each model should be a string (model ID)
        assert all(isinstance(m, str) for m in models)

    def test_get_model_for_task_chunking_returns_nemotron(self):
        """Test that get_model_for_task returns nemotron for chunking analysis"""
        from src.core.lmstudio_model_manager import LMStudioModelManager

        manager = LMStudioModelManager(api_url="http://localhost:1234/v1")

        # Should return nemotron-3-nano for chunking task
        model = manager.get_model_for_task("chunking")

        assert model == "nvidia/nemotron-3-nano"

    def test_get_model_for_task_generation_returns_gpt_oss_20b(self):
        """Test that get_model_for_task returns gpt-oss-20b for document generation"""
        from src.core.lmstudio_model_manager import LMStudioModelManager

        manager = LMStudioModelManager(api_url="http://localhost:1234/v1")

        # Should return openai-gpt-oss-20b for generation task
        model = manager.get_model_for_task("generation")

        assert model == "openai-gpt-oss-20b-heretic-uncensored-neo-imatrix"

    def test_model_exists_returns_true_for_available_model(self):
        """Test that model_exists returns True for models in LM Studio"""
        from src.core.lmstudio_model_manager import LMStudioModelManager

        manager = LMStudioModelManager(api_url="http://localhost:1234/v1")

        # Should return True for nemotron (we know it's available)
        assert manager.model_exists("nvidia/nemotron-3-nano") is True

    def test_model_exists_returns_false_for_unavailable_model(self):
        """Test that model_exists returns False for models NOT in LM Studio"""
        from src.core.lmstudio_model_manager import LMStudioModelManager

        manager = LMStudioModelManager(api_url="http://localhost:1234/v1")

        # Should return False for a model that doesn't exist
        assert manager.model_exists("fake-model-that-does-not-exist") is False

    def test_get_model_info_returns_dict_with_context_window(self):
        """Test that get_model_info returns info dict with context_window"""
        from src.core.lmstudio_model_manager import LMStudioModelManager

        manager = LMStudioModelManager(api_url="http://localhost:1234/v1")

        # Get info for gpt-oss-20b
        info = manager.get_model_info("openai-gpt-oss-20b-heretic-uncensored-neo-imatrix")

        # Should return a dict
        assert isinstance(info, dict)
        # Should have model_id
        assert "model_id" in info
        assert info["model_id"] == "openai-gpt-oss-20b-heretic-uncensored-neo-imatrix"
        # Should have context_window (detected or default)
        assert "context_window" in info
        assert isinstance(info["context_window"], int)
        assert info["context_window"] > 0

    def test_fallback_to_default_when_model_not_found(self):
        """Test that get_model_for_task falls back to default if preferred not available"""
        from src.core.lmstudio_model_manager import LMStudioModelManager

        manager = LMStudioModelManager(api_url="http://localhost:1234/v1")

        # Mock the _available_models to exclude preferred model
        manager._available_models = ["some-other-model", "another-model"]

        # Should fallback to first available model
        model = manager.get_model_for_task("chunking")
        assert model == "some-other-model"

    def test_switch_model_updates_current_model(self):
        """Test that switch_model changes the active model"""
        from src.core.lmstudio_model_manager import LMStudioModelManager

        manager = LMStudioModelManager(api_url="http://localhost:1234/v1")

        # Initial model
        initial = manager.current_model

        # Switch to nemotron
        manager.switch_model("nvidia/nemotron-3-nano")

        # Should have changed
        assert manager.current_model == "nvidia/nemotron-3-nano"
        assert manager.current_model != initial

    def test_api_connection_error_handling(self):
        """Test that API connection errors are handled gracefully"""
        from src.core.lmstudio_model_manager import LMStudioModelManager

        # Invalid API URL
        manager = LMStudioModelManager(api_url="http://localhost:9999/v1")

        # Should not crash, return empty list
        models = manager.list_available_models()
        assert models == []

    def test_get_embedding_models_filters_correctly(self):
        """Test that get_embedding_models returns only embedding models"""
        from src.core.lmstudio_model_manager import LMStudioModelManager

        manager = LMStudioModelManager(api_url="http://localhost:1234/v1")

        embedding_models = manager.get_embedding_models()

        # Should return a list
        assert isinstance(embedding_models, list)
        # Should only contain models with "embedding" in name
        assert all("embedding" in model.lower() for model in embedding_models)
        # Should include nomic models we know exist
        assert any("nomic" in model for model in embedding_models)


# Integration tests (require LM Studio running)
@pytest.mark.integration
class TestLMStudioIntegration:
    """Integration tests with real LM Studio API"""

    def test_real_api_lists_models(self):
        """Test with real LM Studio API (requires LM Studio running)"""
        from src.core.lmstudio_model_manager import LMStudioModelManager

        manager = LMStudioModelManager(api_url="http://localhost:1234/v1")
        models = manager.list_available_models()

        # We know these models exist in user's LM Studio
        assert "nvidia/nemotron-3-nano" in models
        assert "openai-gpt-oss-20b-heretic-uncensored-neo-imatrix" in models

    def test_real_nemotron_context_detection(self):
        """Test context window detection for nemotron-3-nano"""
        from src.core.lmstudio_model_manager import LMStudioModelManager

        manager = LMStudioModelManager(api_url="http://localhost:1234/v1")
        info = manager.get_model_info("nvidia/nemotron-3-nano")

        # Nemotron-nano should have 4096 context
        assert info["context_window"] == 4096

    def test_real_gpt_oss_context_detection(self):
        """Test context window detection for gpt-oss-20b"""
        from src.core.lmstudio_model_manager import LMStudioModelManager

        manager = LMStudioModelManager(api_url="http://localhost:1234/v1")
        info = manager.get_model_info("openai-gpt-oss-20b-heretic-uncensored-neo-imatrix")

        # GPT-OSS-20b should have 131072 context (from previous logs)
        assert info["context_window"] >= 131072


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])
