"""LM Studio Model Manager

Manages LM Studio models via OpenAI-compatible API.
Follows TDD approach - tests written first.
"""
import logging
from typing import List, Dict, Optional
from openai import OpenAI

logger = logging.getLogger(__name__)


class LMStudioModelManager:
    """Manage LM Studio models for different tasks

    Task-specific model selection:
    - chunking: nvidia/nemotron-3-nano (fast structured output)
    - generation: openai-gpt-oss-20b-heretic-uncensored-neo-imatrix (quality)
    - embedding: text-embedding-nomic-*
    """

    # Task-to-model mapping (preferences)
    TASK_MODELS = {
        "chunking": "nvidia/nemotron-3-nano",  # Fast JSON output
        "generation": "openai-gpt-oss-20b-heretic-uncensored-neo-imatrix",  # Quality generation
    }

    # Model context windows (known values)
    KNOWN_CONTEXT_WINDOWS = {
        "nvidia/nemotron-3-nano": 4096,
        "openai-gpt-oss-20b-heretic-uncensored-neo-imatrix": 131072,
        "openai/gpt-oss-20b": 131072,
        "openai/gpt-oss-120b": 131072,
        "kldzj_gpt-oss-120b-heretic": 131072,
    }

    def __init__(self, api_url: str = "http://localhost:1234/v1", api_key: str = "not-needed"):
        """Initialize LM Studio model manager

        Args:
            api_url: LM Studio API base URL
            api_key: API key (not needed for LM Studio, but required by OpenAI client)
        """
        self.api_url = api_url
        self.client = OpenAI(base_url=api_url, api_key=api_key)
        self._current_model: Optional[str] = None
        self._available_models: List[str] = []

        logger.info(f"LMStudioModelManager initialized (API: {api_url})")

    @property
    def current_model(self) -> Optional[str]:
        """Get current active model"""
        return self._current_model

    def list_available_models(self) -> List[str]:
        """List all models available in LM Studio

        Returns:
            List of model IDs

        Notes:
            - Caches result for performance
            - Returns empty list on API error
        """
        try:
            response = self.client.models.list()
            self._available_models = [model.id for model in response.data]
            logger.info(f"Found {len(self._available_models)} models in LM Studio")
            return self._available_models
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
            return []

    def model_exists(self, model_id: str) -> bool:
        """Check if a model exists in LM Studio

        Args:
            model_id: Model identifier

        Returns:
            True if model exists, False otherwise
        """
        if not self._available_models:
            self.list_available_models()

        return model_id in self._available_models

    def get_model_for_task(self, task: str) -> str:
        """Get recommended model for a specific task

        Args:
            task: Task type ("chunking", "generation", "embedding")

        Returns:
            Model ID for the task

        Notes:
            - Falls back to first available model if preferred not found
            - Logs warning on fallback
        """
        # Refresh available models if not cached
        if not self._available_models:
            self.list_available_models()

        # Get preferred model for task
        preferred = self.TASK_MODELS.get(task)

        if preferred and self.model_exists(preferred):
            logger.info(f"Using preferred model for {task}: {preferred}")
            return preferred
        else:
            # Fallback to first available model
            if self._available_models:
                fallback = self._available_models[0]
                logger.warning(
                    f"Preferred model '{preferred}' not found for task '{task}'. "
                    f"Falling back to: {fallback}"
                )
                return fallback
            else:
                raise RuntimeError("No models available in LM Studio")

    def get_model_info(self, model_id: str) -> Dict:
        """Get detailed information about a model

        Args:
            model_id: Model identifier

        Returns:
            Dict with model_id, context_window, and other metadata

        Notes:
            - Uses known context windows if available
            - Defaults to 4096 if unknown
        """
        info = {
            "model_id": model_id,
            "context_window": self.KNOWN_CONTEXT_WINDOWS.get(model_id, 4096),
            "available": self.model_exists(model_id)
        }

        # Try to detect from model name if not in known list
        if model_id not in self.KNOWN_CONTEXT_WINDOWS:
            if "120b" in model_id.lower():
                info["context_window"] = 131072  # Large models often have 128k
            elif "70b" in model_id.lower():
                info["context_window"] = 32768
            elif "20b" in model_id.lower() or "32b" in model_id.lower():
                info["context_window"] = 16384
            elif "7b" in model_id.lower() or "8b" in model_id.lower():
                info["context_window"] = 8192
            elif "3b" in model_id.lower() or "nano" in model_id.lower():
                info["context_window"] = 4096

        logger.debug(f"Model info for {model_id}: {info}")
        return info

    def switch_model(self, model_id: str) -> None:
        """Switch active model

        Args:
            model_id: Model to switch to

        Raises:
            ValueError: If model doesn't exist

        Notes:
            - Validates model exists before switching
            - Updates current_model property
        """
        if not self.model_exists(model_id):
            raise ValueError(f"Model '{model_id}' not found in LM Studio")

        self._current_model = model_id
        logger.info(f"Switched to model: {model_id}")

    def get_embedding_models(self) -> List[str]:
        """Get list of embedding models

        Returns:
            List of embedding model IDs

        Notes:
            - Filters models with "embedding" in name
        """
        if not self._available_models:
            self.list_available_models()

        embedding_models = [
            model for model in self._available_models
            if "embedding" in model.lower()
        ]

        logger.info(f"Found {len(embedding_models)} embedding models")
        return embedding_models

    def get_task_models_summary(self) -> Dict[str, str]:
        """Get summary of models for each task

        Returns:
            Dict mapping task to model ID

        Example:
            {
                "chunking": "nvidia/nemotron-3-nano",
                "generation": "openai-gpt-oss-20b-heretic-uncensored-neo-imatrix"
            }
        """
        summary = {}
        for task in self.TASK_MODELS.keys():
            try:
                summary[task] = self.get_model_for_task(task)
            except Exception as e:
                logger.warning(f"Failed to get model for {task}: {e}")
                summary[task] = "N/A"

        return summary


# Module-level instance (singleton pattern)
_model_manager: Optional[LMStudioModelManager] = None


def get_model_manager(api_url: str = "http://localhost:1234/v1") -> LMStudioModelManager:
    """Get global LMStudioModelManager instance

    Args:
        api_url: LM Studio API URL

    Returns:
        LMStudioModelManager instance

    Notes:
        - Singleton pattern - reuses instance
        - Thread-safe for read operations
    """
    global _model_manager
    if _model_manager is None:
        _model_manager = LMStudioModelManager(api_url=api_url)
    return _model_manager


# Test module
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=== LM Studio Model Manager Test ===\n")

    manager = LMStudioModelManager()

    # List models
    print("Available models:")
    models = manager.list_available_models()
    for model in models[:5]:  # Show first 5
        print(f"  - {model}")
    print(f"  ... ({len(models)} total)\n")

    # Get task models
    print("Task-specific models:")
    summary = manager.get_task_models_summary()
    for task, model in summary.items():
        print(f"  {task}: {model}")
    print()

    # Get model info
    print("Model info:")
    for task_model in ["nvidia/nemotron-3-nano", "openai-gpt-oss-20b-heretic-uncensored-neo-imatrix"]:
        info = manager.get_model_info(task_model)
        print(f"  {task_model}:")
        print(f"    Context: {info['context_window']:,} tokens")
        print(f"    Available: {info['available']}")
    print()

    # Embedding models
    print("Embedding models:")
    embedding_models = manager.get_embedding_models()
    for model in embedding_models:
        print(f"  - {model}")

    print("\n=== Test Complete ===")
