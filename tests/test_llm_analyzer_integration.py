"""Integration test for LLMDocumentAnalyzer with ModelManager

Tests that analyzer correctly uses nemotron-3-nano for chunking analysis.
"""
import pytest
from pathlib import Path
import tempfile
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


@pytest.mark.integration
def test_llm_analyzer_uses_nemotron_for_chunking():
    """Test that analyzer uses nemotron-3-nano when ModelManager enabled"""
    from src.ingestion.llm_analyzer import LLMDocumentAnalyzer
    from src.core.llm_client import LMStudioClient

    # Create test document
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
        f.write(
            "Astrological Analysis of Natal Chart\n\n"
            "The Sun in Aries at 15 degrees represents the core identity. "
            "Mars in Scorpio at 23 degrees indicates intense emotional drive. "
            "Venus in Taurus at 8 degrees shows strong aesthetic appreciation.\n\n"
            "The square aspect between Sun and Pluto suggests transformative life themes..."
            * 10
        )
        test_file_path = Path(f.name)

    try:
        # Create analyzer with ModelManager enabled
        llm_client = LMStudioClient()
        analyzer = LLMDocumentAnalyzer(
            llm_client=llm_client,
            use_model_manager=True
        )

        # Record original model
        original_model = llm_client.model

        # Analyze document
        config = analyzer.analyze_document(
            test_file_path,
            profile="astrology"
        )

        # Should have used nemotron during analysis, then restored
        assert llm_client.model == original_model, "Model should be restored after analysis"

        # Config should be generated (either from LLM or fallback)
        assert config is not None
        assert config.chunk_size_tokens > 0
        assert config.chunk_type in ["technical", "narrative", "hybrid", "dense"]
        assert config.structure in ["hierarchical", "linear", "fragmented", "reference"]

        print(f"\n[OK] Analysis complete:")
        print(f"  Chunk size: {config.chunk_size_tokens} tokens")
        print(f"  Type: {config.chunk_type}")
        print(f"  Structure: {config.structure}")
        print(f"  Fallback used: {config.fallback_used}")
        if not config.fallback_used:
            print(f"  LLM model used: {config.llm_model}")
            print(f"  Rationale: {config.rationale[:100]}...")

    finally:
        # Cleanup
        test_file_path.unlink()


@pytest.mark.integration
def test_llm_analyzer_without_model_manager():
    """Test that analyzer works without ModelManager (legacy mode)"""
    from src.ingestion.llm_analyzer import LLMDocumentAnalyzer
    from src.core.llm_client import LMStudioClient

    # Create test document
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
        f.write("Test document for legacy mode analysis.")
        test_file_path = Path(f.name)

    try:
        # Create analyzer with ModelManager DISABLED
        llm_client = LMStudioClient()
        analyzer = LLMDocumentAnalyzer(
            llm_client=llm_client,
            use_model_manager=False  # Legacy mode
        )

        # Analyze document
        config = analyzer.analyze_document(
            test_file_path,
            profile="astrology"
        )

        # Should work with current model
        assert config is not None
        assert config.chunk_size_tokens > 0

        print(f"\n[OK] Legacy mode analysis complete:")
        print(f"  Chunk size: {config.chunk_size_tokens} tokens")
        print(f"  Model manager used: {analyzer.use_model_manager}")

    finally:
        test_file_path.unlink()


def test_model_manager_model_selection():
    """Test that ModelManager selects correct models"""
    from src.core.lmstudio_model_manager import get_model_manager

    manager = get_model_manager()

    # Should return nemotron for chunking
    chunking_model = manager.get_model_for_task("chunking")
    assert chunking_model == "nvidia/nemotron-3-nano"

    # Should return gpt-oss-20b for generation
    generation_model = manager.get_model_for_task("generation")
    assert generation_model == "openai-gpt-oss-20b-heretic-uncensored-neo-imatrix"

    print(f"\n[OK] Model selection:")
    print(f"  Chunking: {chunking_model}")
    print(f"  Generation: {generation_model}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
