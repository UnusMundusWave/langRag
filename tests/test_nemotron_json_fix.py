"""TDD pour résoudre définitivement le problème Nemotron JSON

PROBLÈME: Nemotron génère du texte au lieu de JSON malgré les prompts stricts.

SOLUTIONS À TESTER:
1. Différents formats de prompts (JSON schema, examples, etc.)
2. Parser plus robuste
3. Utiliser un autre modèle pour chunking analysis
4. Désactiver complètement l'analyse LLM (toujours fallback)
"""
import pytest
from pathlib import Path
import sys
import json

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


# ============================================================================
# TEST 1: Tester différents prompts avec Nemotron (REAL API CALL)
# ============================================================================

@pytest.mark.integration
def test_nemotron_prompt_v1_current():
    """Test prompt actuel (celui qui échoue)"""
    from src.core.llm_client import LMStudioClient
    from src.core.lmstudio_model_manager import get_model_manager

    # Get nemotron
    manager = get_model_manager()
    nemotron = manager.get_model_for_task("chunking")

    llm = LMStudioClient()
    llm.model = nemotron

    # Prompt actuel (celui qui échoue)
    prompt = """Based on this document excerpt, return a JSON configuration for text chunking.

Document: test.md
Profile: astrology
Excerpt (first 500 characters):
Legal Notice: This document is protected by copyright...

Respond with ONLY this JSON format (no markdown, no code blocks, no extra text):
{
  "recommended_chunk_size": 512,
  "chunk_overlap": 50,
  "chunk_type": "technical",
  "structure": "hierarchical",
  "rationale": "Brief explanation"
}"""

    system_prompt = """You are a document chunking expert. You MUST respond with ONLY a valid JSON object. DO NOT include any markdown formatting, code blocks, explanations, or extra text. START your response with { and END with }."""

    response = llm.generate(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=0.0,
        max_tokens=200
    )

    print(f"\n=== PROMPT V1 (CURRENT) ===")
    print(f"Response: {response[:500]}")

    # Try to parse
    try:
        data = json.loads(response.strip())
        print("SUCCESS - Valid JSON parsed")
        assert "recommended_chunk_size" in data
    except json.JSONDecodeError as e:
        print(f"FAILED - Not valid JSON: {e}")
        print(f"Response starts with: {response[:100]}")
        pytest.fail(f"Nemotron failed to generate JSON with current prompt")


@pytest.mark.integration
def test_nemotron_prompt_v2_json_schema():
    """Test avec JSON schema explicit"""
    from src.core.llm_client import LMStudioClient
    from src.core.lmstudio_model_manager import get_model_manager

    manager = get_model_manager()
    nemotron = manager.get_model_for_task("chunking")

    llm = LMStudioClient()
    llm.model = nemotron

    # V2: JSON Schema format
    prompt = """{
  "task": "analyze_chunking",
  "document": {
    "name": "test.md",
    "format": "markdown",
    "excerpt": "Legal Notice: This document is protected..."
  },
  "output_schema": {
    "recommended_chunk_size": "integer (300-1200)",
    "chunk_overlap": "integer (50-200)",
    "chunk_type": "string (technical|narrative|hybrid|dense)",
    "structure": "string (hierarchical|linear|fragmented|reference)",
    "rationale": "string (brief explanation)"
  },
  "instruction": "Fill the output_schema with your analysis. Output ONLY the filled JSON object."
}

OUTPUT (JSON only):"""

    system_prompt = "JSON generator. Output valid JSON only."

    response = llm.generate(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=0.0,
        max_tokens=200
    )

    print(f"\n=== PROMPT V2 (JSON SCHEMA) ===")
    print(f"Response: {response[:500]}")

    try:
        data = json.loads(response.strip())
        print(f"SUCCESS - Valid JSON parsed")
        assert "recommended_chunk_size" in data
    except json.JSONDecodeError as e:
        print(f"FAILED - Not valid JSON: {e}")


@pytest.mark.integration
def test_nemotron_prompt_v3_one_line():
    """Test avec réponse sur une seule ligne (format compact)"""
    from src.core.llm_client import LMStudioClient
    from src.core.lmstudio_model_manager import get_model_manager

    manager = get_model_manager()
    nemotron = manager.get_model_for_task("chunking")

    llm = LMStudioClient()
    llm.model = nemotron

    # V3: One-liner avec exemple
    prompt = """Complete this JSON (one line, no formatting):
{"recommended_chunk_size":512,"chunk_overlap":50,"chunk_type":"narrative","structure":"hierarchical","rationale":"Astrology book content"}

For document: "Legal Notice: Copyright protected..."

Output (one line JSON):"""

    system_prompt = "Complete the JSON. One line only."

    response = llm.generate(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=0.0,
        max_tokens=150
    )

    print(f"\n=== PROMPT V3 (ONE-LINE) ===")
    print(f"Response: {response[:500]}")

    try:
        # Try to find JSON in response
        start = response.find('{')
        end = response.rfind('}') + 1
        if start != -1 and end > start:
            json_str = response[start:end]
            data = json.loads(json_str)
            print(f"SUCCESS - Extracted and parsed JSON")
            assert "recommended_chunk_size" in data
        else:
            raise json.JSONDecodeError("No JSON found", response, 0)
    except json.JSONDecodeError as e:
        print(f"FAILED - Not valid JSON: {e}")


@pytest.mark.integration
def test_nemotron_prompt_v4_function_call():
    """Test avec format function call (OpenAI-like)"""
    from src.core.llm_client import LMStudioClient
    from src.core.lmstudio_model_manager import get_model_manager

    manager = get_model_manager()
    nemotron = manager.get_model_for_task("chunking")

    llm = LMStudioClient()
    llm.model = nemotron

    # V4: Function call format
    prompt = """Function: analyze_chunking_config

Parameters:
- document_excerpt: "Legal Notice: Copyright..."
- format: "markdown"
- profile: "astrology"

Return format (JSON):
analyze_chunking_config(512, 50, "narrative", "hierarchical", "Astrology content")

Now call the function with your analysis:
analyze_chunking_config("""

    system_prompt = "You are a function executor. Complete the function call with parameters."

    response = llm.generate(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=0.0,
        max_tokens=100
    )

    print(f"\n=== PROMPT V4 (FUNCTION CALL) ===")
    print(f"Response: {response[:500]}")

    # Try to parse as function parameters
    try:
        # Extract parameters and convert to JSON
        if "(" in response and ")" in response:
            params_str = response[response.find("(")+1:response.rfind(")")]
            print(f"Extracted params: {params_str}")
            print(f"WARNING: Would need custom parser for function format")
        else:
            print(f"FAILED - No function call format detected")
    except Exception as e:
        print(f"FAILED: {e}")


# ============================================================================
# TEST 2: Parser plus robuste (extraction JSON du texte)
# ============================================================================

def test_robust_json_parser():
    """Test parser robuste qui extrait JSON même du texte"""
    from src.ingestion.llm_analyzer import LLMDocumentAnalyzer

    analyzer = LLMDocumentAnalyzer(use_model_manager=False)

    # Cas 1: JSON avec texte avant/après
    text1 = """We need to analyze this document. Here is the JSON:
{"recommended_chunk_size": 400, "chunk_overlap": 50, "chunk_type": "narrative", "structure": "hierarchical", "rationale": "Test"}
That's my analysis."""

    result = analyzer._parse_llm_response(text1)
    assert result["recommended_chunk_size"] == 400
    print("SUCCESS: Parser extracted JSON from text (before/after)")

    # Cas 2: JSON dans du raisonnement
    text2 = """Let me think... The document is hierarchical with sections.
I should use: {"recommended_chunk_size": 512, "chunk_overlap": 60, "chunk_type": "technical", "structure": "hierarchical", "rationale": "Dense legal text"}
This makes sense."""

    result = analyzer._parse_llm_response(text2)
    assert result["recommended_chunk_size"] == 512
    print("SUCCESS: Parser extracted JSON from reasoning text")

    # Cas 3: Multi-line JSON avec texte
    text3 = """Analysis:
{
  "recommended_chunk_size": 600,
  "chunk_overlap": 80,
  "chunk_type": "hybrid",
  "structure": "linear",
  "rationale": "Mixed content"
}
Done."""

    result = analyzer._parse_llm_response(text3)
    assert result["recommended_chunk_size"] == 600
    print("SUCCESS: Parser extracted multi-line JSON from text")


# ============================================================================
# TEST 3: Solution alternative - Désactiver analyse LLM
# ============================================================================

def test_disable_llm_analysis_use_defaults():
    """Test: toujours utiliser les defaults (pas d'analyse LLM)"""
    from src.ingestion.llm_analyzer import LLMDocumentAnalyzer
    from pathlib import Path
    import tempfile

    # Create test file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.md', delete=False) as f:
        f.write("# Test\n\nContent here.")
        test_file = Path(f.name)

    try:
        # Analyzer avec use_model_manager=False (skip LLM)
        analyzer = LLMDocumentAnalyzer(use_model_manager=False)

        # Override analyze_document to ALWAYS fallback
        original_analyze = analyzer.analyze_document

        def always_fallback(document_path, profile, excerpt_length=2000):
            # Always use fallback (skip LLM entirely)
            return analyzer._get_fallback_config(document_path, profile)

        analyzer.analyze_document = always_fallback

        # Test
        config = analyzer.analyze_document(test_file, "astrology")

        assert config is not None
        assert config.fallback_used == True
        assert config.chunk_size_tokens > 0

        print("SUCCESS: Fallback-only mode works (no LLM analysis)")
        print(f"   Config: {config.chunk_size_tokens} tokens, type={config.chunk_type}")

    finally:
        test_file.unlink()


# ============================================================================
# TEST 4: Solution - Utiliser GPT-OSS-20B au lieu de Nemotron
# ============================================================================

@pytest.mark.integration
def test_use_gpt_oss_instead_of_nemotron():
    """Test: utiliser gpt-oss-20b au lieu de nemotron pour l'analyse"""
    from src.core.llm_client import LMStudioClient
    from src.core.lmstudio_model_manager import get_model_manager
    import json

    manager = get_model_manager()
    gpt_oss = manager.get_model_for_task("generation")  # GPT-OSS-20B

    llm = LMStudioClient()
    llm.model = gpt_oss

    # Same prompt as current
    prompt = """Based on this document excerpt, return a JSON configuration.

Document: test.md
Excerpt: "Legal Notice: Copyright..."

Respond with ONLY this JSON (no extra text):
{
  "recommended_chunk_size": 512,
  "chunk_overlap": 50,
  "chunk_type": "technical",
  "structure": "hierarchical",
  "rationale": "Brief explanation"
}"""

    system_prompt = "You are a JSON generator. Output valid JSON only."

    response = llm.generate(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=0.0,
        max_tokens=200
    )

    print(f"\n=== GPT-OSS-20B (instead of Nemotron) ===")
    print(f"Response: {response[:500]}")

    try:
        data = json.loads(response.strip())
        print(f"SUCCESS - GPT-OSS-20B generated valid JSON")
        assert "recommended_chunk_size" in data
    except json.JSONDecodeError as e:
        print(f"FAILED - Even GPT-OSS-20B didn't generate JSON: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
