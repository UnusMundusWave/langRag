"""Tests unitaires ciblés pour diagnostiquer les problèmes LLM analyzer

Diagnostique:
1. Support EPUB
2. Génération JSON par nemotron
3. Parsing JSON
"""
import pytest
from pathlib import Path
import sys
import tempfile

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def test_epub_extraction_support():
    """TEST 1: Vérifier que les fichiers EPUB sont supportés"""
    from src.ingestion.llm_analyzer import LLMDocumentAnalyzer

    # Create test EPUB (fake but has .epub extension)
    with tempfile.NamedTemporaryFile(mode='w', suffix='.epub', delete=False, encoding='utf-8') as f:
        f.write("Test EPUB content for astrology")
        test_file = Path(f.name)

    try:
        analyzer = LLMDocumentAnalyzer(use_model_manager=False)
        excerpt = analyzer._extract_excerpt(test_file, max_length=100)

        print(f"\n📖 EPUB Extraction Test:")
        print(f"  File: {test_file.name}")
        print(f"  Excerpt: '{excerpt}'")
        print(f"  Length: {len(excerpt)}")

        # Should NOT return "Unsupported format"
        assert "Unsupported format" not in excerpt, "EPUB should be supported!"
        assert len(excerpt) > 0, "Should extract content"

        print(f"  ✅ EPUB extraction works!")

    finally:
        test_file.unlink()


def test_nemotron_json_generation():
    """TEST 2: Tester si nemotron génère vraiment du JSON avec notre prompt"""
    from src.core.llm_client import LMStudioClient
    from src.core.lmstudio_model_manager import get_model_manager

    # Get nemotron model
    manager = get_model_manager()
    nemotron = manager.get_model_for_task("chunking")

    print(f"\n🤖 Nemotron JSON Test:")
    print(f"  Model: {nemotron}")

    # Create LLM client with nemotron
    llm = LMStudioClient()
    llm.model = nemotron

    # Test prompt (very explicit about JSON)
    test_prompt = """Analyze this document excerpt for chunking.

DOCUMENT: astrology_book.txt
EXCERPT: "The Sun in Aries represents identity and self-expression."

Return ONLY a JSON object with these exact fields:
{
  "recommended_chunk_size": <number>,
  "chunk_overlap": <number>,
  "chunk_type": "<technical|narrative|hybrid|dense>",
  "structure": "<hierarchical|linear|fragmented|reference>",
  "rationale": "<brief explanation>"
}

NO extra text. NO markdown. ONLY the JSON object."""

    system_prompt = """You are a JSON generator. You MUST output ONLY valid JSON.
Do NOT write explanations. Do NOT use markdown code blocks.
START with { and END with }.
Output nothing else."""

    print(f"\n  Testing JSON generation...")
    response = llm.generate(
        prompt=test_prompt,
        system_prompt=system_prompt,
        temperature=0.0,  # Deterministic
        max_tokens=200
    )

    print(f"\n  Response ({len(response)} chars):")
    print(f"  '{response[:500]}'")

    # Check if valid JSON
    try:
        import json
        data = json.loads(response)
        print(f"\n  ✅ Valid JSON!")
        print(f"  Fields: {list(data.keys())}")
        assert "recommended_chunk_size" in data
        assert "chunk_type" in data
    except json.JSONDecodeError as e:
        print(f"\n  ❌ NOT valid JSON: {e}")
        print(f"\n  Nemotron generated text instead of JSON!")
        raise AssertionError(f"Nemotron failed to generate JSON: {response[:200]}")


def test_json_parsing_robustness():
    """TEST 3: Tester le parsing JSON avec différents formats"""
    from src.ingestion.llm_analyzer import LLMDocumentAnalyzer

    analyzer = LLMDocumentAnalyzer(use_model_manager=False)

    print(f"\n🔍 JSON Parsing Test:")

    # Test 1: Clean JSON
    clean_json = '{"recommended_chunk_size": 400, "chunk_overlap": 50, "chunk_type": "narrative", "structure": "hierarchical", "rationale": "Test"}'
    result = analyzer._parse_llm_response(clean_json)
    print(f"  ✅ Clean JSON: {list(result.keys())}")

    # Test 2: JSON in markdown
    markdown_json = '''```json
{"recommended_chunk_size": 400, "chunk_overlap": 50, "chunk_type": "narrative", "structure": "hierarchical", "rationale": "Test"}
```'''
    result = analyzer._parse_llm_response(markdown_json)
    print(f"  ✅ Markdown JSON: {list(result.keys())}")

    # Test 3: JSON with extra text
    text_json = '''Here is the analysis:
{"recommended_chunk_size": 400, "chunk_overlap": 50, "chunk_type": "narrative", "structure": "hierarchical", "rationale": "Test"}
End of response.'''
    result = analyzer._parse_llm_response(text_json)
    print(f"  ✅ JSON with text: {list(result.keys())}")

    # Test 4: Natural language (should fail)
    natural_text = "We need to output only a valid JSON object..."
    try:
        result = analyzer._parse_llm_response(natural_text)
        print(f"  ❌ Should have failed for natural language!")
        assert False, "Should not parse natural language as JSON"
    except ValueError:
        print(f"  ✅ Correctly rejects natural language")


def test_prompt_effectiveness():
    """TEST 4: Tester quel prompt génère du JSON avec nemotron"""
    from src.core.llm_client import LMStudioClient
    from src.core.lmstudio_model_manager import get_model_manager

    manager = get_model_manager()
    nemotron = manager.get_model_for_task("chunking")
    llm = LMStudioClient()
    llm.model = nemotron

    print(f"\n📝 Prompt Effectiveness Test:")

    prompts = [
        # Version 1: Current prompt
        {
            "name": "Current prompt",
            "prompt": """Analyze document for RAG chunking configuration.

Document: test.txt
Excerpt: "Astrological analysis of natal charts."

Respond with ONLY this JSON format (no markdown, no code blocks, no extra text):
{
  "recommended_chunk_size": 512,
  "chunk_overlap": 50,
  "chunk_type": "technical",
  "structure": "hierarchical",
  "rationale": "Brief explanation"
}""",
            "system": "You are a document chunking expert. Return ONLY valid JSON. START with { and END with }."
        },
        # Version 2: Very strict prompt
        {
            "name": "Strict prompt",
            "prompt": """OUTPUT FORMAT: JSON ONLY

{
  "recommended_chunk_size": <integer 300-1200>,
  "chunk_overlap": <integer 50-200>,
  "chunk_type": "narrative",
  "structure": "hierarchical",
  "rationale": "Astrology book content"
}

DOCUMENT: test.txt
CONTENT: "Astrological analysis..."

RESPOND WITH THE JSON OBJECT ABOVE, FILLED IN.""",
            "system": "JSON generator. Output { } only."
        },
        # Version 3: Example-based
        {
            "name": "Example-based",
            "prompt": """Task: Analyze document and return JSON.

Input: Astrology book excerpt
Output example:
{"recommended_chunk_size": 400, "chunk_overlap": 50, "chunk_type": "narrative", "structure": "hierarchical", "rationale": "Book content"}

Now analyze:
Content: "Astrological analysis of natal charts."

Output:""",
            "system": "Output JSON only."
        }
    ]

    for prompt_config in prompts:
        print(f"\n  Testing: {prompt_config['name']}")

        response = llm.generate(
            prompt=prompt_config['prompt'],
            system_prompt=prompt_config['system'],
            temperature=0.0,
            max_tokens=150
        )

        print(f"    Response: '{response[:150]}...'")

        # Check if valid JSON
        try:
            import json
            data = json.loads(response.strip())
            print(f"    ✅ Valid JSON! Fields: {list(data.keys())}")
        except:
            print(f"    ❌ Not valid JSON")


if __name__ == "__main__":
    print("="*80)
    print("DIAGNOSTIC TESTS - LLM Analyzer")
    print("="*80)

    try:
        test_epub_extraction_support()
    except Exception as e:
        print(f"\n❌ EPUB Test Failed: {e}")

    try:
        test_json_parsing_robustness()
    except Exception as e:
        print(f"\n❌ JSON Parsing Test Failed: {e}")

    try:
        test_nemotron_json_generation()
    except Exception as e:
        print(f"\n❌ Nemotron JSON Test Failed: {e}")

    try:
        test_prompt_effectiveness()
    except Exception as e:
        print(f"\n❌ Prompt Test Failed: {e}")

    print("\n" + "="*80)
    print("Tests Complete")
    print("="*80)
