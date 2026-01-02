"""Test better LLMs for JSON generation

Tests if more capable models (Qwen3-32B, Mistral, Hermes-4) can generate
valid JSON where Nemotron-3-nano failed.
"""
import pytest
from pathlib import Path
import sys
import json

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


# Models to test (from user's LM Studio)
MODELS_TO_TEST = [
    "qwen/qwen3-32b",           # Best for structured output
    "mistralai/magistral-small", # Latest Mistral
    "nousresearch/hermes-4-70b", # Best instruction following
]


CHUNKING_PROMPT = """Based on this document excerpt, return a JSON configuration for text chunking.

Document: test.md
Profile: astrology
Excerpt (first 500 characters):
Legal Notice: This document is protected by copyright. All rights reserved.
This astrological content provides insights into zodiac signs and planetary influences.

Respond with ONLY this JSON format (no markdown, no code blocks, no extra text):
{
  "recommended_chunk_size": 512,
  "chunk_overlap": 50,
  "chunk_type": "technical",
  "structure": "hierarchical",
  "rationale": "Brief explanation"
}"""

SYSTEM_PROMPT = """You are a JSON generator. You MUST respond with ONLY a valid JSON object.
DO NOT include any markdown formatting, code blocks, explanations, or extra text.
START your response with { and END with }."""


@pytest.mark.integration
@pytest.mark.parametrize("model_name", MODELS_TO_TEST)
def test_model_json_generation(model_name):
    """Test if model can generate valid JSON for chunking analysis"""
    from src.core.llm_client import LMStudioClient

    llm = LMStudioClient()
    llm.model = model_name

    print(f"\n=== Testing {model_name} ===")

    try:
        response = llm.generate(
            prompt=CHUNKING_PROMPT,
            system_prompt=SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=200
        )

        print(f"Response: {response[:300]}")

        # Try direct parsing
        try:
            data = json.loads(response.strip())
            print(f"SUCCESS - {model_name} generated valid JSON!")
            assert "recommended_chunk_size" in data
            assert isinstance(data["recommended_chunk_size"], int)
            return True

        except json.JSONDecodeError:
            # Try extracting JSON from response
            start = response.find('{')
            end = response.rfind('}') + 1

            if start != -1 and end > start:
                json_str = response[start:end]
                data = json.loads(json_str)
                print(f"SUCCESS (extracted) - {model_name} generated JSON in text")
                assert "recommended_chunk_size" in data
                return True
            else:
                raise

    except Exception as e:
        print(f"FAILED - {model_name} could not generate valid JSON: {e}")
        pytest.fail(f"{model_name} failed JSON generation")


@pytest.mark.integration
def test_qwen3_json_mode():
    """Test Qwen3-32B with structured output (best candidate)"""
    from src.core.llm_client import LMStudioClient

    llm = LMStudioClient()
    llm.model = "qwen/qwen3-32b"

    # Try with more explicit JSON schema
    schema_prompt = """You must output a JSON object with exactly these fields:

REQUIRED FIELDS:
- recommended_chunk_size (integer between 300-1200)
- chunk_overlap (integer between 50-200)
- chunk_type (one of: "technical", "narrative", "hybrid", "dense")
- structure (one of: "hierarchical", "linear", "fragmented", "reference")
- rationale (string, brief explanation)

DOCUMENT ANALYSIS:
Document: test.md (astrology content)
Profile: astrology
Excerpt: "Legal Notice: This document is protected by copyright..."

OUTPUT ONLY THE JSON OBJECT:
"""

    response = llm.generate(
        prompt=schema_prompt,
        system_prompt="Output valid JSON only. No text before or after the JSON object.",
        temperature=0.0,
        max_tokens=200
    )

    print(f"\n=== Qwen3-32B Structured Output ===")
    print(f"Response: {response}")

    # Parse and validate
    start = response.find('{')
    end = response.rfind('}') + 1
    json_str = response[start:end]

    data = json.loads(json_str)

    assert "recommended_chunk_size" in data
    assert 300 <= data["recommended_chunk_size"] <= 1200
    assert "chunk_type" in data
    assert data["chunk_type"] in ["technical", "narrative", "hybrid", "dense"]

    print("SUCCESS - Qwen3-32B generated valid structured JSON!")
    print(f"Config: {data}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
