"""LLM-based document analyzer for adaptive chunking"""
import logging
import re
import json
from pathlib import Path
from typing import Optional, Dict
from datetime import datetime

# Add parent path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.core.llm_client import LMStudioClient
from src.core.lmstudio_model_manager import get_model_manager
from src.ingestion.chunk_config import ChunkConfig
from config.config import config

logger = logging.getLogger(__name__)


class LLMDocumentAnalyzer:
    """Analyze documents with LLM to determine optimal chunking strategy

    Uses LMStudioClient to analyze document structure and complexity,
    returning ChunkConfig with recommended parameters.

    Features:
    - Timeout protection (30s per document)
    - Robust JSON extraction (handles markdown code blocks)
    - Profile-based fallbacks on failure
    - Caching support via ChunkConfig.save()
    """

    # LLM analysis prompt template (optimized for structured output)
    ANALYSIS_PROMPT = """Based on this document excerpt, return a JSON configuration for text chunking.

Document: {filename} ({format})
Profile: {profile}
Excerpt (first {size} characters):
---
{excerpt}
---

Analyze the document and determine:
1. Structure type: hierarchical (sections/chapters), linear (narrative), fragmented (disconnected), reference (dense lookup)
2. Complexity type: technical (specialized terms), narrative (story-driven), hybrid (mixed), dense (info-packed)
3. Recommended chunk_size in tokens: technical/dense=300-500, narrative=800-1200, hybrid=500-800
4. Chunk overlap in tokens: 10-20% of chunk_size

Respond with ONLY this JSON format (no markdown, no code blocks, no extra text):
{{
  "recommended_chunk_size": 512,
  "chunk_overlap": 50,
  "chunk_type": "technical",
  "structure": "hierarchical",
  "rationale": "Brief 1-2 sentence explanation"
}}"""

    def __init__(
        self,
        llm_client: Optional[LMStudioClient] = None,
        timeout: int = 30,
        profile_defaults: Optional[Dict[str, dict]] = None,
        use_model_manager: bool = True,
        enable_llm_analysis: bool = False  # DISABLED by default (LLMs unreliable for JSON)
    ):
        """Initialize analyzer

        Args:
            llm_client: LMStudioClient instance (created if None)
            timeout: Max seconds per analysis (default: 30)
            profile_defaults: Fallback configs per profile
            use_model_manager: Use ModelManager to select optimal model (default: True)
            enable_llm_analysis: Enable LLM-based analysis (default: False - uses fallback only)
                                 NOTE: Set to False to skip unreliable LLM JSON generation
        """
        self.llm = llm_client or LMStudioClient()
        self.timeout = timeout
        self.use_model_manager = use_model_manager
        self.enable_llm_analysis = enable_llm_analysis

        # Get model manager for task-specific model selection
        if use_model_manager:
            # Use config's LM Studio URL
            api_url = config.LM_STUDIO_API_URL
            self.model_manager = get_model_manager(api_url=api_url)
        else:
            self.model_manager = None

        # Load profile defaults from config
        self.profile_defaults = profile_defaults or config.ADAPTIVE_CHUNKING_DEFAULTS

        logger.info(
            f"LLMDocumentAnalyzer initialized "
            f"(timeout={timeout}s, model_manager={use_model_manager}, "
            f"llm_analysis={'ENABLED' if enable_llm_analysis else 'DISABLED (using fallback only)'})"
        )

    def analyze_document(
        self,
        document_path: Path,
        profile: str,
        excerpt_length: int = 2000
    ) -> ChunkConfig:
        """Analyze document and return chunking configuration

        Args:
            document_path: Path to document file
            profile: Target profile (astrology, lawyer, etc.)
            excerpt_length: Characters to send to LLM (default: 2000)

        Returns:
            ChunkConfig with recommended settings

        Notes:
            - Falls back to profile defaults on LLM failure
            - Logs warnings for invalid responses
            - Timeout enforced via LMStudioClient
        """
        document_path = Path(document_path)

        if not document_path.exists():
            raise FileNotFoundError(f"Document not found: {document_path}")

        logger.info(f"Analyzing {document_path.name} (profile={profile})...")

        # SKIP LLM analysis if disabled (use fallback directly)
        if not self.enable_llm_analysis:
            logger.info(f"LLM analysis DISABLED - using profile fallback directly")
            return self._get_fallback_config(document_path, profile)

        # Switch to optimal model for chunking analysis (nemotron-3-nano)
        original_model = self.llm.model
        if self.use_model_manager and self.model_manager:
            try:
                chunking_model = self.model_manager.get_model_for_task("chunking")
                logger.info(f"Using model for chunking analysis: {chunking_model}")
                self.llm.model = chunking_model
            except Exception as e:
                logger.warning(f"Failed to get optimal model, using current: {e}")

        try:
            # Read document excerpt
            excerpt = self._extract_excerpt(document_path, excerpt_length)

            # Build prompt
            prompt = self.ANALYSIS_PROMPT.format(
                filename=document_path.name,
                format=document_path.suffix,
                profile=profile,
                size=len(excerpt),
                excerpt=excerpt[:excerpt_length]
            )

            # Call LLM with timeout
            response = self.llm.generate(
                prompt=prompt,
                system_prompt=(
                    "You are a document chunking expert. "
                    "You MUST respond with ONLY a valid JSON object. "
                    "DO NOT include any markdown formatting, code blocks, explanations, or extra text. "
                    "START your response with { and END with }."
                ),
                temperature=0.1,  # Very low temperature for structured output
                max_tokens=300    # Short response expected
            )

            # Parse JSON response
            config_data = self._parse_llm_response(response)

            # Create ChunkConfig
            chunk_config = ChunkConfig(
                chunk_size_tokens=config_data["recommended_chunk_size"],
                chunk_overlap_tokens=config_data["chunk_overlap"],
                chunk_type=config_data["chunk_type"],
                structure=config_data["structure"],
                source_file=str(document_path),
                profile=profile,
                rationale=config_data.get("rationale", ""),
                fallback_used=False,
                llm_model=self.llm.model
            )

            logger.info(
                f"✓ Analysis complete: {chunk_config.chunk_size_tokens} tokens, "
                f"{chunk_config.chunk_type}, {chunk_config.structure}"
            )

            return chunk_config

        except Exception as e:
            logger.warning(
                f"LLM analysis failed for {document_path.name}: {e}",
                exc_info=True
            )
            logger.info(f"Falling back to profile defaults ({profile})...")
            return self._get_fallback_config(document_path, profile)

        finally:
            # Restore original model
            if self.use_model_manager and original_model:
                self.llm.model = original_model
                logger.debug(f"Restored model to: {original_model}")

    def _extract_excerpt(self, document_path: Path, max_length: int) -> str:
        """Extract text excerpt from document

        Handles PDF, TXT, MD formats. For unsupported formats,
        returns filename as fallback.
        """
        suffix = document_path.suffix.lower()

        try:
            if suffix == ".txt" or suffix == ".md":
                with open(document_path, "r", encoding="utf-8", errors="ignore") as f:
                    return f.read(max_length)

            elif suffix == ".pdf":
                # Use PyPDFLoader for first page
                from langchain_community.document_loaders import PyPDFLoader
                loader = PyPDFLoader(str(document_path))
                pages = loader.load()

                if pages:
                    return pages[0].page_content[:max_length]
                else:
                    return f"Empty PDF: {document_path.name}"

            else:
                return f"Unsupported format {suffix}: {document_path.name}"

        except Exception as e:
            logger.warning(f"Failed to extract excerpt from {document_path.name}: {e}")
            return f"Error reading file: {document_path.name}"

    def _parse_llm_response(self, response: str) -> dict:
        """Parse LLM response and extract JSON

        Handles:
        - Raw JSON
        - JSON in markdown code blocks (```json ... ```)
        - Malformed JSON (regex extraction)

        Raises:
            ValueError: If JSON cannot be extracted
        """
        # Try direct JSON parsing
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass

        # Try extracting from markdown code block
        markdown_pattern = r"```(?:json)?\s*(\{.*?\})\s*```"
        match = re.search(markdown_pattern, response, re.DOTALL)

        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        # Try regex extraction of JSON object (greedy to capture full object)
        # Find first { and last } to capture entire JSON
        start_idx = response.find('{')
        end_idx = response.rfind('}')

        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            json_candidate = response[start_idx:end_idx+1]
            try:
                return json.loads(json_candidate)
            except json.JSONDecodeError:
                pass

        # If all parsing fails, raise error
        raise ValueError(
            f"Failed to parse JSON from LLM response:\n{response[:500]}..."
        )

    def _get_fallback_config(
        self,
        document_path: Path,
        profile: str
    ) -> ChunkConfig:
        """Get fallback configuration from profile defaults"""
        if profile not in self.profile_defaults:
            logger.warning(f"Unknown profile {profile}, using generic defaults")
            profile = "generic"

        defaults = self.profile_defaults[profile]

        return ChunkConfig.from_profile_defaults(
            profile=profile,
            source_file=str(document_path),
            defaults=defaults
        )


# Test module
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=== Test LLMDocumentAnalyzer ===\n")

    # Create test document
    test_file = Path("/tmp/test_analysis.txt")
    test_file.write_text(
        "Astrological Analysis of Natal Chart\n\n"
        "The Sun in Aries at 15 degrees represents the core identity. "
        "Mars in Scorpio at 23 degrees indicates intense emotional drive. "
        "Venus in Taurus at 8 degrees shows strong aesthetic appreciation.\n\n"
        "The square aspect between Sun and Pluto suggests transformative life themes..."
        * 10,
        encoding="utf-8"
    )

    try:
        analyzer = LLMDocumentAnalyzer()

        config = analyzer.analyze_document(
            test_file,
            profile="astrology"
        )

        print(f"✓ Analysis result:")
        print(f"  Chunk size: {config.chunk_size_tokens} tokens ({config.chunk_size_chars} chars)")
        print(f"  Overlap: {config.chunk_overlap_tokens} tokens ({config.chunk_overlap_chars} chars)")
        print(f"  Type: {config.chunk_type}")
        print(f"  Structure: {config.structure}")
        print(f"  Fallback used: {config.fallback_used}")
        print(f"  Rationale: {config.rationale[:100]}...")

    finally:
        test_file.unlink()

    print("\n=== Test complete ===")
