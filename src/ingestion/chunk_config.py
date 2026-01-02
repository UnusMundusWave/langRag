"""Chunking configuration dataclasses and utilities"""
from dataclasses import dataclass, field, asdict
from typing import Optional, Literal
from datetime import datetime
from pathlib import Path
import json
import logging

logger = logging.getLogger(__name__)

ChunkType = Literal["technical", "narrative", "hybrid", "dense"]
StructureType = Literal["hierarchical", "linear", "fragmented", "reference"]


@dataclass
class ChunkConfig:
    """Chunking configuration for a document

    Attributes:
        chunk_size_tokens: Recommended chunk size (200-1500 tokens)
        chunk_overlap_tokens: Overlap size (10-20% of chunk_size)
        chunk_type: Content complexity type
        structure: Document structure type
        rationale: LLM explanation for recommendations
        source_file: Original document path
        profile: Target profile (astrology, lawyer, etc.)
        analyzed_at: Analysis timestamp
        fallback_used: Whether profile defaults were used
        llm_model: LLM model used for analysis (optional)
    """

    # Core chunking parameters
    chunk_size_tokens: int
    chunk_overlap_tokens: int
    chunk_type: ChunkType
    structure: StructureType

    # Metadata
    source_file: str
    profile: str
    analyzed_at: str = field(default_factory=lambda: datetime.now().isoformat())
    rationale: str = ""
    fallback_used: bool = False
    llm_model: Optional[str] = None

    # Derived fields (computed properties)
    @property
    def chunk_size_chars(self) -> int:
        """Convert tokens to characters (~4 chars/token heuristic)"""
        return self.chunk_size_tokens * 4

    @property
    def chunk_overlap_chars(self) -> int:
        """Convert overlap tokens to characters"""
        return self.chunk_overlap_tokens * 4

    def __post_init__(self):
        """Validate configuration after initialization"""
        self._validate()

    def _validate(self):
        """Validate configuration parameters"""
        # Chunk size bounds
        if not 200 <= self.chunk_size_tokens <= 1500:
            raise ValueError(
                f"chunk_size_tokens must be 200-1500, got {self.chunk_size_tokens}"
            )

        # Overlap bounds (10-20% of chunk size)
        min_overlap = int(self.chunk_size_tokens * 0.10)
        max_overlap = int(self.chunk_size_tokens * 0.20)

        if not min_overlap <= self.chunk_overlap_tokens <= max_overlap:
            logger.warning(
                f"Overlap {self.chunk_overlap_tokens} outside recommended range "
                f"[{min_overlap}, {max_overlap}] (10-20% of {self.chunk_size_tokens})"
            )

        # Enum validation (handled by type hints in Python 3.10+)
        valid_chunk_types = ["technical", "narrative", "hybrid", "dense"]
        valid_structures = ["hierarchical", "linear", "fragmented", "reference"]

        if self.chunk_type not in valid_chunk_types:
            raise ValueError(f"Invalid chunk_type: {self.chunk_type}")

        if self.structure not in valid_structures:
            raise ValueError(f"Invalid structure: {self.structure}")

    def to_dict(self) -> dict:
        """Convert to dictionary (for JSON serialization)"""
        data = asdict(self)
        # Add computed fields
        data["chunk_size_chars"] = self.chunk_size_chars
        data["chunk_overlap_chars"] = self.chunk_overlap_chars
        return data

    def save(self, output_path: Path):
        """Save configuration to JSON file"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

        logger.info(f"Config saved: {output_path}")

    @classmethod
    def load(cls, config_path: Path) -> "ChunkConfig":
        """Load configuration from JSON file"""
        config_path = Path(config_path)

        if not config_path.exists():
            raise FileNotFoundError(f"Config not found: {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Remove computed fields (will be recalculated)
        data.pop("chunk_size_chars", None)
        data.pop("chunk_overlap_chars", None)

        return cls(**data)

    @classmethod
    def from_profile_defaults(
        cls,
        profile: str,
        source_file: str,
        defaults: dict
    ) -> "ChunkConfig":
        """Create config from profile defaults (fallback)"""
        return cls(
            chunk_size_tokens=defaults["chunk_size"],
            chunk_overlap_tokens=defaults["overlap"],
            chunk_type=defaults["chunk_type"],
            structure=defaults["structure"],
            source_file=source_file,
            profile=profile,
            rationale=f"Profile default for {profile}",
            fallback_used=True
        )


def get_config_filename(source_path: Path) -> str:
    """Generate config filename from source path

    Args:
        source_path: Original document path

    Returns:
        Config filename: {stem}.chunk_config.json

    Example:
        /data/raw/astro_book_001.pdf -> astro_book_001.chunk_config.json
    """
    return f"{source_path.stem}.chunk_config.json"


class ChunkConfigManager:
    """Manager for chunking configurations by profile

    Provides default chunking configurations for different document profiles.
    """

    # Profile-specific default configurations
    PROFILE_DEFAULTS = {
        "astrology": {
            "chunk_size": 400,
            "overlap": 80,
            "chunk_type": "narrative",
            "structure": "hierarchical"
        },
        "generic": {
            "chunk_size": 512,
            "overlap": 100,
            "chunk_type": "hybrid",
            "structure": "linear"
        },
        "lawyer": {
            "chunk_size": 600,
            "overlap": 120,
            "chunk_type": "technical",
            "structure": "hierarchical"
        },
        "medical": {
            "chunk_size": 500,
            "overlap": 100,
            "chunk_type": "technical",
            "structure": "hierarchical"
        },
        "technical": {
            "chunk_size": 600,
            "overlap": 120,
            "chunk_type": "technical",
            "structure": "hierarchical"
        },
        "roman_policier": {
            "chunk_size": 1500,      # Large chunks for narrative continuity
            "overlap": 200,          # High overlap for plot coherence
            "chunk_type": "narrative",
            "structure": "hierarchical"  # Chapters → scenes → dialogues
        }
    }

    def get_config_for_profile(self, profile: str, source_file: str = "unknown") -> ChunkConfig:
        """Get chunk configuration for a specific profile

        Args:
            profile: Profile name (astrology, generic, lawyer, etc.)
            source_file: Optional source file path

        Returns:
            ChunkConfig instance with profile defaults
        """
        # Get defaults for profile (fallback to generic)
        defaults = self.PROFILE_DEFAULTS.get(profile, self.PROFILE_DEFAULTS["generic"])

        # Create config from defaults
        config = ChunkConfig.from_profile_defaults(
            profile=profile,
            source_file=source_file,
            defaults=defaults
        )

        logger.info(f"Created config for profile '{profile}': {config.chunk_size_tokens} tokens")

        return config


# Test module
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=== Test ChunkConfig ===\n")

    # Test valid config
    config = ChunkConfig(
        chunk_size_tokens=400,
        chunk_overlap_tokens=80,
        chunk_type="technical",
        structure="hierarchical",
        source_file="test.pdf",
        profile="astrology"
    )

    print(f"Chunk size: {config.chunk_size_tokens} tokens ({config.chunk_size_chars} chars)")
    print(f"Overlap: {config.chunk_overlap_tokens} tokens ({config.chunk_overlap_chars} chars)")
    print(f"Type: {config.chunk_type}")
    print(f"Structure: {config.structure}")

    # Test save/load
    test_path = Path("/tmp/test_config.json")
    config.save(test_path)
    loaded = ChunkConfig.load(test_path)
    print(f"\nSave/load successful: {loaded.chunk_size_tokens == config.chunk_size_tokens}")
    test_path.unlink()

    # Test validation (invalid size)
    try:
        invalid = ChunkConfig(
            chunk_size_tokens=2000,  # Too large
            chunk_overlap_tokens=80,
            chunk_type="technical",
            structure="hierarchical",
            source_file="test.pdf",
            profile="generic"
        )
        print("\nValidation FAILED: should have rejected size=2000")
    except ValueError as e:
        print(f"\nValidation successful: {e}")

    print("\n=== Test complete ===")
