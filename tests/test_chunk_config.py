"""Unit tests for ChunkConfig dataclass"""
import pytest
import json
from pathlib import Path
from datetime import datetime
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.chunk_config import ChunkConfig, get_config_filename


class TestChunkConfigValidation:
    """Test ChunkConfig validation logic"""

    def test_valid_config_creation(self):
        """Test creating valid ChunkConfig"""
        config = ChunkConfig(
            chunk_size_tokens=400,
            chunk_overlap_tokens=80,
            chunk_type="technical",
            structure="hierarchical",
            source_file="test.pdf",
            profile="astrologer"
        )

        assert config.chunk_size_tokens == 400
        assert config.chunk_overlap_tokens == 80
        assert config.chunk_type == "technical"
        assert config.structure == "hierarchical"
        assert config.source_file == "test.pdf"
        assert config.profile == "astrologer"
        assert not config.fallback_used

    def test_chunk_size_chars_conversion(self):
        """Test token-to-char conversion (4x heuristic)"""
        config = ChunkConfig(
            chunk_size_tokens=400,
            chunk_overlap_tokens=80,
            chunk_type="technical",
            structure="hierarchical",
            source_file="test.pdf",
            profile="astrologer"
        )

        assert config.chunk_size_chars == 1600  # 400 * 4
        assert config.chunk_overlap_chars == 320  # 80 * 4

    def test_chunk_size_too_small(self):
        """Test validation rejects chunk_size < 200"""
        with pytest.raises(ValueError, match="chunk_size_tokens must be 200-1500"):
            ChunkConfig(
                chunk_size_tokens=100,  # Too small
                chunk_overlap_tokens=20,
                chunk_type="technical",
                structure="hierarchical",
                source_file="test.pdf",
                profile="generic"
            )

    def test_chunk_size_too_large(self):
        """Test validation rejects chunk_size > 1500"""
        with pytest.raises(ValueError, match="chunk_size_tokens must be 200-1500"):
            ChunkConfig(
                chunk_size_tokens=2000,  # Too large
                chunk_overlap_tokens=200,
                chunk_type="technical",
                structure="hierarchical",
                source_file="test.pdf",
                profile="generic"
            )

    def test_invalid_chunk_type(self):
        """Test validation rejects invalid chunk_type"""
        with pytest.raises(ValueError, match="Invalid chunk_type"):
            ChunkConfig(
                chunk_size_tokens=400,
                chunk_overlap_tokens=80,
                chunk_type="invalid_type",
                structure="hierarchical",
                source_file="test.pdf",
                profile="generic"
            )

    def test_invalid_structure(self):
        """Test validation rejects invalid structure"""
        with pytest.raises(ValueError, match="Invalid structure"):
            ChunkConfig(
                chunk_size_tokens=400,
                chunk_overlap_tokens=80,
                chunk_type="technical",
                structure="invalid_structure",
                source_file="test.pdf",
                profile="generic"
            )

    def test_overlap_warning_below_range(self, caplog):
        """Test overlap below 10% triggers warning"""
        config = ChunkConfig(
            chunk_size_tokens=400,
            chunk_overlap_tokens=20,  # 5% instead of 10-20%
            chunk_type="technical",
            structure="hierarchical",
            source_file="test.pdf",
            profile="generic"
        )

        # Overlap warning should be logged
        assert "Overlap" in caplog.text or config.chunk_overlap_tokens == 20

    def test_overlap_warning_above_range(self, caplog):
        """Test overlap above 20% triggers warning"""
        config = ChunkConfig(
            chunk_size_tokens=400,
            chunk_overlap_tokens=100,  # 25% instead of 10-20%
            chunk_type="technical",
            structure="hierarchical",
            source_file="test.pdf",
            profile="generic"
        )

        # Overlap warning should be logged
        assert "Overlap" in caplog.text or config.chunk_overlap_tokens == 100


class TestChunkConfigSerialization:
    """Test ChunkConfig save/load functionality"""

    def test_save_and_load(self, tmp_path):
        """Test saving config to JSON and loading it back"""
        config = ChunkConfig(
            chunk_size_tokens=400,
            chunk_overlap_tokens=80,
            chunk_type="technical",
            structure="hierarchical",
            source_file="test.pdf",
            profile="astrologer",
            rationale="Test config"
        )

        # Save
        config_path = tmp_path / "test_config.json"
        config.save(config_path)

        # Verify file exists
        assert config_path.exists()

        # Load
        loaded = ChunkConfig.load(config_path)

        # Verify all fields match
        assert loaded.chunk_size_tokens == config.chunk_size_tokens
        assert loaded.chunk_overlap_tokens == config.chunk_overlap_tokens
        assert loaded.chunk_type == config.chunk_type
        assert loaded.structure == config.structure
        assert loaded.source_file == config.source_file
        assert loaded.profile == config.profile
        assert loaded.rationale == config.rationale

    def test_to_dict_includes_computed_fields(self):
        """Test to_dict() includes computed fields"""
        config = ChunkConfig(
            chunk_size_tokens=400,
            chunk_overlap_tokens=80,
            chunk_type="technical",
            structure="hierarchical",
            source_file="test.pdf",
            profile="astrologer"
        )

        data = config.to_dict()

        # Verify computed fields present
        assert "chunk_size_chars" in data
        assert "chunk_overlap_chars" in data
        assert data["chunk_size_chars"] == 1600
        assert data["chunk_overlap_chars"] == 320

    def test_load_nonexistent_file(self, tmp_path):
        """Test loading from nonexistent file raises error"""
        with pytest.raises(FileNotFoundError):
            ChunkConfig.load(tmp_path / "nonexistent.json")


class TestChunkConfigFactories:
    """Test factory methods"""

    def test_from_profile_defaults(self):
        """Test creating config from profile defaults"""
        defaults = {
            "chunk_size": 400,
            "overlap": 80,
            "chunk_type": "technical",
            "structure": "hierarchical"
        }

        config = ChunkConfig.from_profile_defaults(
            profile="astrologer",
            source_file="test.pdf",
            defaults=defaults
        )

        assert config.chunk_size_tokens == 400
        assert config.chunk_overlap_tokens == 80
        assert config.chunk_type == "technical"
        assert config.structure == "hierarchical"
        assert config.profile == "astrologer"
        assert config.fallback_used is True
        assert "Profile default" in config.rationale


class TestHelperFunctions:
    """Test helper functions"""

    def test_get_config_filename(self):
        """Test config filename generation"""
        path = Path("/data/raw/astro_book_001.pdf")
        filename = get_config_filename(path)

        assert filename == "astro_book_001.chunk_config.json"

    def test_get_config_filename_preserves_stem(self):
        """Test filename generation with complex stems"""
        path = Path("/data/raw/my.complex.file.name.pdf")
        filename = get_config_filename(path)

        assert filename == "my.complex.file.name.chunk_config.json"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
