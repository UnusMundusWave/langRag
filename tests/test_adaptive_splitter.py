"""Unit tests for AdaptiveTextSplitter"""
import pytest
from pathlib import Path
import sys
from langchain.schema import Document

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.adaptive_splitter import AdaptiveTextSplitter
from src.ingestion.chunk_config import ChunkConfig


class TestAdaptiveSplitting:
    """Test adaptive splitting with ChunkConfig"""

    def test_split_with_config_basic(self):
        """Test basic splitting with ChunkConfig"""
        # Create test document
        test_doc = Document(
            page_content="Paragraph 1.\n\n" * 100 + "Paragraph 2.\n\n" * 100,
            metadata={"source": "test.txt", "page": 1}
        )

        # Create test config (valid range: 200-1500 tokens)
        config = ChunkConfig(
            chunk_size_tokens=400,
            chunk_overlap_tokens=80,
            chunk_type="technical",
            structure="hierarchical",
            source_file="test.txt",
            profile="astrologer"
        )

        # Split
        splitter = AdaptiveTextSplitter()
        chunks = splitter.split_with_config([test_doc], config)

        # Verify chunks created
        assert len(chunks) > 0
        assert all(isinstance(c, Document) for c in chunks)

    def test_split_with_config_metadata_enrichment(self):
        """Test metadata enrichment with adaptive chunking"""
        test_doc = Document(
            page_content="Test content " * 200,
            metadata={"source": "test.txt"}
        )

        config = ChunkConfig(
            chunk_size_tokens=400,
            chunk_overlap_tokens=80,
            chunk_type="technical",
            structure="hierarchical",
            source_file="test.txt",
            profile="astrologer",
            rationale="Test rationale"
        )

        splitter = AdaptiveTextSplitter()
        chunks = splitter.split_with_config([test_doc], config)

        # Verify first chunk has all metadata fields
        chunk = chunks[0]
        metadata = chunk.metadata

        # Original metadata preserved
        assert metadata["source"] == "test.txt"

        # Adaptive chunking metadata added
        assert metadata["chunk_size_tokens"] == 400
        assert metadata["chunk_size_chars"] == 1600
        assert metadata["chunk_overlap_tokens"] == 80
        assert metadata["chunk_overlap_chars"] == 320
        assert metadata["chunk_type"] == "technical"
        assert metadata["structure"] == "hierarchical"
        assert metadata["complexity"] == "technical"
        assert metadata["chunking_version"] == "v2_llm_guided"
        assert "llm_analysis_timestamp" in metadata
        assert metadata["fallback_used"] is False
        assert "chunk_length" in metadata

    def test_split_with_config_empty_documents(self):
        """Test splitting empty document list"""
        config = ChunkConfig(
            chunk_size_tokens=400,
            chunk_overlap_tokens=80,
            chunk_type="technical",
            structure="hierarchical",
            source_file="test.txt",
            profile="generic"
        )

        splitter = AdaptiveTextSplitter()
        chunks = splitter.split_with_config([], config)

        assert chunks == []

    def test_split_with_config_multiple_documents(self):
        """Test splitting multiple documents"""
        docs = [
            Document(page_content="Document 1 " * 50, metadata={"source": "doc1.txt"}),
            Document(page_content="Document 2 " * 50, metadata={"source": "doc2.txt"}),
        ]

        config = ChunkConfig(
            chunk_size_tokens=300,
            chunk_overlap_tokens=60,
            chunk_type="narrative",
            structure="linear",
            source_file="multi.txt",
            profile="journalist"
        )

        splitter = AdaptiveTextSplitter()
        chunks = splitter.split_with_config(docs, config)

        # Verify chunks from both documents
        assert len(chunks) > 0
        sources = {c.metadata["source"] for c in chunks}
        assert "doc1.txt" in sources
        assert "doc2.txt" in sources


class TestBackwardCompatibility:
    """Test backward-compatible split_documents method"""

    def test_split_documents_default_params(self):
        """Test split_documents with default params"""
        test_doc = Document(
            page_content="Test content " * 200,
            metadata={"source": "test.txt"}
        )

        splitter = AdaptiveTextSplitter()
        chunks = splitter.split_documents([test_doc])

        # Verify chunks created
        assert len(chunks) > 0

        # Verify v1_fixed version tag
        assert chunks[0].metadata["chunking_version"] == "v1_fixed"
        assert chunks[0].metadata["fallback_used"] is True

    def test_split_documents_custom_params(self):
        """Test split_documents with custom chunk size"""
        test_doc = Document(
            page_content="Test content " * 200,
            metadata={"source": "test.txt"}
        )

        splitter = AdaptiveTextSplitter()
        chunks = splitter.split_documents(
            [test_doc],
            chunk_size=1000,  # Must result in >=200 tokens (1000 chars / 4 = 250 tokens)
            chunk_overlap=200  # Must be 10-20% of chunk size
        )

        # Verify chunks use custom params
        assert chunks[0].metadata["chunk_size_chars"] == 1000
        assert chunks[0].metadata["chunk_overlap_chars"] == 200
        assert chunks[0].metadata["chunking_version"] == "v1_fixed"

    def test_split_documents_preserves_metadata(self):
        """Test backward-compatible method preserves original metadata"""
        test_doc = Document(
            page_content="Test content " * 100,
            metadata={"source": "test.txt", "page": 5, "custom_field": "value"}
        )

        splitter = AdaptiveTextSplitter()
        chunks = splitter.split_documents([test_doc])

        # Verify original metadata preserved
        chunk = chunks[0]
        assert chunk.metadata["source"] == "test.txt"
        assert chunk.metadata["page"] == 5
        assert chunk.metadata["custom_field"] == "value"


class TestEdgeCases:
    """Test edge cases and error handling"""

    def test_very_small_chunk_size(self):
        """Test splitting with very small chunk size"""
        test_doc = Document(
            page_content="Short text",
            metadata={"source": "test.txt"}
        )

        config = ChunkConfig(
            chunk_size_tokens=200,  # Minimum allowed
            chunk_overlap_tokens=40,
            chunk_type="technical",
            structure="hierarchical",
            source_file="test.txt",
            profile="generic"
        )

        splitter = AdaptiveTextSplitter()
        chunks = splitter.split_with_config([test_doc], config)

        # Should create at least one chunk
        assert len(chunks) >= 1

    def test_very_large_chunk_size(self):
        """Test splitting with large chunk size"""
        test_doc = Document(
            page_content="Test " * 100,
            metadata={"source": "test.txt"}
        )

        config = ChunkConfig(
            chunk_size_tokens=1500,  # Maximum allowed
            chunk_overlap_tokens=300,
            chunk_type="narrative",
            structure="linear",
            source_file="test.txt",
            profile="journalist"
        )

        splitter = AdaptiveTextSplitter()
        chunks = splitter.split_with_config([test_doc], config)

        # Should handle large chunk size
        assert len(chunks) >= 1

    def test_chunk_type_variations(self):
        """Test all valid chunk types"""
        test_doc = Document(
            page_content="Test content " * 100,
            metadata={"source": "test.txt"}
        )

        chunk_types = ["technical", "narrative", "hybrid", "dense"]
        splitter = AdaptiveTextSplitter()

        for chunk_type in chunk_types:
            config = ChunkConfig(
                chunk_size_tokens=400,
                chunk_overlap_tokens=80,
                chunk_type=chunk_type,
                structure="hierarchical",
                source_file="test.txt",
                profile="generic"
            )

            chunks = splitter.split_with_config([test_doc], config)

            # Verify chunk type in metadata
            assert chunks[0].metadata["chunk_type"] == chunk_type
            assert len(chunks) > 0

    def test_structure_variations(self):
        """Test all valid structure types"""
        test_doc = Document(
            page_content="Test content " * 100,
            metadata={"source": "test.txt"}
        )

        structures = ["hierarchical", "linear", "fragmented", "reference"]
        splitter = AdaptiveTextSplitter()

        for structure in structures:
            config = ChunkConfig(
                chunk_size_tokens=400,
                chunk_overlap_tokens=80,
                chunk_type="hybrid",
                structure=structure,
                source_file="test.txt",
                profile="generic"
            )

            chunks = splitter.split_with_config([test_doc], config)

            # Verify structure in metadata
            assert chunks[0].metadata["structure"] == structure
            assert len(chunks) > 0


class TestHierarchicalSplitting:
    """Test hierarchical splitting with SemanticChunker

    TDD Tests for NEW split_hierarchical() method (Phase 2).
    Tests parent/child generation with semantic boundaries.
    """

    @pytest.fixture
    def embedding_manager(self):
        """Create EmbeddingManager for SemanticChunker"""
        from src.core.embedding_manager import EmbeddingManager
        return EmbeddingManager()

    def test_hierarchical_split_creates_parents_and_children(self, embedding_manager):
        """Test that split_hierarchical() returns both parent and child chunks

        TDD Test 1: Verify dual output (parents, children)
        """
        # Create test document with clear semantic sections
        test_doc = Document(
            page_content=(
                "Astrological Houses and Their Meanings.\n\n"
                "The first house represents self-identity and personal appearance. "
                "It governs how we present ourselves to the world. "
                "This house is ruled by Aries and Mars.\n\n"
                "The second house represents material possessions and values. "
                "It shows our relationship with money and resources. "
                "This house is ruled by Taurus and Venus.\n\n"
                "The third house represents communication and learning. "
                "It governs siblings, neighbors, and short trips. "
                "This house is ruled by Gemini and Mercury."
            ),
            metadata={"source": "astro_basics.txt", "doc_id": "doc_001", "profile": "astrologer"}
        )

        # Create config for child chunk sizing
        config = ChunkConfig(
            chunk_size_tokens=400,  # Child chunk size
            chunk_overlap_tokens=80,
            chunk_type="technical",
            structure="hierarchical",
            source_file="astro_basics.txt",
            profile="astrologer"
        )

        # Split hierarchically
        splitter = AdaptiveTextSplitter()
        parent_chunks, child_chunks = splitter.split_hierarchical(
            documents=[test_doc],
            chunk_config=config,
            embedding_manager=embedding_manager
        )

        # Assertions
        assert isinstance(parent_chunks, list), "Should return list of parent chunks"
        assert isinstance(child_chunks, list), "Should return list of child chunks"
        assert len(parent_chunks) > 0, "Should create parent chunks"
        assert len(child_chunks) > 0, "Should create child chunks"

        # Both should be Document objects
        assert all(isinstance(p, Document) for p in parent_chunks)
        assert all(isinstance(c, Document) for c in child_chunks)

    def test_child_chunks_reference_parent_id(self, embedding_manager):
        """Test that child chunks have parent_id metadata linking to parents

        TDD Test 2: Verify parent_id linkage
        """
        test_doc = Document(
            page_content="Section 1: Introduction.\n\n" + "Content " * 200 + "\n\nSection 2: Details.\n\n" + "More content " * 200,
            metadata={"source": "test.txt", "doc_id": "doc_001", "profile": "generic"}
        )

        config = ChunkConfig(
            chunk_size_tokens=400,
            chunk_overlap_tokens=80,
            chunk_type="hybrid",
            structure="linear",
            source_file="test.txt",
            profile="generic"
        )

        splitter = AdaptiveTextSplitter()
        parent_chunks, child_chunks = splitter.split_hierarchical(
            [test_doc], config, embedding_manager
        )

        # Verify parent metadata
        for parent in parent_chunks:
            assert "parent_id" in parent.metadata, "Parents should have parent_id"
            assert "doc_id" in parent.metadata, "Parents should have doc_id"
            assert "semantic_boundary" in parent.metadata, "Parents should mark semantic boundaries"

        # Verify child metadata
        for child in child_chunks:
            assert "parent_id" in child.metadata, "Children must have parent_id"
            assert "doc_id" in child.metadata, "Children must have doc_id"
            assert "chunk_index" in child.metadata, "Children must have chunk_index"

            # Verify parent_id references an actual parent
            parent_ids = {p.metadata["parent_id"] for p in parent_chunks}
            assert child.metadata["parent_id"] in parent_ids, "Child parent_id must reference existing parent"

    def test_semantic_boundaries_respected(self, embedding_manager):
        """Test that SemanticChunker creates meaningful parent boundaries

        TDD Test 3: Verify semantic chunking quality
        """
        # Document with VERY clear semantic sections
        test_doc = Document(
            page_content=(
                "SECTION A: Planetary Dignities.\n"
                "Planets have strength in certain signs. " * 50 + "\n\n"
                "SECTION B: House Systems.\n"
                "Different methods calculate house cusps. " * 50 + "\n\n"
                "SECTION C: Aspect Patterns.\n"
                "Configurations of aspects form patterns. " * 50
            ),
            metadata={"source": "astro_advanced.txt", "doc_id": "doc_002", "profile": "astrologer"}
        )

        config = ChunkConfig(
            chunk_size_tokens=300,  # Smaller children
            chunk_overlap_tokens=60,
            chunk_type="technical",
            structure="hierarchical",
            source_file="astro_advanced.txt",
            profile="astrologer"
        )

        splitter = AdaptiveTextSplitter()
        parent_chunks, child_chunks = splitter.split_hierarchical(
            [test_doc], config, embedding_manager
        )

        # Verify parents created (should be at least 2-3 for these sections)
        assert len(parent_chunks) >= 2, "Should create multiple parents for distinct sections"

        # Verify semantic_boundary flag
        for parent in parent_chunks:
            assert parent.metadata["semantic_boundary"] is True

        # Verify parent lengths are reasonable (not too small)
        for parent in parent_chunks:
            assert len(parent.page_content) > 500, "Parents should be substantial (>500 chars)"

    def test_parent_count_less_than_child_count(self, embedding_manager):
        """Test hierarchical relationship: 1 parent → N children

        TDD Test 4: Verify parent/child ratio
        """
        test_doc = Document(
            page_content="Long document content. " * 500,  # Enough for multiple parents and many children
            metadata={"source": "long_doc.txt", "doc_id": "doc_003", "profile": "generic"}
        )

        config = ChunkConfig(
            chunk_size_tokens=400,
            chunk_overlap_tokens=80,
            chunk_type="narrative",
            structure="linear",
            source_file="long_doc.txt",
            profile="generic"
        )

        splitter = AdaptiveTextSplitter()
        parent_chunks, child_chunks = splitter.split_hierarchical(
            [test_doc], config, embedding_manager
        )

        # Hierarchical relationship: parents should be fewer than children
        assert len(parent_chunks) < len(child_chunks), "Should have more children than parents (hierarchical)"

        # Typical ratio: 1 parent → 3-10 children
        ratio = len(child_chunks) / len(parent_chunks)
        assert ratio >= 1.5, f"Child/parent ratio should be >=1.5 (got {ratio:.2f})"
        assert ratio <= 20, f"Child/parent ratio should be <=20 (got {ratio:.2f})"

    def test_metadata_enrichment_v3_hierarchical_semantic(self, embedding_manager):
        """Test that hierarchical chunks have v3_hierarchical_semantic version

        TDD Test 5: Verify versioning and metadata enrichment
        """
        test_doc = Document(
            page_content="Test content " * 100,
            metadata={"source": "test.txt", "doc_id": "doc_004", "profile": "engineer"}
        )

        config = ChunkConfig(
            chunk_size_tokens=400,
            chunk_overlap_tokens=80,
            chunk_type="technical",
            structure="hierarchical",
            source_file="test.txt",
            profile="engineer"
        )

        splitter = AdaptiveTextSplitter()
        parent_chunks, child_chunks = splitter.split_hierarchical(
            [test_doc], config, embedding_manager
        )

        # Verify child metadata (main retrieval target)
        for child in child_chunks:
            meta = child.metadata

            # Version tag
            assert meta["chunking_version"] == "v3_hierarchical_semantic", "Should use v3 version"

            # Hierarchical metadata
            assert "parent_id" in meta
            assert "doc_id" in meta
            assert "chunk_index" in meta

            # Adaptive chunking metadata (from config)
            assert meta["chunk_size_tokens"] == 400
            assert meta["chunk_type"] == "technical"
            assert meta["structure"] == "hierarchical"

        # Verify parent metadata
        for parent in parent_chunks:
            meta = parent.metadata
            assert "parent_id" in meta
            assert "doc_id" in meta
            assert "semantic_boundary" in meta
            assert meta["semantic_boundary"] is True

    def test_multiple_documents_hierarchical_split(self, embedding_manager):
        """Test hierarchical splitting with multiple documents

        TDD Test 6: Verify batch processing
        """
        docs = [
            Document(
                page_content="Document 1 content. " * 100,
                metadata={"source": "doc1.txt", "doc_id": "doc_001", "profile": "lawyer"}
            ),
            Document(
                page_content="Document 2 content. " * 100,
                metadata={"source": "doc2.txt", "doc_id": "doc_002", "profile": "lawyer"}
            )
        ]

        config = ChunkConfig(
            chunk_size_tokens=400,
            chunk_overlap_tokens=80,
            chunk_type="technical",
            structure="reference",
            source_file="multi_docs.txt",
            profile="lawyer"
        )

        splitter = AdaptiveTextSplitter()
        parent_chunks, child_chunks = splitter.split_hierarchical(
            docs, config, embedding_manager
        )

        # Verify chunks from both documents
        parent_sources = {p.metadata.get("source") for p in parent_chunks}
        child_sources = {c.metadata.get("source") for c in child_chunks}

        assert "doc1.txt" in parent_sources
        assert "doc2.txt" in parent_sources
        assert "doc1.txt" in child_sources
        assert "doc2.txt" in child_sources

        # Verify doc_ids are distinct
        parent_doc_ids = {p.metadata["doc_id"] for p in parent_chunks}
        assert len(parent_doc_ids) == 2, "Should have chunks from both doc_ids"

    def test_empty_document_list(self, embedding_manager):
        """Test hierarchical splitting with empty document list

        TDD Test 7: Verify edge case handling
        """
        config = ChunkConfig(
            chunk_size_tokens=400,
            chunk_overlap_tokens=80,
            chunk_type="hybrid",
            structure="linear",
            source_file="empty.txt",
            profile="generic"
        )

        splitter = AdaptiveTextSplitter()
        parent_chunks, child_chunks = splitter.split_hierarchical(
            [], config, embedding_manager
        )

        # Should return empty lists (not error)
        assert parent_chunks == []
        assert child_chunks == []

    def test_parent_index_sequential(self, embedding_manager):
        """Test that parent_index is sequential per document

        TDD Test 8: Verify parent indexing
        """
        test_doc = Document(
            page_content="Content " * 300,
            metadata={"source": "test.txt", "doc_id": "doc_001", "profile": "generic"}
        )

        config = ChunkConfig(
            chunk_size_tokens=400,
            chunk_overlap_tokens=80,
            chunk_type="narrative",
            structure="linear",
            source_file="test.txt",
            profile="generic"
        )

        splitter = AdaptiveTextSplitter()
        parent_chunks, _ = splitter.split_hierarchical(
            [test_doc], config, embedding_manager
        )

        # Verify parent_index is sequential
        parent_indices = [p.metadata.get("parent_index") for p in parent_chunks]
        expected_indices = list(range(len(parent_chunks)))

        assert parent_indices == expected_indices, "parent_index should be sequential (0, 1, 2, ...)"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
