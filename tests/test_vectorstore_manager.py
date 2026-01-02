"""Tests for VectorStoreManager - Hierarchical dual-collection support

Following TDD approach - these tests are written BEFORE implementation.

Tests cover NEW functionality for hierarchical retrieval:
- Dual collection creation (parent_chunks + child_chunks)
- Parent chunk indexing and retrieval
- Child chunk indexing and searching
- Collection statistics for both collections
- Reset operations
"""
import pytest
from pathlib import Path
import sys
import tempfile
import shutil

# Add parent path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_manager import VectorStoreManager


class TestVectorStoreManagerHierarchical:
    """Test suite for VectorStoreManager hierarchical functionality

    Tests the NEW dual-collection architecture:
    - parent_chunks: Large semantic chunks (context holders)
    - child_chunks: Small retrieval chunks (search targets)
    """

    @pytest.fixture
    def temp_chroma_dir(self):
        """Create temporary directory for ChromaDB testing"""
        temp_dir = Path(tempfile.mkdtemp())
        yield temp_dir
        # Cleanup after test
        shutil.rmtree(temp_dir, ignore_errors=True)

    @pytest.fixture
    def embedding_manager(self):
        """Create EmbeddingManager instance for testing"""
        return EmbeddingManager()

    @pytest.fixture
    def vectorstore(self, embedding_manager, temp_chroma_dir, monkeypatch):
        """Create VectorStoreManager in hierarchical mode

        Uses temporary ChromaDB directory for isolation.
        """
        # Override config to use temp directory
        from config.config import config
        monkeypatch.setattr(config, 'CHROMA_PERSIST_DIR', temp_chroma_dir)

        # Create hierarchical vectorstore
        return VectorStoreManager(
            embedding_manager,
            collection_mode="hierarchical"
        )

    def test_dual_collection_creation(self, vectorstore):
        """Test that both parent_chunks and child_chunks collections are created

        TDD Test 1: Verify hierarchical architecture initialization
        """
        # Verify both collections exist
        assert hasattr(vectorstore, 'parent_collection'), "parent_collection should exist"
        assert hasattr(vectorstore, 'child_collection'), "child_collection should exist"

        # Verify collections are different
        assert vectorstore.parent_collection.name == "parent_chunks"
        assert vectorstore.child_collection.name == "child_chunks"

        # Verify default collection points to child (for compatibility)
        assert vectorstore.collection == vectorstore.child_collection

    def test_add_and_retrieve_parents(self, vectorstore):
        """Test parent chunk storage and ID-based retrieval

        TDD Test 2: Verify parent chunk operations
        """
        # Prepare parent chunks
        parent_chunks = [
            "This is a large semantic parent chunk about astrological houses. "
            "It contains multiple concepts that will be split into children.",
            "Another parent chunk about planetary aspects. This provides broader "
            "context for child chunks that focus on specific aspects."
        ]

        parent_metas = [
            {
                "doc_id": "doc_001",
                "parent_id": "doc_001_parent_0",
                "profile": "astrologer",
                "semantic_boundary": True
            },
            {
                "doc_id": "doc_001",
                "parent_id": "doc_001_parent_1",
                "profile": "astrologer",
                "semantic_boundary": True
            }
        ]

        parent_ids = ["doc_001_parent_0", "doc_001_parent_1"]

        # Index parent chunks
        vectorstore.add_parent_chunks(parent_chunks, parent_metas, parent_ids)

        # Verify count
        assert vectorstore.parent_collection.count() == 2

        # Retrieve parents by IDs
        result = vectorstore.get_parent_by_ids(parent_ids)

        # Assertions
        assert result is not None
        assert len(result['documents']) == 2
        assert parent_chunks[0] in result['documents']
        assert parent_chunks[1] in result['documents']
        assert result['metadatas'][0]['parent_id'] == "doc_001_parent_0"
        assert result['metadatas'][1]['parent_id'] == "doc_001_parent_1"

    def test_child_similarity_search(self, vectorstore):
        """Test child chunk indexing and similarity search

        TDD Test 3: Verify child chunk operations with parent_id references
        """
        # Prepare child chunks (linked to parents via parent_id)
        child_chunks = [
            "Astrological houses represent areas of life.",  # Child of parent_0
            "The first house governs self-identity.",        # Child of parent_0
            "Planetary aspects show relationships.",          # Child of parent_1
            "Conjunctions occur at 0 degrees.",               # Child of parent_1
        ]

        child_metas = [
            {
                "parent_id": "doc_001_parent_0",
                "doc_id": "doc_001",
                "profile": "astrologer",
                "chunk_index": 0,
                "chunk_size_tokens": 400
            },
            {
                "parent_id": "doc_001_parent_0",
                "doc_id": "doc_001",
                "profile": "astrologer",
                "chunk_index": 1,
                "chunk_size_tokens": 400
            },
            {
                "parent_id": "doc_001_parent_1",
                "doc_id": "doc_001",
                "profile": "astrologer",
                "chunk_index": 2,
                "chunk_size_tokens": 400
            },
            {
                "parent_id": "doc_001_parent_1",
                "doc_id": "doc_001",
                "profile": "astrologer",
                "chunk_index": 3,
                "chunk_size_tokens": 400
            }
        ]

        child_ids = ["child_001", "child_002", "child_003", "child_004"]

        # Index child chunks
        vectorstore.add_child_chunks(child_chunks, child_metas, child_ids)

        # Verify count
        assert vectorstore.child_collection.count() == 4

        # Search children
        query = "What are astrological houses?"
        results = vectorstore.search_children(query, k=2)

        # Assertions
        assert results is not None
        assert len(results['documents'][0]) == 2
        # Verify parent_id is in metadata (for retrieval of parents)
        assert 'parent_id' in results['metadatas'][0][0]
        assert results['metadatas'][0][0]['parent_id'] in [
            "doc_001_parent_0", "doc_001_parent_1"
        ]

    def test_profile_filtering_in_search(self, vectorstore):
        """Test that search_children respects profile filtering

        TDD Test 4: Verify metadata filtering works
        """
        # Add child chunks with different profiles
        child_chunks = [
            "Astrological houses in natal charts",
            "Legal precedent for contract law"
        ]

        child_metas = [
            {
                "parent_id": "parent_001",
                "doc_id": "doc_001",
                "profile": "astrologer",
                "chunk_index": 0
            },
            {
                "parent_id": "parent_002",
                "doc_id": "doc_002",
                "profile": "lawyer",
                "chunk_index": 0
            }
        ]

        child_ids = ["child_astro_001", "child_lawyer_001"]

        vectorstore.add_child_chunks(child_chunks, child_metas, child_ids)

        # Search with profile filter
        results = vectorstore.search_children(
            query="houses",
            k=5,
            filter_dict={"profile": "astrologer"}
        )

        # Should only return astrologer chunks
        assert len(results['metadatas'][0]) >= 1
        for meta in results['metadatas'][0]:
            assert meta['profile'] == "astrologer"

    def test_reset_collections(self, vectorstore):
        """Test deletion of both parent and child collections

        TDD Test 5: Verify migration/cleanup capability
        """
        # Add data to both collections
        vectorstore.add_parent_chunks(
            ["Parent chunk 1"],
            [{"parent_id": "p1", "doc_id": "doc_001"}],
            ["p1"]
        )

        vectorstore.add_child_chunks(
            ["Child chunk 1"],
            [{"parent_id": "p1", "doc_id": "doc_001", "chunk_index": 0}],
            ["c1"]
        )

        # Verify data exists
        assert vectorstore.parent_collection.count() > 0
        assert vectorstore.child_collection.count() > 0

        # Reset both collections
        vectorstore.reset_collections()

        # Verify collections are deleted (need recreation)
        # After reset, collections should not exist or be empty
        stats = vectorstore.get_collection_stats()
        assert stats['parent_count'] == 0
        assert stats['child_count'] == 0

    def test_get_collection_stats(self, vectorstore):
        """Test statistics for both collections

        TDD Test 6: Verify stats reporting
        """
        # Initially empty
        stats = vectorstore.get_collection_stats()
        assert stats['parent_count'] == 0
        assert stats['child_count'] == 0
        assert stats['total_chunks'] == 0

        # Add parent chunks
        vectorstore.add_parent_chunks(
            ["Parent 1", "Parent 2"],
            [
                {"parent_id": "p1", "doc_id": "doc_001"},
                {"parent_id": "p2", "doc_id": "doc_001"}
            ],
            ["p1", "p2"]
        )

        # Add child chunks
        vectorstore.add_child_chunks(
            ["Child 1", "Child 2", "Child 3"],
            [
                {"parent_id": "p1", "doc_id": "doc_001", "chunk_index": 0},
                {"parent_id": "p1", "doc_id": "doc_001", "chunk_index": 1},
                {"parent_id": "p2", "doc_id": "doc_001", "chunk_index": 0}
            ],
            ["c1", "c2", "c3"]
        )

        # Check stats
        stats = vectorstore.get_collection_stats()
        assert stats['parent_count'] == 2
        assert stats['child_count'] == 3
        assert stats['total_chunks'] == 5

    def test_parent_child_relationship(self, vectorstore):
        """Test hierarchical relationship between parents and children

        TDD Test 7: Verify parent_id linkage
        """
        # Create 1 parent with 3 children
        parent_id = "doc_001_parent_0"

        # Add parent
        vectorstore.add_parent_chunks(
            ["Large parent chunk with multiple concepts"],
            [{"parent_id": parent_id, "doc_id": "doc_001", "profile": "generic"}],
            [parent_id]
        )

        # Add 3 children linked to this parent
        child_chunks = ["Child 1", "Child 2", "Child 3"]
        child_metas = [
            {"parent_id": parent_id, "doc_id": "doc_001", "chunk_index": i}
            for i in range(3)
        ]
        child_ids = [f"child_{i}" for i in range(3)]

        vectorstore.add_child_chunks(child_chunks, child_metas, child_ids)

        # Search children
        results = vectorstore.search_children("Child", k=3)

        # Verify all children reference the same parent
        parent_ids_found = {meta['parent_id'] for meta in results['metadatas'][0]}
        assert len(parent_ids_found) == 1
        assert parent_id in parent_ids_found

        # Retrieve parent using child's parent_id
        parent_result = vectorstore.get_parent_by_ids([parent_id])
        assert len(parent_result['documents']) == 1
        assert "Large parent chunk" in parent_result['documents'][0]

    def test_backward_compatibility_mode(self, embedding_manager, temp_chroma_dir, monkeypatch):
        """Test legacy mode still works (single collection)

        TDD Test 8: Verify backward compatibility
        """
        from config.config import config
        monkeypatch.setattr(config, 'CHROMA_PERSIST_DIR', temp_chroma_dir)

        # Create in legacy mode
        legacy_vectorstore = VectorStoreManager(
            embedding_manager,
            collection_mode="legacy"
        )

        # Should have single collection
        assert hasattr(legacy_vectorstore, 'collection')
        assert legacy_vectorstore.collection.name == config.CHROMA_COLLECTION_NAME

        # Should NOT have parent/child collections
        assert not hasattr(legacy_vectorstore, 'parent_collection') or \
               legacy_vectorstore.parent_collection == legacy_vectorstore.collection


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
