"""Tests for DocStoreManager - Document-level storage using LocalFileStore

Following TDD approach - these tests are written BEFORE implementation.
"""
import pytest
import json
from pathlib import Path
import tempfile
import shutil
import sys

# Add parent path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.docstore_manager import DocStoreManager


class TestDocStoreManager:
    """Test suite for DocStoreManager

    Tests cover:
    - Basic storage and retrieval
    - Batch operations
    - Missing document handling
    - Store reset
    - Statistics
    """

    @pytest.fixture
    def temp_storage_dir(self):
        """Create temporary directory for testing"""
        temp_dir = Path(tempfile.mkdtemp())
        yield temp_dir
        # Cleanup after test
        shutil.rmtree(temp_dir, ignore_errors=True)

    @pytest.fixture
    def docstore(self, temp_storage_dir):
        """Create DocStoreManager instance for testing"""
        return DocStoreManager(storage_dir=temp_storage_dir)

    def test_add_and_get_document(self, docstore):
        """Test basic document storage and retrieval

        TDD Test 1: Verify core functionality
        """
        # Prepare test data
        doc_id = "test_doc_001"
        content = "This is a test document about astrological symbolism."
        metadata = {
            "source": "test_astro_book.pdf",
            "profile": "astrologer",
            "analyzed_at": "2025-12-27T10:00:00Z"
        }

        # Store document
        docstore.add_document(doc_id, content, metadata)

        # Retrieve document
        result = docstore.get_document(doc_id)

        # Assertions
        assert result is not None, "Document should be retrieved"
        assert result["doc_id"] == doc_id, "doc_id should match"
        assert result["content"] == content, "Content should match"
        assert result["metadata"]["source"] == "test_astro_book.pdf"
        assert result["metadata"]["profile"] == "astrologer"

    def test_batch_operations(self, docstore):
        """Test batch retrieval of multiple documents

        TDD Test 2: Verify mget performance
        """
        # Store multiple documents
        docs = [
            ("doc_001", "Content 1", {"source": "file1.pdf", "profile": "generic"}),
            ("doc_002", "Content 2", {"source": "file2.pdf", "profile": "astrologer"}),
            ("doc_003", "Content 3", {"source": "file3.pdf", "profile": "lawyer"}),
        ]

        for doc_id, content, metadata in docs:
            docstore.add_document(doc_id, content, metadata)

        # Batch retrieve
        doc_ids = ["doc_001", "doc_002", "doc_003"]
        results = docstore.get_documents_batch(doc_ids)

        # Assertions
        assert len(results) == 3, "Should retrieve 3 documents"
        assert results[0]["doc_id"] == "doc_001"
        assert results[1]["doc_id"] == "doc_002"
        assert results[2]["doc_id"] == "doc_003"
        assert results[0]["content"] == "Content 1"
        assert results[1]["metadata"]["profile"] == "astrologer"

    def test_missing_document_returns_none(self, docstore):
        """Test graceful handling of missing documents

        TDD Test 3: Verify error handling
        """
        # Try to retrieve non-existent document
        result = docstore.get_document("nonexistent_doc_id")

        # Should return None instead of raising error
        assert result is None, "Missing document should return None"

    def test_batch_with_missing_documents(self, docstore):
        """Test batch retrieval with some missing documents

        TDD Test 4: Verify partial success in batch operations
        """
        # Store one document
        docstore.add_document("doc_001", "Content 1", {"source": "file1.pdf"})

        # Request batch with one existing, one missing
        results = docstore.get_documents_batch(["doc_001", "doc_missing"])

        # Assertions
        assert len(results) == 2
        assert results[0] is not None, "First doc should exist"
        assert results[1] is None, "Second doc should be None"
        assert results[0]["doc_id"] == "doc_001"

    def test_reset_store(self, docstore):
        """Test full deletion of document store

        TDD Test 5: Verify migration/cleanup capability
        """
        # Store documents
        docstore.add_document("doc_001", "Content 1", {"source": "file1.pdf"})
        docstore.add_document("doc_002", "Content 2", {"source": "file2.pdf"})

        # Verify they exist
        assert docstore.get_document("doc_001") is not None
        assert docstore.get_document("doc_002") is not None

        # Reset store
        docstore.reset_store()

        # Verify documents are deleted
        assert docstore.get_document("doc_001") is None
        assert docstore.get_document("doc_002") is None

    def test_get_stats(self, docstore):
        """Test statistics retrieval

        TDD Test 6: Verify stats reporting
        """
        # Initially empty
        stats = docstore.get_stats()
        assert stats["document_count"] == 0

        # Add documents
        docstore.add_document("doc_001", "Content 1", {"source": "file1.pdf"})
        docstore.add_document("doc_002", "Content 2", {"source": "file2.pdf"})

        # Check stats
        stats = docstore.get_stats()
        assert stats["document_count"] == 2
        assert "storage_dir" in stats
        assert "size_mb" in stats
        assert stats["size_mb"] >= 0  # Should have some size

    def test_delete_document(self, docstore):
        """Test individual document deletion

        TDD Test 7: Verify deletion functionality
        """
        # Store document
        docstore.add_document("doc_001", "Content 1", {"source": "file1.pdf"})
        assert docstore.get_document("doc_001") is not None

        # Delete document
        docstore.delete_document("doc_001")

        # Verify deletion
        assert docstore.get_document("doc_001") is None

    def test_update_document(self, docstore):
        """Test updating existing document

        TDD Test 8: Verify overwrite behavior
        """
        # Store initial document
        doc_id = "doc_001"
        docstore.add_document(doc_id, "Original content", {"version": "1"})

        # Update with new content
        docstore.add_document(doc_id, "Updated content", {"version": "2"})

        # Retrieve and verify update
        result = docstore.get_document(doc_id)
        assert result["content"] == "Updated content"
        assert result["metadata"]["version"] == "2"

    def test_large_document_storage(self, docstore):
        """Test storage of large documents

        TDD Test 9: Verify handling of realistic document sizes
        """
        # Create large document (simulate 100KB text)
        doc_id = "large_doc_001"
        content = "A" * 100_000  # 100KB of text
        metadata = {"source": "large_file.pdf", "size": len(content)}

        # Store and retrieve
        docstore.add_document(doc_id, content, metadata)
        result = docstore.get_document(doc_id)

        # Verify
        assert result is not None
        assert len(result["content"]) == 100_000
        assert result["metadata"]["size"] == 100_000


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
