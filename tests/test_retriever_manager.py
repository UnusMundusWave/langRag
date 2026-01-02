"""Tests for SovereignRetriever - Multi-level hierarchical retrieval

Following TDD approach - these tests are written BEFORE implementation.

Tests cover NEW SovereignRetriever with 3 retrieval modes:
- CHILD_ONLY: Return child chunks (legacy compatibility)
- PARENT_CONTEXT: Return parent chunks (RECOMMENDED)
- FULL_DOCUMENT: Return full docs from DocStore
"""
import pytest
from pathlib import Path
import sys
import tempfile
import shutil
from langchain.schema import Document

# Add parent path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_manager import VectorStoreManager
from src.core.docstore_manager import DocStoreManager
from src.core.retriever_manager import SovereignRetriever, RetrievalMode


class TestSovereignRetrieverModes:
    """Test suite for SovereignRetriever retrieval modes

    Tests the 3-tier hierarchical retrieval:
    Query → Child Search → Parent Fetch → (Optional) Document Fetch
    """

    @pytest.fixture
    def temp_dirs(self):
        """Create temporary directories for ChromaDB and DocStore"""
        chroma_dir = Path(tempfile.mkdtemp())
        docstore_dir = Path(tempfile.mkdtemp())
        yield chroma_dir, docstore_dir
        # Cleanup
        shutil.rmtree(chroma_dir, ignore_errors=True)
        shutil.rmtree(docstore_dir, ignore_errors=True)

    @pytest.fixture
    def setup_hierarchical_data(self, temp_dirs, monkeypatch):
        """Setup complete hierarchical data: DocStore + Parents + Children

        Returns:
            Tuple of (vectorstore, docstore, retriever)
        """
        chroma_dir, docstore_dir = temp_dirs

        # Override config paths
        from config.config import config
        monkeypatch.setattr(config, 'CHROMA_PERSIST_DIR', chroma_dir)

        # Initialize components
        emb_mgr = EmbeddingManager()
        vectorstore = VectorStoreManager(emb_mgr, collection_mode="hierarchical")
        docstore = DocStoreManager(docstore_dir)

        # Create test data hierarchy
        # Document level (DocStore)
        full_doc_content = (
            "Astrological houses represent different life areas. "
            "The first house governs self-identity and appearance. "
            "The second house relates to material possessions. "
            "The third house covers communication and learning."
        )

        docstore.add_document(
            doc_id="doc_001",
            content=full_doc_content,
            metadata={"source": "astro_basics.pdf", "profile": "astrologer"}
        )

        # Parent chunks (large semantic contexts)
        parent_chunks = [
            "Astrological houses represent different life areas. The first house governs self-identity.",
            "The second house relates to material possessions. The third house covers communication."
        ]

        parent_metas = [
            {
                "parent_id": "doc_001_parent_0",
                "doc_id": "doc_001",
                "profile": "astrologer",
                "semantic_boundary": True
            },
            {
                "parent_id": "doc_001_parent_1",
                "doc_id": "doc_001",
                "profile": "astrologer",
                "semantic_boundary": True
            }
        ]

        parent_ids = ["doc_001_parent_0", "doc_001_parent_1"]
        vectorstore.add_parent_chunks(parent_chunks, parent_metas, parent_ids)

        # Child chunks (small retrieval units)
        child_chunks = [
            "Astrological houses represent different life areas.",
            "The first house governs self-identity and appearance.",
            "The second house relates to material possessions.",
            "The third house covers communication and learning."
        ]

        child_metas = [
            {"parent_id": "doc_001_parent_0", "doc_id": "doc_001", "profile": "astrologer", "chunk_index": 0},
            {"parent_id": "doc_001_parent_0", "doc_id": "doc_001", "profile": "astrologer", "chunk_index": 1},
            {"parent_id": "doc_001_parent_1", "doc_id": "doc_001", "profile": "astrologer", "chunk_index": 2},
            {"parent_id": "doc_001_parent_1", "doc_id": "doc_001", "profile": "astrologer", "chunk_index": 3}
        ]

        child_ids = ["child_001", "child_002", "child_003", "child_004"]
        vectorstore.add_child_chunks(child_chunks, child_metas, child_ids)

        # Create retriever
        retriever = SovereignRetriever(
            vectorstore=vectorstore,
            docstore=docstore,
            mode=RetrievalMode.PARENT_CONTEXT
        )

        return vectorstore, docstore, retriever

    def test_retrieve_child_only_mode(self, setup_hierarchical_data):
        """Test CHILD_ONLY mode returns child chunks directly

        TDD Test 1: Legacy compatibility mode
        """
        vectorstore, docstore, retriever = setup_hierarchical_data

        # Set to CHILD_ONLY mode
        retriever.set_mode(RetrievalMode.CHILD_ONLY)

        # Retrieve
        results = retriever.retrieve(
            query="What are astrological houses?",
            k=2,
            profile="astrologer"
        )

        # Assertions
        assert len(results) == 2, "Should return 2 child chunks"
        assert all("content" in r for r in results), "Each result should have content"
        assert all("metadata" in r for r in results), "Each result should have metadata"
        assert all("score" in r for r in results), "Each result should have score"

        # Verify content is from child chunks (short)
        for result in results:
            content = result["content"]
            assert len(content) < 100, "CHILD_ONLY should return short child chunks"

        # Verify metadata has parent_id (linkage preserved)
        assert "parent_id" in results[0]["metadata"]

    def test_retrieve_parent_context_mode(self, setup_hierarchical_data):
        """Test PARENT_CONTEXT mode returns parent chunks

        TDD Test 2: Recommended mode for better context
        """
        vectorstore, docstore, retriever = setup_hierarchical_data

        # Set to PARENT_CONTEXT mode (or verify default)
        retriever.set_mode(RetrievalMode.PARENT_CONTEXT)

        # Retrieve
        results = retriever.retrieve(
            query="Tell me about houses in astrology",
            k=2,
            profile="astrologer"
        )

        # Assertions
        assert len(results) >= 1, "Should return parent chunks"

        # Verify content is from parent chunks (longer than children)
        for result in results:
            content = result["content"]
            # Parents should be longer than individual children
            assert len(content) > 50, "PARENT_CONTEXT should return larger parent chunks"

        # Verify metadata has matched_child_score (from child search)
        assert "matched_child_score" in results[0]["metadata"], "Should track child match score"

        # Verify parent metadata present
        assert "parent_id" in results[0]["metadata"]

    def test_retrieve_full_document_mode(self, setup_hierarchical_data):
        """Test FULL_DOCUMENT mode retrieves from DocStore

        TDD Test 3: Maximum context mode
        """
        vectorstore, docstore, retriever = setup_hierarchical_data

        # Set to FULL_DOCUMENT mode
        retriever.set_mode(RetrievalMode.FULL_DOCUMENT)

        # Retrieve
        results = retriever.retrieve(
            query="houses astrology",
            k=3,
            profile="astrologer"
        )

        # Assertions
        assert len(results) >= 1, "Should return full documents"

        # Verify content is full document (longest)
        for result in results:
            content = result["content"]
            # Full docs should be much longer
            assert len(content) > 150, "FULL_DOCUMENT should return complete documents"
            assert "first house" in content.lower(), "Should contain full document content"
            assert "second house" in content.lower()
            assert "third house" in content.lower()

        # Verify metadata indicates matched via children
        assert "matched_via_children" in results[0]["metadata"]

    def test_profile_filtering(self, setup_hierarchical_data):
        """Test that profile filtering works across all modes

        TDD Test 4: Verify metadata filtering
        """
        vectorstore, docstore, retriever = setup_hierarchical_data

        # Add data from different profile
        vectorstore.add_child_chunks(
            ["Legal precedent for contracts."],
            [{"parent_id": "p_lawyer", "doc_id": "doc_002", "profile": "lawyer", "chunk_index": 0}],
            ["child_lawyer_001"]
        )

        # Search with profile filter
        retriever.set_mode(RetrievalMode.CHILD_ONLY)
        results = retriever.retrieve(
            query="houses",
            k=5,
            profile="astrologer"
        )

        # All results should be from astrologer profile
        for result in results:
            assert result["metadata"]["profile"] == "astrologer", "Should only return astrologer chunks"

    def test_mode_switching(self, setup_hierarchical_data):
        """Test dynamic mode switching

        TDD Test 5: Verify set_mode() changes behavior
        """
        vectorstore, docstore, retriever = setup_hierarchical_data

        query = "astrological houses"

        # Mode 1: CHILD_ONLY
        retriever.set_mode(RetrievalMode.CHILD_ONLY)
        child_results = retriever.retrieve(query, k=2)
        child_lengths = [len(r["content"]) for r in child_results]

        # Mode 2: PARENT_CONTEXT
        retriever.set_mode(RetrievalMode.PARENT_CONTEXT)
        parent_results = retriever.retrieve(query, k=2)
        parent_lengths = [len(r["content"]) for r in parent_results]

        # Parents should be longer than children
        assert max(parent_lengths) > max(child_lengths), "Parent chunks should be longer"

    def test_retrieve_with_no_results(self, setup_hierarchical_data):
        """Test retrieval when no matching documents found

        TDD Test 6: Edge case handling
        """
        vectorstore, docstore, retriever = setup_hierarchical_data

        # Query completely unrelated topic
        results = retriever.retrieve(
            query="quantum physics electron spin",
            k=5,
            profile="astrologer"
        )

        # Should return results (may not be relevant, but shouldn't error)
        assert isinstance(results, list), "Should return list even if not relevant"

    def test_retriever_without_docstore(self, temp_dirs, monkeypatch):
        """Test that FULL_DOCUMENT mode requires docstore

        TDD Test 7: Validation error handling
        """
        chroma_dir, _ = temp_dirs

        from config.config import config
        monkeypatch.setattr(config, 'CHROMA_PERSIST_DIR', chroma_dir)

        emb_mgr = EmbeddingManager()
        vectorstore = VectorStoreManager(emb_mgr, collection_mode="hierarchical")

        # Create retriever WITHOUT docstore
        with pytest.raises(ValueError, match="FULL_DOCUMENT mode requires docstore"):
            SovereignRetriever(
                vectorstore=vectorstore,
                docstore=None,
                mode=RetrievalMode.FULL_DOCUMENT
            )

    def test_parent_context_deduplication(self, setup_hierarchical_data):
        """Test that parent chunks are deduplicated when multiple children match

        TDD Test 8: Verify deduplication logic
        """
        vectorstore, docstore, retriever = setup_hierarchical_data

        retriever.set_mode(RetrievalMode.PARENT_CONTEXT)

        # Query that matches multiple children from same parent
        results = retriever.retrieve(
            query="first house identity",
            k=5,  # Request more than exist
            profile="astrologer"
        )

        # Should deduplicate parents (not return same parent twice)
        parent_ids = [r["metadata"]["parent_id"] for r in results]
        unique_parents = set(parent_ids)

        # Unique count should match result count
        assert len(unique_parents) == len(results), "Should not return duplicate parents"

    def test_score_propagation(self, setup_hierarchical_data):
        """Test that similarity scores are correctly propagated

        TDD Test 9: Verify scoring
        """
        vectorstore, docstore, retriever = setup_hierarchical_data

        retriever.set_mode(RetrievalMode.PARENT_CONTEXT)

        results = retriever.retrieve(
            query="houses",
            k=2,
            profile="astrologer"
        )

        # Verify scores are present and valid
        for result in results:
            score = result["score"]
            assert 0 <= score <= 1, f"Score should be 0-1 (got {score})"

        # Scores should be sorted (best first)
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True), "Results should be sorted by score (desc)"

    def test_k_parameter_limits_results(self, setup_hierarchical_data):
        """Test that k parameter correctly limits result count

        TDD Test 10: Verify top-k retrieval
        """
        vectorstore, docstore, retriever = setup_hierarchical_data

        retriever.set_mode(RetrievalMode.CHILD_ONLY)

        # Request only 1 result
        results_k1 = retriever.retrieve("houses", k=1)
        assert len(results_k1) == 1, "k=1 should return 1 result"

        # Request 3 results
        results_k3 = retriever.retrieve("houses", k=3)
        assert len(results_k3) == 3, "k=3 should return 3 results"

    def test_retriever_initialization_default_mode(self, temp_dirs, monkeypatch):
        """Test retriever defaults to PARENT_CONTEXT mode

        TDD Test 11: Verify default behavior
        """
        chroma_dir, docstore_dir = temp_dirs

        from config.config import config
        monkeypatch.setattr(config, 'CHROMA_PERSIST_DIR', chroma_dir)

        emb_mgr = EmbeddingManager()
        vectorstore = VectorStoreManager(emb_mgr, collection_mode="hierarchical")
        docstore = DocStoreManager(docstore_dir)

        # Create retriever without specifying mode
        retriever = SovereignRetriever(vectorstore, docstore)

        # Should default to PARENT_CONTEXT
        assert retriever.mode == RetrievalMode.PARENT_CONTEXT, "Should default to PARENT_CONTEXT"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
