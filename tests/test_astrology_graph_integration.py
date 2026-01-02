"""Integration tests for AstrologyGraph with SovereignRetriever

Tests that AstrologyGraph correctly integrates with SovereignRetriever
for hierarchical retrieval.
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
from src.core.docstore_manager import DocStoreManager
from src.core.retriever_manager import SovereignRetriever, RetrievalMode
from src.graphs.profiles.astrology_graph import AstrologyGraph


class MockLLMClient:
    """Mock LLM client for testing"""
    def __init__(self):
        self.verbose = False

    def generate(self, prompt, **kwargs):
        """Mock generation"""
        return {"response": "Mock astrology interpretation", "success": True}


class TestAstrologyGraphIntegration:
    """Test suite for AstrologyGraph with SovereignRetriever integration"""

    @pytest.fixture
    def temp_dirs(self):
        """Create temporary directories"""
        chroma_dir = Path(tempfile.mkdtemp())
        docstore_dir = Path(tempfile.mkdtemp())
        yield chroma_dir, docstore_dir
        # Cleanup
        shutil.rmtree(chroma_dir, ignore_errors=True)
        shutil.rmtree(docstore_dir, ignore_errors=True)

    @pytest.fixture
    def setup_astrology_system(self, temp_dirs, monkeypatch):
        """Setup complete astrology system with hierarchical data

        Returns:
            Tuple of (graph, retriever, vectorstore, docstore)
        """
        chroma_dir, docstore_dir = temp_dirs

        # Override config
        from config.config import config
        monkeypatch.setattr(config, 'CHROMA_PERSIST_DIR', chroma_dir)

        # Initialize components
        emb_mgr = EmbeddingManager()
        vectorstore = VectorStoreManager(emb_mgr, collection_mode="hierarchical")
        docstore = DocStoreManager(docstore_dir)

        # Create test astrology data
        astro_content = (
            "Le Soleil en Bélier représente une énergie dynamique et pionnière. "
            "Les natifs du Bélier sont souvent courageux, entreprenants et directs. "
            "La Lune en Cancer apporte sensibilité émotionnelle et attachement familial. "
            "Mercure en Gémeaux favorise la communication rapide et l'adaptabilité mentale."
        )

        # Add to DocStore
        docstore.add_document(
            doc_id="astro_001",
            content=astro_content,
            metadata={"source": "astrologie_basique.pdf", "profile": "astrology"}
        )

        # Parent chunks
        parent_chunks = [
            "Le Soleil en Bélier représente une énergie dynamique et pionnière. Les natifs du Bélier sont souvent courageux.",
            "La Lune en Cancer apporte sensibilité émotionnelle. Mercure en Gémeaux favorise la communication."
        ]

        parent_metas = [
            {"parent_id": "astro_001_parent_0", "doc_id": "astro_001", "profile": "astrology", "semantic_boundary": True},
            {"parent_id": "astro_001_parent_1", "doc_id": "astro_001", "profile": "astrology", "semantic_boundary": True}
        ]

        parent_ids = ["astro_001_parent_0", "astro_001_parent_1"]
        vectorstore.add_parent_chunks(parent_chunks, parent_metas, parent_ids)

        # Child chunks
        child_chunks = [
            "Le Soleil en Bélier représente une énergie dynamique et pionnière.",
            "Les natifs du Bélier sont souvent courageux, entreprenants et directs.",
            "La Lune en Cancer apporte sensibilité émotionnelle et attachement familial.",
            "Mercure en Gémeaux favorise la communication rapide et l'adaptabilité mentale."
        ]

        child_metas = [
            {"parent_id": "astro_001_parent_0", "doc_id": "astro_001", "profile": "astrology", "chunk_index": 0},
            {"parent_id": "astro_001_parent_0", "doc_id": "astro_001", "profile": "astrology", "chunk_index": 1},
            {"parent_id": "astro_001_parent_1", "doc_id": "astro_001", "profile": "astrology", "chunk_index": 2},
            {"parent_id": "astro_001_parent_1", "doc_id": "astro_001", "profile": "astrology", "chunk_index": 3}
        ]

        child_ids = ["astro_child_001", "astro_child_002", "astro_child_003", "astro_child_004"]
        vectorstore.add_child_chunks(child_chunks, child_metas, child_ids)

        # Create retriever
        retriever = SovereignRetriever(
            vectorstore=vectorstore,
            docstore=docstore,
            mode=RetrievalMode.PARENT_CONTEXT
        )

        # Create mock LLM
        llm_client = MockLLMClient()

        # Create graph with retriever
        graph = AstrologyGraph(retriever=retriever, llm_client=llm_client)

        return graph, retriever, vectorstore, docstore

    def test_astrology_graph_initialization_with_retriever(self, setup_astrology_system):
        """Test that AstrologyGraph initializes correctly with SovereignRetriever

        TDD Test 1: Verify initialization
        """
        graph, retriever, vectorstore, docstore = setup_astrology_system

        # Assertions
        assert graph.retriever is not None, "Graph should have retriever"
        assert graph.llm_client is not None, "Graph should have LLM client"
        assert isinstance(graph.retriever, SovereignRetriever), "Retriever should be SovereignRetriever"

    def test_retrieve_references_uses_sovereign_retriever(self, setup_astrology_system):
        """Test that _retrieve_references uses SovereignRetriever

        TDD Test 2: Verify retrieval method
        """
        graph, retriever, vectorstore, docstore = setup_astrology_system

        # Create test state
        state = {
            "question": "Qu'est-ce que le Soleil en Bélier?",
            "birth_data": {},
            "chart_elements": {},
            "documents": [],
            "metadata": {}
        }

        # Execute retrieve node
        result_state = graph._retrieve_references(state)

        # Assertions
        assert "documents" in result_state, "State should have documents"
        assert len(result_state["documents"]) > 0, "Should retrieve documents"
        assert result_state["metadata"]["num_documents"] > 0, "Should track document count"

        # Verify documents have proper structure
        first_doc = result_state["documents"][0]
        assert hasattr(first_doc, "page_content"), "Should be LangChain Document"
        assert hasattr(first_doc, "metadata"), "Should have metadata"

    def test_parent_context_returned_by_default(self, setup_astrology_system):
        """Test that parent chunks are returned (not child chunks)

        TDD Test 3: Verify hierarchical retrieval
        """
        graph, retriever, vectorstore, docstore = setup_astrology_system

        # Verify retriever mode
        assert retriever.mode == RetrievalMode.PARENT_CONTEXT, "Should use PARENT_CONTEXT mode"

        # Create test state
        state = {
            "question": "Soleil Bélier",
            "birth_data": {},
            "chart_elements": {},
            "documents": [],
            "metadata": {}
        }

        # Execute retrieve
        result_state = graph._retrieve_references(state)

        # Verify parent chunks returned (longer than child chunks)
        docs = result_state["documents"]
        assert len(docs) > 0, "Should have documents"

        # Parent chunks should be longer than child chunks
        for doc in docs:
            # Parent chunks are typically >50 chars
            content_len = len(doc.page_content)
            assert content_len > 50, f"Should return parent chunks (got {content_len} chars)"

    def test_enriched_query_with_chart_elements(self, setup_astrology_system):
        """Test query enrichment with chart elements

        TDD Test 4: Verify query construction
        """
        graph, retriever, vectorstore, docstore = setup_astrology_system

        # Create state with chart elements
        state = {
            "question": "Analyse mon thème",
            "birth_data": {},
            "chart_elements": {
                "planets": {
                    "Soleil": {"sign": "Bélier", "house": 1},
                    "Lune": {"sign": "Cancer", "house": 4}
                },
                "aspects": [
                    {"planet1": "Soleil", "aspect_type": "carré", "planet2": "Mars"}
                ]
            },
            "documents": [],
            "metadata": {}
        }

        # Execute retrieve
        result_state = graph._retrieve_references(state)

        # Should successfully retrieve with enriched query
        assert len(result_state["documents"]) > 0, "Should handle enriched queries"

    def test_profile_filtering_astrology(self, setup_astrology_system):
        """Test that astrology profile filtering works

        TDD Test 5: Verify profile filtering
        """
        graph, retriever, vectorstore, docstore = setup_astrology_system

        # Add non-astrology chunk
        vectorstore.add_child_chunks(
            ["Legal contract clause"],
            [{"parent_id": "law_001_parent_0", "doc_id": "law_001", "profile": "lawyer", "chunk_index": 0}],
            ["law_child_001"]
        )

        # Create state
        state = {
            "question": "Soleil",
            "birth_data": {},
            "chart_elements": {},
            "documents": [],
            "metadata": {}
        }

        # Execute retrieve
        result_state = graph._retrieve_references(state)

        # All returned documents should be from astrology profile
        for doc in result_state["documents"]:
            assert doc.metadata.get("profile") == "astrology", "Should only return astrology docs"

    def test_quick_query_uses_retriever(self, setup_astrology_system):
        """Test that quick_query method uses SovereignRetriever

        TDD Test 6: Verify quick_query integration
        """
        graph, retriever, vectorstore, docstore = setup_astrology_system

        # Execute quick query
        result = graph.quick_query(
            question="Qu'est-ce que la Lune en Cancer?",
            birth_data={"date": "1990-01-15"},
            chart_elements={}
        )

        # Should return result
        assert "answer" in result, "Should have answer"
        assert "num_documents" in result, "Should have document count"
        assert result["num_documents"] > 0, "Should retrieve documents"

    def test_mode_switching_affects_retrieval(self, setup_astrology_system):
        """Test that changing retriever mode affects graph retrieval

        TDD Test 7: Verify mode switching
        """
        graph, retriever, vectorstore, docstore = setup_astrology_system

        # Test with PARENT_CONTEXT (default)
        retriever.set_mode(RetrievalMode.PARENT_CONTEXT)
        state_parent = {
            "question": "Bélier",
            "birth_data": {},
            "chart_elements": {},
            "documents": [],
            "metadata": {}
        }
        result_parent = graph._retrieve_references(state_parent)
        parent_lengths = [len(d.page_content) for d in result_parent["documents"]]

        # Test with CHILD_ONLY
        retriever.set_mode(RetrievalMode.CHILD_ONLY)
        state_child = {
            "question": "Bélier",
            "birth_data": {},
            "chart_elements": {},
            "documents": [],
            "metadata": {}
        }
        result_child = graph._retrieve_references(state_child)
        child_lengths = [len(d.page_content) for d in result_child["documents"]]

        # Parent chunks should generally be longer
        assert max(parent_lengths) >= max(child_lengths), "Parent mode should return larger chunks"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
