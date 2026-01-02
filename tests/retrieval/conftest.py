"""Pytest fixtures pour tests retrieval OptimizedRAG

Mocks pour LLM, vectorstore, retrievers, etc.
"""

import pytest
from unittest.mock import Mock, MagicMock


@pytest.fixture
def mock_llm():
    """Mock LLM client (LMStudioClient)

    Usage:
        def test_something(mock_llm):
            mock_llm.generate.return_value = "response"
            # Test code...
    """
    llm = Mock()
    llm.generate = Mock()
    return llm


@pytest.fixture
def mock_vectorstore():
    """Mock vectorstore manager (ChromaDB/Qdrant)"""
    vectorstore = Mock()
    vectorstore.search_children = Mock()
    vectorstore.get_all_chunks = Mock()
    vectorstore.child_collection = Mock()
    return vectorstore


@pytest.fixture
def mock_sovereign_retriever():
    """Mock SovereignRetriever"""
    retriever = Mock()
    retriever.retrieve = Mock()
    return retriever


@pytest.fixture
def mock_cross_encoder():
    """Mock CrossEncoder model"""
    model = Mock()
    model.predict = Mock()
    return model


@pytest.fixture
def sample_chunks():
    """Sample chunks pour tests"""
    return [
        {
            "content": "Saturne en maison 10 signifie responsabilité professionnelle...",
            "metadata": {
                "child_id": "chunk_001",
                "parent_id": "parent_001",
                "doc_id": "doc_astro_001",
                "profile": "astrology"
            },
            "score": 0.92
        },
        {
            "content": "Mars en Bélier apporte énergie et dynamisme...",
            "metadata": {
                "child_id": "chunk_002",
                "parent_id": "parent_001",
                "doc_id": "doc_astro_001",
                "profile": "astrology"
            },
            "score": 0.87
        },
        {
            "content": "La Lune en Cancer indique sensibilité émotionnelle...",
            "metadata": {
                "child_id": "chunk_003",
                "parent_id": "parent_002",
                "doc_id": "doc_astro_002",
                "profile": "astrology"
            },
            "score": 0.75
        }
    ]
