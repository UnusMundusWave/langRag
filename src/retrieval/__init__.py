"""Module retrieval optimisé - OptimizedRAG

Composants:
- IntentRouter: Classifier queries et router vers stratégie optimale
- MultiQueryGenerator: Générer reformulations de queries
- HybridRetriever: BM25 + Vector fusion
- CrossEncoderReranker: Reranking final avec CrossEncoder
- OptimizedRAGPipeline: Orchestration complète du pipeline
"""

from .intent_router import IntentRouter, IntentAnalysis
from .multi_query import MultiQueryGenerator
from .hybrid_retriever import HybridRetriever
from .reranker import CrossEncoderReranker
from .optimized_rag import OptimizedRAGPipeline

__all__ = [
    "IntentRouter",
    "IntentAnalysis",
    "MultiQueryGenerator",
    "HybridRetriever",
    "CrossEncoderReranker",
    "OptimizedRAGPipeline",
]
