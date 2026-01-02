"""Module analytics pour statistiques RAG avancées

Fournit des outils d'analyse approfondie pour le système RAG :
- Distribution statistique des chunks (tailles, types)
- Tracking utilisation des chunks dans les prompts
- Métriques de performance et coverage
- Visualisations interactives
- Export données pour recherche externe
"""

from .rag_analytics import (
    ChunkDistributionAnalyzer,
    UsageTracker,
    VectorspaceAnalyzer
)

__all__ = [
    "ChunkDistributionAnalyzer",
    "UsageTracker",
    "VectorspaceAnalyzer"
]
