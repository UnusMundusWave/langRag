"""Interfaces abstraites pour providers.

Définit les contrats pour les composants interchangeables:
- LLMProvider: Génération de texte (LM Studio, OpenAI, Ollama, etc.)
- VectorStoreProvider: Stockage vectoriel (Qdrant, ChromaDB, Pinecone, etc.)
- EmbeddingProvider: Génération d'embeddings (Sentence-Transformers, OpenAI, etc.)

Usage:
    from src.core.interfaces import LLMProvider, VectorStoreProvider

    class MyCustomLLM(LLMProvider):
        def generate(self, prompt, **kwargs) -> str:
            ...

        def generate_stream(self, prompt, **kwargs) -> Generator[str, None, None]:
            ...
"""
from abc import ABC, abstractmethod
from typing import Generator, List, Dict, Any, Optional, Tuple
from dataclasses import dataclass


# ============================================================================
# Data Classes pour typage fort
# ============================================================================

@dataclass
class SearchResult:
    """Résultat de recherche vectorielle."""
    documents: List[str]
    metadatas: List[Dict[str, Any]]
    distances: List[float]
    ids: List[str]


@dataclass
class GenerationResult:
    """Résultat de génération LLM."""
    text: str
    tokens_used: int
    finish_reason: str
    model: str


# ============================================================================
# Interface LLM Provider
# ============================================================================

class LLMProvider(ABC):
    """Interface abstraite pour providers LLM.

    Implémentations:
    - LMStudioClient: LM Studio local (OpenAI-compatible)
    - OpenAIClient: OpenAI API
    - OllamaClient: Ollama local
    - AnthropicClient: Claude API
    """

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs
    ) -> str:
        """Génération synchrone de texte.

        Args:
            prompt: Prompt utilisateur
            system_prompt: Prompt système optionnel
            temperature: Créativité (0.0 = déterministe, 1.0 = créatif)
            max_tokens: Limite de tokens générés
            **kwargs: Paramètres additionnels spécifiques au provider

        Returns:
            Texte généré
        """
        pass

    @abstractmethod
    def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs
    ) -> Generator[str, None, None]:
        """Génération en streaming token par token.

        Args:
            prompt: Prompt utilisateur
            system_prompt: Prompt système optionnel
            temperature: Créativité
            max_tokens: Limite de tokens
            **kwargs: Paramètres additionnels

        Yields:
            Tokens au fur et à mesure de la génération
        """
        pass

    @abstractmethod
    def test_connection(self) -> bool:
        """Teste la connexion au provider.

        Returns:
            True si la connexion est fonctionnelle
        """
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Nom du modèle actif."""
        pass

    @property
    @abstractmethod
    def context_window(self) -> int:
        """Taille de la fenêtre de contexte en tokens."""
        pass


# ============================================================================
# Interface VectorStore Provider
# ============================================================================

class VectorStoreProvider(ABC):
    """Interface abstraite pour vectorstores.

    Implémentations:
    - QdrantVectorStoreManager: Qdrant (recommandé)
    - ChromaDBVectorStoreManager: ChromaDB (deprecated)
    - PineconeVectorStoreManager: Pinecone cloud
    """

    @abstractmethod
    def add_documents(
        self,
        documents: List[str],
        metadatas: List[Dict[str, Any]],
        ids: List[str],
        embeddings: Optional[List[List[float]]] = None
    ) -> None:
        """Indexe des documents avec leurs embeddings.

        Args:
            documents: Textes des documents
            metadatas: Métadonnées associées
            ids: Identifiants uniques
            embeddings: Vecteurs pré-calculés (optionnel)
        """
        pass

    @abstractmethod
    def search(
        self,
        query_embedding: List[float],
        k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Recherche par similarité vectorielle.

        Args:
            query_embedding: Vecteur de la requête
            k: Nombre de résultats
            filter_dict: Filtres de métadonnées

        Returns:
            Dict au format ChromaDB-compatible:
            {
                "documents": [[doc1, doc2, ...]],
                "metadatas": [[meta1, meta2, ...]],
                "distances": [[dist1, dist2, ...]],
                "ids": [[id1, id2, ...]]
            }
        """
        pass

    @abstractmethod
    def delete(self, ids: List[str]) -> None:
        """Supprime des documents par ID.

        Args:
            ids: Liste des IDs à supprimer
        """
        pass

    @abstractmethod
    def count(self) -> int:
        """Retourne le nombre de documents indexés.

        Returns:
            Nombre de documents
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """Supprime tous les documents (reset complet)."""
        pass


# ============================================================================
# Interface Embedding Provider
# ============================================================================

class EmbeddingProvider(ABC):
    """Interface abstraite pour embeddings.

    Implémentations:
    - EmbeddingManager: Sentence-Transformers local (multilingual-e5-large)
    - OpenAIEmbedding: OpenAI text-embedding-ada-002
    - CohereEmbedding: Cohere embed-multilingual
    """

    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Génère les embeddings pour une liste de documents.

        Args:
            texts: Liste de textes à encoder

        Returns:
            Liste de vecteurs d'embedding
        """
        pass

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """Génère l'embedding pour une requête.

        Note: Certains modèles (e5, bge) utilisent des préfixes différents
        pour les documents et les requêtes.

        Args:
            query: Texte de la requête

        Returns:
            Vecteur d'embedding
        """
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimension des vecteurs d'embedding.

        Returns:
            Nombre de dimensions (ex: 1024 pour e5-large)
        """
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Nom du modèle d'embedding."""
        pass


# ============================================================================
# Interface Retriever
# ============================================================================

class RetrieverProvider(ABC):
    """Interface abstraite pour retrievers.

    Niveau d'abstraction supérieur qui combine embedding + vectorstore.

    Implémentations:
    - SovereignRetriever: Retriever hiérarchique (child → parent → doc)
    - HybridRetriever: Fusion BM25 + vectoriel
    - OptimizedRAGPipeline: Pipeline multi-stratégie
    """

    @abstractmethod
    def retrieve(
        self,
        query: str,
        k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Récupère les documents pertinents.

        Args:
            query: Requête en langage naturel
            k: Nombre de documents à retourner
            filter_dict: Filtres de métadonnées

        Returns:
            Liste de documents avec métadonnées et scores
        """
        pass

    @property
    @abstractmethod
    def supported_filters(self) -> List[str]:
        """Liste des champs de métadonnées filtrables."""
        pass


# ============================================================================
# Interface Document Loader
# ============================================================================

class DocumentLoaderProvider(ABC):
    """Interface abstraite pour chargeurs de documents.

    Implémentations:
    - PDFLoader, EPUBLoader, DOCXLoader, etc.
    """

    @abstractmethod
    def load(self, file_path: str) -> List[Dict[str, Any]]:
        """Charge un document depuis un fichier.

        Args:
            file_path: Chemin vers le fichier

        Returns:
            Liste de pages/sections avec contenu et métadonnées
        """
        pass

    @property
    @abstractmethod
    def supported_extensions(self) -> List[str]:
        """Extensions de fichiers supportées."""
        pass


# ============================================================================
# Test Module
# ============================================================================

if __name__ == "__main__":
    print("=== Test Interfaces Abstraites ===\n")

    # Vérifier que les ABCs ne peuvent pas être instanciées
    try:
        llm = LLMProvider()
        print("ERREUR: LLMProvider ne devrait pas être instanciable")
    except TypeError as e:
        print(f"OK: LLMProvider est bien abstrait: {e}")

    try:
        vs = VectorStoreProvider()
        print("ERREUR: VectorStoreProvider ne devrait pas être instanciable")
    except TypeError as e:
        print(f"OK: VectorStoreProvider est bien abstrait: {e}")

    try:
        emb = EmbeddingProvider()
        print("ERREUR: EmbeddingProvider ne devrait pas être instanciable")
    except TypeError as e:
        print(f"OK: EmbeddingProvider est bien abstrait: {e}")

    print("\n=== Toutes les interfaces sont correctement définies ===")
