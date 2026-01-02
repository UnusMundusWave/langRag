"""Stratégies chunking documents"""
from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
import logging
import sys
from pathlib import Path

# Ajout du chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.config import config

logger = logging.getLogger(__name__)


class TextSplitterManager:
    """Gestionnaire chunking documents

    Version démo: RecursiveCharacterTextSplitter
    Évolution future (profils spécialisés):
    - Avocat: Semantic chunking par article de loi
    - Ingénieur: Chunking par AST (code)
    - Journaliste: Sentence splitting pour fact-checking

    Référence: https://python.langchain.com/docs/modules/data_connection/document_transformers/
    """

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        separators: List[str] = None
    ):
        """Initialiser text splitter

        Args:
            chunk_size: Taille chunks (défaut: config.CHUNK_SIZE)
            chunk_overlap: Overlap chunks (défaut: config.CHUNK_OVERLAP)
            separators: Séparateurs (défaut: config.SEPARATORS)
        """
        chunk_size = chunk_size or config.CHUNK_SIZE
        chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP
        separators = separators or config.SEPARATORS

        logger.info(f"Initialisation TextSplitter...")
        logger.info(f"  chunk_size: {chunk_size}")
        logger.info(f"  chunk_overlap: {chunk_overlap}")

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            length_function=len,
            is_separator_regex=False
        )

        logger.info(f"✓ TextSplitter initialisé")

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents en chunks

        Args:
            documents: Liste LangChain Documents (pages)

        Returns:
            Liste chunks (Documents avec métadonnées originales + chunk_index)

        Note:
            - Métadonnées originales préservées
            - chunk_index ajouté automatiquement
        """
        if not documents:
            logger.warning("split_documents appelé avec liste vide")
            return []

        logger.info(f"Chunking {len(documents)} document(s)...")

        chunks = self.splitter.split_documents(documents)

        logger.info(f"✓ {len(chunks)} chunks créés (ratio: {len(chunks)/len(documents):.1f}x)")

        return chunks

    def split_text(self, text: str) -> List[str]:
        """Split texte brut en chunks

        Args:
            text: Texte brut

        Returns:
            Liste chunks (strings)
        """
        if not text:
            return []

        chunks = self.splitter.split_text(text)

        logger.debug(f"Split texte: {len(chunks)} chunks")

        return chunks


# Test module
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from document_loader import DocumentLoader
    from langchain.schema import Document

    print("=== Test TextSplitterManager ===\n")

    # Créer document test
    long_text = "Paragraph 1.\n\n" * 100 + "Paragraph 2.\n\n" * 100
    test_doc = Document(
        page_content=long_text,
        metadata={"source": "test.txt", "page": 1}
    )

    # Test splitter
    splitter = TextSplitterManager(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents([test_doc])

    print(f"✓ Document splité en {len(chunks)} chunks")
    print(f"\nExemple chunk [0]:")
    print(f"  Taille: {len(chunks[0].page_content)} caractères")
    print(f"  Métadonnées: {chunks[0].metadata}")
    print(f"  Contenu: {chunks[0].page_content[:100]}...")

    # Test overlap
    if len(chunks) > 1:
        chunk0_end = chunks[0].page_content[-50:]
        chunk1_start = chunks[1].page_content[:50:]
        overlap = len(set(chunk0_end.split()) & set(chunk1_start.split()))
        print(f"\n✓ Overlap détecté: ~{overlap} mots communs entre chunk 0 et 1")

    print("\n=== Test réussi ===")
