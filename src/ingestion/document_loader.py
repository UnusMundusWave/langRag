"""Chargement multi-format documents"""
from pathlib import Path
from typing import List
from langchain.schema import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    UnstructuredEPubLoader
)
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)


class DocumentLoader:
    """Loader multi-format avec LangChain

    Formats supportés:
    - PDF (.pdf) → PyPDFLoader
    - EPUB (.epub) → UnstructuredEPubLoader
    - Texte (.txt) → TextLoader (UTF-8)
    - Markdown (.md) → UnstructuredMarkdownLoader

    Référence: https://python.langchain.com/docs/modules/data_connection/document_loaders/
    """

    LOADERS = {
        ".pdf": PyPDFLoader,
        ".epub": UnstructuredEPubLoader,
        ".txt": TextLoader,
        ".md": UnstructuredMarkdownLoader,
    }

    def load_document(self, file_path: Path) -> List[Document]:
        """Charger document selon extension

        Args:
            file_path: Chemin fichier (Path ou str)

        Returns:
            Liste LangChain Documents (1 doc = 1 page généralement)

        Raises:
            ValueError: Si format non supporté
            FileNotFoundError: Si fichier introuvable
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Fichier introuvable: {file_path}")

        suffix = file_path.suffix.lower()
        loader_class = self.LOADERS.get(suffix)

        if not loader_class:
            raise ValueError(
                f"Format non supporté: {suffix}\n"
                f"Formats supportés: {list(self.LOADERS.keys())}"
            )

        logger.info(f"Chargement {file_path.name} ({suffix})...")

        # Gestion spéciale TXT pour encoding UTF-8 (critique Windows)
        if suffix == ".txt":
            loader = loader_class(str(file_path), encoding="utf-8")
        else:
            loader = loader_class(str(file_path))

        # Charger documents
        documents = loader.load()

        logger.info(f"✓ {len(documents)} page(s) chargée(s)")

        return documents

    def load_directory(self, directory: Path, recursive: bool = True) -> List[Document]:
        """Charger tous fichiers supportés d'un répertoire en parallèle"""
        directory = Path(directory)

        if not directory.exists():
            raise FileNotFoundError(f"Répertoire introuvable: {directory}")

        logger.info(f"Scan répertoire: {directory} (recursive={recursive}) avec 32 threads...")

        pattern = "**/*" if recursive else "*"
        files_to_load = [
            f for f in directory.glob(pattern) 
            if f.is_file() and f.suffix.lower() in self.LOADERS
        ]

        all_docs = []
        
        with ThreadPoolExecutor(max_workers=32) as executor:
            futures = {executor.submit(self.load_document, f): f for f in files_to_load}
            
            for future in as_completed(futures):
                f = futures[future]
                try:
                    docs = future.result()
                    all_docs.extend(docs)
                except Exception as e:
                    logger.error(f"Erreur chargement {f.name}: {e}")

        logger.info(f"✓ Total: {len(all_docs)} page(s) depuis {len(files_to_load)} fichier(s)")

        return all_docs

    def get_supported_formats(self) -> List[str]:
        """Liste formats supportés

        Returns:
            Liste extensions (ex: ['.pdf', '.txt', '.md'])
        """
        return list(self.LOADERS.keys())


# Test module
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=== Test DocumentLoader ===\n")

    loader = DocumentLoader()

    # Formats supportés
    print(f"Formats supportés: {loader.get_supported_formats()}\n")

    # Créer fichier test
    test_file = Path("test_document.txt")
    test_file.write_text("Ceci est un document test.\nAvec plusieurs lignes.", encoding="utf-8")

    # Test chargement fichier
    docs = loader.load_document(test_file)
    print(f"✓ Document chargé: {len(docs)} page(s)")
    print(f"  Contenu: {docs[0].page_content[:50]}...")

    # Cleanup
    test_file.unlink()

    print("\n=== Test réussi ===")
