"""Pipeline ingestion complet (ETL: Load → Split → Index)"""
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Pipeline ETL: Load → Split → Index

    Orchestration complète ingestion documents:
    1. Load: DocumentLoader charge PDF/TXT/MD
    2. Split: TextSplitter découpe en chunks
    3. Index: indexe dans ChromaDB

    Performance: Batch ingestion pour exploiter RAM massive (64-128GB)
    """

    def __init__(
        self,
        vectorstore_manager,
        document_loader,
        text_splitter
    ):
        """Initialiser pipeline

        Args:
            vectorstore_manager: Instance VectorStoreManager
            document_loader: Instance DocumentLoader
            text_splitter: Instance TextSplitterManager
        """
        self.vectorstore = vectorstore_manager
        self.loader = document_loader
        self.splitter = text_splitter

        logger.info("✓ IngestionPipeline initialisé")

    def ingest_directory(
        self,
        directory: Path,
        profile: str = "generic",
        batch_size: int = 100,
        recursive: bool = True
    ) -> Dict:
        """Ingestion complète répertoire

        Args:
            directory: Chemin dossier documents
            profile: Profil métier (generic, lawyer, psy, engineer, journalist, astrologer)
            batch_size: Taille batches ingestion (défaut: 100)
            recursive: Scanner sous-dossiers (défaut: True)

        Returns:
            Dict stats ingestion:
                - status: success/error
                - documents_loaded: Nombre pages chargées
                - chunks_created: Nombre chunks indexés
                - profile: Profil utilisé
                - message: Message erreur si status=error

        Note:
            - Batch ingestion pour performance
            - Métadonnées enrichies: source, chunk_index, profile, ingested_at
            - IDs uniques: UUID
        """
        directory = Path(directory)

        logger.info(f"=== INGESTION: {directory} ===")
        logger.info(f"  Profil: {profile}")
        logger.info(f"  Batch size: {batch_size}")
        logger.info(f"  Recursive: {recursive}")

        # === 1. LOAD ===
        logger.info("\n[1/3] Chargement documents...")
        documents = self.loader.load_directory(directory, recursive=recursive)

        if not documents:
            logger.warning("Aucun document trouvé")
            return {
                "status": "error",
                "message": "Aucun document trouvé",
                "documents_loaded": 0,
                "chunks_created": 0,
                "profile": profile
            }

        logger.info(f"✓ {len(documents)} page(s) chargée(s)")

        # === 2. SPLIT ===
        logger.info("\n[2/3] Chunking documents...")
        chunks = self.splitter.split_documents(documents)
        logger.info(f"✓ {len(chunks)} chunks créés")

        # === 3. INDEX (Batch) ===
        logger.info(f"\n[3/3] Indexation ChromaDB (batches de {batch_size})...")

        texts = []
        metadatas = []
        ids = []
        ingested_at = datetime.now().isoformat()

        # Préparer données
        for i, chunk in enumerate(chunks):
            texts.append(chunk.page_content)

            # Enrichir métadonnées
            metadata = chunk.metadata.copy()
            metadata.update({
                "chunk_index": i,
                "profile": profile,
                "ingested_at": ingested_at,
                "chunk_length": len(chunk.page_content)
            })
            metadatas.append(metadata)

            ids.append(str(uuid.uuid4()))

        # Ingestion par batches (exploite RAM massive)
        total_chunks = len(texts)
        for i in range(0, total_chunks, batch_size):
            batch_texts = texts[i:i+batch_size]
            batch_metadatas = metadatas[i:i+batch_size]
            batch_ids = ids[i:i+batch_size]

            self.vectorstore.add_documents(batch_texts, batch_metadatas, batch_ids)

            logger.info(
                f"  Batch {i//batch_size + 1}/{(total_chunks + batch_size - 1)//batch_size}: "
                f"{len(batch_texts)} chunks"
            )

        # Stats finales
        stats = {
            "status": "success",
            "documents_loaded": len(documents),
            "chunks_created": total_chunks,
            "profile": profile,
            "ingested_at": ingested_at
        }

        logger.info(f"\n=== INGESTION TERMINÉE ===")
        logger.info(f"  Documents: {stats['documents_loaded']}")
        logger.info(f"  Chunks: {stats['chunks_created']}")
        logger.info(f"  Profil: {stats['profile']}")

        return stats

    def ingest_file(
        self,
        file_path: Path,
        profile: str = "generic"
    ) -> Dict:
        """Ingestion fichier unique

        Args:
            file_path: Chemin fichier
            profile: Profil métier

        Returns:
            Dict stats ingestion
        """
        file_path = Path(file_path)

        logger.info(f"=== INGESTION FICHIER: {file_path.name} ===")

        # Load
        documents = self.loader.load_document(file_path)

        # Split
        chunks = self.splitter.split_documents(documents)

        # Index
        texts = []
        metadatas = []
        ids = []
        ingested_at = datetime.now().isoformat()

        for i, chunk in enumerate(chunks):
            texts.append(chunk.page_content)
            metadata = chunk.metadata.copy()
            metadata.update({
                "chunk_index": i,
                "profile": profile,
                "ingested_at": ingested_at
            })
            metadatas.append(metadata)
            ids.append(str(uuid.uuid4()))

        self.vectorstore.add_documents(texts, metadatas, ids)

        stats = {
            "status": "success",
            "documents_loaded": len(documents),
            "chunks_created": len(chunks),
            "profile": profile,
            "file": str(file_path)
        }

        logger.info(f"✓ {stats['chunks_created']} chunks indexés")

        return stats


# Test module
if __name__ == "__main__":
    import sys
    from pathlib import Path

    # Ajout chemin parent
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

    logging.basicConfig(level=logging.INFO)
    from src.core.embedding_manager import EmbeddingManager
    from src.core.vectorstore_factory import create_vectorstore_manager
    from src.ingestion.document_loader import DocumentLoader
    from src.ingestion.text_splitter import TextSplitterManager

    print("=== Test IngestionPipeline ===\n")

    # Créer répertoire test avec fichier
    test_dir = Path("test_ingest_dir")
    test_dir.mkdir(exist_ok=True)

    test_file = test_dir / "test.txt"
    test_file.write_text(
        "Artificial intelligence.\n\n" * 50 +
        "Machine learning.\n\n" * 50,
        encoding="utf-8"
    )

    # Initialiser composants
    emb_manager = EmbeddingManager()
    vs_manager = create_vectorstore_manager(emb_manager)
    loader = DocumentLoader()
    splitter = TextSplitterManager(chunk_size=200, chunk_overlap=50)
    pipeline = IngestionPipeline(vs_manager, loader, splitter)

    # Test ingestion
    stats = pipeline.ingest_directory(test_dir, profile="test", batch_size=10)

    print(f"\n=== Stats ===")
    print(f"Status: {stats['status']}")
    print(f"Documents: {stats['documents_loaded']}")
    print(f"Chunks: {stats['chunks_created']}")
    print(f"Profile: {stats['profile']}")

    # Cleanup
    test_file.unlink()
    test_dir.rmdir()

    print("\n=== Test réussi ===")
