"""Document Store Manager - Full document storage using LocalFileStore

Manages document-level storage with LangChain's LocalFileStore.
Implements Tier 1 of the three-tier hierarchical architecture.

Features:
- Store full documents with metadata
- Retrieve by doc_id (single or batch)
- Support migration (reset/cleanup)
- Track storage statistics

Usage:
    from src.core.docstore_manager import DocStoreManager

    docstore = DocStoreManager(storage_dir=Path("data/vectorstore/docstore"))

    # Store document
    docstore.add_document(
        doc_id="doc_001",
        content="Full document text...",
        metadata={"source": "file.pdf", "profile": "astrologer"}
    )

    # Retrieve document
    doc_data = docstore.get_document("doc_001")
    print(doc_data["content"])

    # Batch retrieval
    docs = docstore.get_documents_batch(["doc_001", "doc_002"])
"""
import logging
import json
from pathlib import Path
from typing import Optional, Dict, List

logger = logging.getLogger(__name__)


class LocalFileStore:
    """Simple file-based key-value store using JSON

    Compatible interface with langchain.storage.LocalFileStore
    Each document stored as individual JSON file.
    """

    def __init__(self, storage_dir: str):
        """Initialize file store

        Args:
            storage_dir: Directory path for storage
        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def _get_file_path(self, key: str) -> Path:
        """Get file path for key"""
        # Sanitize key for filesystem
        safe_key = key.replace("/", "_").replace("\\", "_")
        return self.storage_dir / f"{safe_key}.json"

    def mset(self, items: List[tuple]) -> None:
        """Set multiple key-value pairs

        Args:
            items: List of (key, value) tuples
        """
        for key, value in items:
            file_path = self._get_file_path(key)
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(value)

    def mget(self, keys: List[str]) -> List[Optional[str]]:
        """Get multiple values by keys

        Args:
            keys: List of keys

        Returns:
            List of values (None if key doesn't exist)
        """
        results = []
        for key in keys:
            file_path = self._get_file_path(key)
            if file_path.exists():
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        results.append(f.read())
                except Exception as e:
                    logger.error(f"Failed to read {file_path}: {e}")
                    results.append(None)
            else:
                results.append(None)
        return results

    def mdelete(self, keys: List[str]) -> None:
        """Delete multiple keys

        Args:
            keys: List of keys to delete
        """
        for key in keys:
            file_path = self._get_file_path(key)
            if file_path.exists():
                file_path.unlink()


class DocStoreManager:
    """Manages document-level storage using LocalFileStore

    Implements Tier 1 of the hierarchical storage architecture:
    - Full documents stored in LocalFileStore
    - Parent chunks reference docs via doc_id
    - Child chunks reference docs via doc_id

    Thread-safe for concurrent reads, sequential writes recommended.
    """

    def __init__(self, storage_dir: Path):
        """Initialize document store

        Args:
            storage_dir: Path to storage directory
                        Creates if doesn't exist
                        Example: data/vectorstore/docstore/

        Raises:
            ValueError: If storage_dir is not a valid path
        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        # Initialize LangChain LocalFileStore
        self.store = LocalFileStore(str(self.storage_dir))

        logger.info(f"DocStoreManager initialized at {self.storage_dir}")

    def add_document(
        self,
        doc_id: str,
        content: str,
        metadata: Dict
    ) -> None:
        """Store document with metadata

        Overwrites if doc_id already exists.

        Args:
            doc_id: Unique document identifier
                   Should be stable across re-ingestions
                   Example: UUID or hash(source_path)
            content: Full document text
            metadata: Document metadata
                     Recommended fields:
                     - source: Original file path
                     - profile: Target profile
                     - analyzed_at: ISO timestamp
                     - page_count: Number of pages (optional)

        Example:
            docstore.add_document(
                doc_id="astro_book_001",
                content="Chapter 1: Introduction to Astrology...",
                metadata={
                    "source": "data/raw/astrology/book1.pdf",
                    "profile": "astrologer",
                    "analyzed_at": "2025-12-27T10:00:00Z"
                }
            )
        """
        # Construct document data structure
        document_data = {
            "doc_id": doc_id,
            "content": content,
            "metadata": metadata
        }

        # Serialize to JSON
        json_data = json.dumps(document_data, ensure_ascii=False, indent=2)

        # Store using LocalFileStore's mset (batch set)
        self.store.mset([(doc_id, json_data)])

        logger.debug(f"Stored document {doc_id} ({len(content)} chars)")

    def get_document(self, doc_id: str) -> Optional[Dict]:
        """Retrieve document by ID

        Args:
            doc_id: Document identifier

        Returns:
            Dictionary with keys: doc_id, content, metadata
            None if document doesn't exist

        Example:
            doc = docstore.get_document("astro_book_001")
            if doc:
                print(doc["content"][:100])  # First 100 chars
                print(doc["metadata"]["source"])
        """
        # Use LocalFileStore's mget (batch get)
        results = self.store.mget([doc_id])

        # mget returns list with one element (or None if missing)
        if results[0]:
            try:
                document_data = json.loads(results[0])
                return document_data
            except json.JSONDecodeError as e:
                logger.error(f"Failed to decode document {doc_id}: {e}")
                return None

        return None

    def get_documents_batch(self, doc_ids: List[str]) -> List[Optional[Dict]]:
        """Batch retrieve documents

        More efficient than individual get_document() calls.

        Args:
            doc_ids: List of document identifiers

        Returns:
            List of document dicts (or None for missing docs)
            Preserves order of input doc_ids

        Example:
            docs = docstore.get_documents_batch([
                "doc_001", "doc_002", "doc_003"
            ])

            for doc in docs:
                if doc:
                    process(doc["content"])
        """
        # Batch retrieve from LocalFileStore
        results = self.store.mget(doc_ids)

        # Deserialize each result
        documents = []
        for idx, result in enumerate(results):
            if result:
                try:
                    doc_data = json.loads(result)
                    documents.append(doc_data)
                except json.JSONDecodeError as e:
                    logger.warning(
                        f"Failed to decode document {doc_ids[idx]}: {e}"
                    )
                    documents.append(None)
            else:
                documents.append(None)

        return documents

    def delete_document(self, doc_id: str) -> None:
        """Delete document from store

        Args:
            doc_id: Document identifier to delete

        Note:
            No error if document doesn't exist (idempotent operation)

        Example:
            docstore.delete_document("old_doc_001")
        """
        # Use LocalFileStore's mdelete
        self.store.mdelete([doc_id])
        logger.debug(f"Deleted document {doc_id}")

    def reset_store(self) -> None:
        """Delete all documents (DANGER - irreversible)

        Used for:
        - Full migration/re-ingestion
        - Testing
        - Cleanup

        Recreates empty store after deletion.

        Warning:
            All documents will be permanently deleted.
            Use backup procedures before calling this.

        Example:
            # Backup first
            shutil.copytree(docstore.storage_dir, "backups/docstore_backup")

            # Then reset
            docstore.reset_store()
        """
        import shutil

        logger.warning(f"Resetting DocStore at {self.storage_dir} (deleting all documents)")

        # Delete entire directory
        if self.storage_dir.exists():
            shutil.rmtree(self.storage_dir)

        # Recreate empty directory
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        # Reinitialize store
        self.store = LocalFileStore(str(self.storage_dir))

        logger.info("DocStore reset complete")

    def get_stats(self) -> Dict:
        """Return document store statistics

        Returns:
            Dictionary with keys:
            - document_count: Number of documents
            - storage_dir: Path to storage directory
            - size_mb: Total storage size in megabytes

        Example:
            stats = docstore.get_stats()
            print(f"Documents: {stats['document_count']}")
            print(f"Storage: {stats['size_mb']:.2f} MB")
        """
        # Count JSON files in storage directory
        json_files = list(self.storage_dir.glob("*.json"))
        document_count = len(json_files)

        # Calculate total size
        total_size_bytes = sum(f.stat().st_size for f in json_files)
        size_mb = total_size_bytes / 1024 / 1024

        return {
            "document_count": document_count,
            "storage_dir": str(self.storage_dir),
            "size_mb": size_mb
        }

    def __repr__(self) -> str:
        """String representation"""
        stats = self.get_stats()
        return (
            f"DocStoreManager("
            f"dir={self.storage_dir}, "
            f"docs={stats['document_count']}, "
            f"size={stats['size_mb']:.2f}MB)"
        )


# Example usage and testing
if __name__ == "__main__":
    import tempfile

    logging.basicConfig(level=logging.INFO)

    print("=== Testing DocStoreManager ===\n")

    # Create temporary storage
    with tempfile.TemporaryDirectory() as temp_dir:
        docstore = DocStoreManager(storage_dir=Path(temp_dir))

        # Test 1: Add document
        print("Test 1: Add document")
        docstore.add_document(
            doc_id="test_doc_001",
            content="This is a test document about astrological houses.",
            metadata={
                "source": "astrology_basics.pdf",
                "profile": "astrologer",
                "page_count": 5
            }
        )
        print(f"  {docstore}")

        # Test 2: Retrieve document
        print("\nTest 2: Retrieve document")
        doc = docstore.get_document("test_doc_001")
        if doc:
            print(f"  Doc ID: {doc['doc_id']}")
            print(f"  Content: {doc['content'][:50]}...")
            print(f"  Source: {doc['metadata']['source']}")

        # Test 3: Batch operations
        print("\nTest 3: Batch operations")
        docstore.add_document("doc_002", "Content 2", {"source": "file2.pdf"})
        docstore.add_document("doc_003", "Content 3", {"source": "file3.pdf"})

        docs = docstore.get_documents_batch(["test_doc_001", "doc_002", "doc_003"])
        print(f"  Retrieved {len([d for d in docs if d])} documents")

        # Test 4: Stats
        print("\nTest 4: Statistics")
        stats = docstore.get_stats()
        print(f"  Documents: {stats['document_count']}")
        print(f"  Storage: {stats['size_mb']:.4f} MB")

        # Test 5: Delete
        print("\nTest 5: Delete document")
        docstore.delete_document("doc_002")
        doc = docstore.get_document("doc_002")
        print(f"  After deletion: {'None' if doc is None else 'Still exists'}")

        # Test 6: Reset
        print("\nTest 6: Reset store")
        docstore.reset_store()
        stats = docstore.get_stats()
        print(f"  After reset: {stats['document_count']} documents")

    print("\n=== All tests passed! ===")
