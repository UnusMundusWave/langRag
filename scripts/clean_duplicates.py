"""Clean Duplicate Documents Script

This script removes duplicate documents from the database based on source file path.
Keeps only the first occurrence of each unique source file.

Process:
1. Scan all documents in DocStore
2. Group by metadata["source"] (file path)
3. For each group with duplicates:
   - Keep the first document (oldest/first doc_id alphabetically)
   - Delete all other duplicates (from DocStore + ChromaDB chunks)
4. Report statistics

Usage:
    # Dry run (preview what would be deleted)
    python scripts/clean_duplicates.py --dry-run

    # Clean duplicates with backup
    python scripts/clean_duplicates.py --backup

    # Clean duplicates without backup (faster)
    python scripts/clean_duplicates.py

    # Clean only specific profile
    python scripts/clean_duplicates.py --profile astrology --backup
"""
import argparse
import logging
import sys
from pathlib import Path
from datetime import datetime
import shutil
import json
from typing import List, Dict, Tuple, Any
from collections import defaultdict

# Add parent path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.vectorstore_factory import create_vectorstore_manager
from src.core.docstore_manager import DocStoreManager
from src.core.embedding_manager import EmbeddingManager

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# Backup Utilities
# ============================================================================

def create_backup(backup_name: str = None) -> Path:
    """Create timestamped backup of ChromaDB and DocStore

    Args:
        backup_name: Optional custom backup name

    Returns:
        Path to backup directory
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_name = backup_name or f"clean_duplicates_{timestamp}"
    backup_dir = config.DATA_DIR / "backups" / backup_name

    logger.info(f"Creating backup: {backup_dir}")

    # Backup ChromaDB
    if config.CHROMA_PERSIST_DIR.exists():
        chroma_backup = backup_dir / "chroma_db"
        chroma_backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(config.CHROMA_PERSIST_DIR, chroma_backup)
        logger.info(f"✓ ChromaDB backed up: {chroma_backup}")

    # Backup DocStore
    if config.DOCSTORE_DIR.exists():
        docstore_backup = backup_dir / "docstore"
        docstore_backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(config.DOCSTORE_DIR, docstore_backup)
        logger.info(f"✓ DocStore backed up: {docstore_backup}")

    # Save backup metadata
    metadata = {
        "timestamp": timestamp,
        "chroma_dir": str(config.CHROMA_PERSIST_DIR),
        "docstore_dir": str(config.DOCSTORE_DIR),
        "backup_name": backup_name
    }

    metadata_file = backup_dir / "backup_metadata.json"
    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"✓ Backup complete: {backup_dir}")

    return backup_dir


# ============================================================================
# Duplicate Detection
# ============================================================================

def find_duplicates(
    docstore: DocStoreManager,
    profile_filter: str = None
) -> Dict[str, List[Dict]]:
    """Find duplicate documents in DocStore

    Args:
        docstore: DocStore manager instance
        profile_filter: Optional profile to filter by

    Returns:
        Dict mapping source paths to list of document info dicts
        Only includes sources with 2+ documents (duplicates)
    """
    logger.info("Scanning DocStore for duplicates...")

    # Scan all documents
    json_files = list(docstore.storage_dir.glob("*.json"))
    logger.info(f"Found {len(json_files)} total documents in DocStore")

    # Group by source
    docs_by_source = defaultdict(list)

    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                doc_data = json.load(f)

            profile = doc_data.get('metadata', {}).get('profile', 'unknown')
            source = doc_data.get('metadata', {}).get('source', 'unknown')
            doc_id = doc_data.get('doc_id', 'unknown')

            # Filter by profile if specified
            if profile_filter and profile != profile_filter:
                continue

            docs_by_source[source].append({
                'doc_id': doc_id,
                'profile': profile,
                'source': source,
                'json_file': json_file
            })

        except Exception as e:
            logger.error(f"Error reading {json_file}: {e}")

    # Filter to only duplicates (2+ documents with same source)
    duplicates = {
        source: docs
        for source, docs in docs_by_source.items()
        if len(docs) > 1
    }

    logger.info(f"Found {len(duplicates)} sources with duplicates")
    logger.info(f"Total duplicate documents: {sum(len(docs) for docs in duplicates.values())}")

    return duplicates


# ============================================================================
# Cleanup Logic
# ============================================================================

def clean_duplicates(
    vectorstore: Any,
    docstore: DocStoreManager,
    duplicates: Dict[str, List[Dict]],
    dry_run: bool = False
) -> Tuple[int, int, int]:
    """Clean duplicate documents

    Args:
        vectorstore: VectorStore manager
        docstore: DocStore manager
        duplicates: Dict from find_duplicates()
        dry_run: If True, don't actually delete

    Returns:
        Tuple of (documents_deleted, parent_chunks_deleted, child_chunks_deleted)
    """
    docs_deleted = 0
    parents_deleted = 0
    children_deleted = 0

    for source, docs in duplicates.items():
        # Sort docs by doc_id (alphabetically) - keep first
        docs_sorted = sorted(docs, key=lambda d: d['doc_id'])

        keep_doc = docs_sorted[0]
        delete_docs = docs_sorted[1:]

        logger.info(f"\nSource: {Path(source).name}")
        logger.info(f"  Total copies: {len(docs)}")
        logger.info(f"  Keeping: {keep_doc['doc_id']}")
        logger.info(f"  Deleting: {len(delete_docs)} duplicates")

        if dry_run:
            logger.info(f"  DRY RUN - Would delete:")
            for doc in delete_docs:
                logger.info(f"    - {doc['doc_id']}")
            docs_deleted += len(delete_docs)
            continue

        # Delete each duplicate
        for doc in delete_docs:
            doc_id = doc['doc_id']
            profile = doc['profile']

            try:
                # Delete parent chunks
                parent_results = vectorstore.parent_collection.get(
                    where={"doc_id": doc_id},
                    include=[]
                )
                if parent_results['ids']:
                    vectorstore.parent_collection.delete(ids=parent_results['ids'])
                    parents_deleted += len(parent_results['ids'])
                    logger.debug(f"    Deleted {len(parent_results['ids'])} parent chunks")

                # Delete child chunks
                child_results = vectorstore.child_collection.get(
                    where={"doc_id": doc_id},
                    include=[]
                )
                if child_results['ids']:
                    vectorstore.child_collection.delete(ids=child_results['ids'])
                    children_deleted += len(child_results['ids'])
                    logger.debug(f"    Deleted {len(child_results['ids'])} child chunks")

                # Delete from DocStore
                docstore.delete_document(doc_id)
                docs_deleted += 1
                logger.info(f"    ✓ Deleted {doc_id}")

            except Exception as e:
                logger.error(f"    ✗ Failed to delete {doc_id}: {e}")

    return docs_deleted, parents_deleted, children_deleted


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    """Main cleanup function"""
    parser = argparse.ArgumentParser(
        description="Clean duplicate documents from database"
    )

    parser.add_argument(
        "--profile",
        type=str,
        help="Filter by profile (if not specified, cleans all profiles)"
    )

    parser.add_argument(
        "--backup",
        action="store_true",
        help="Create backup before cleaning (RECOMMENDED)"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Dry run (preview what would be deleted)"
    )

    args = parser.parse_args()

    logger.info("=== Duplicate Cleanup Starting ===")
    logger.info(f"Profile Filter: {args.profile or 'None (all profiles)'}")
    logger.info(f"Dry Run: {args.dry_run}")

    # Initialize managers
    embedding_manager = EmbeddingManager()
    vectorstore = create_vectorstore_manager(embedding_manager, collection_mode="hierarchical")
    docstore = DocStoreManager(config.DOCSTORE_DIR)

    # Backup if requested
    if args.backup and not args.dry_run:
        backup_dir = create_backup()
        logger.info(f"Backup created: {backup_dir}")

    # Find duplicates
    duplicates = find_duplicates(docstore, args.profile)

    if not duplicates:
        logger.info("\n✅ No duplicates found! Database is clean.")
        return

    # Show preview
    logger.info("\n" + "="*60)
    logger.info("DUPLICATE SUMMARY")
    logger.info("="*60)

    for source, docs in list(duplicates.items())[:10]:  # Show first 10
        logger.info(f"\n{Path(source).name}")
        logger.info(f"  Copies: {len(docs)}")
        for doc in docs:
            logger.info(f"    - {doc['doc_id']}")

    if len(duplicates) > 10:
        logger.info(f"\n... and {len(duplicates) - 10} more sources with duplicates")

    # Calculate totals
    total_docs = sum(len(docs) for docs in duplicates.values())
    total_to_delete = sum(len(docs) - 1 for docs in duplicates.values())

    logger.info("\n" + "="*60)
    logger.info(f"Total duplicate documents: {total_docs}")
    logger.info(f"Will keep: {len(duplicates)} (one per unique source)")
    logger.info(f"Will delete: {total_to_delete}")
    logger.info("="*60)

    # Confirm if not dry run
    if not args.dry_run:
        response = input("\nProceed with cleanup? (yes/no): ")
        if response.lower() not in ['yes', 'y']:
            logger.info("Cleanup cancelled by user")
            return

    # Clean duplicates
    logger.info("\n🧹 Cleaning duplicates...")
    docs_deleted, parents_deleted, children_deleted = clean_duplicates(
        vectorstore=vectorstore,
        docstore=docstore,
        duplicates=duplicates,
        dry_run=args.dry_run
    )

    # Print summary
    logger.info("\n" + "="*60)
    logger.info("CLEANUP SUMMARY")
    logger.info("="*60)
    logger.info(f"Documents Deleted: {docs_deleted:,}")
    logger.info(f"Parent Chunks Deleted: {parents_deleted:,}")
    logger.info(f"Child Chunks Deleted: {children_deleted:,}")
    logger.info(f"Total Chunks Deleted: {parents_deleted + children_deleted:,}")

    if args.dry_run:
        logger.info("\nDRY RUN - No actual changes were made")
        logger.info("Run without --dry-run to perform cleanup")
    else:
        logger.info("\n✅ Cleanup complete!")
        if args.backup:
            logger.info(f"💾 Backup available at: {backup_dir}")

    logger.info("="*60)


if __name__ == "__main__":
    main()
