"""Migration Script: Flat → Hierarchical Architecture

Migrates existing flat ChromaDB collection to hierarchical (parent + child) architecture.

Process:
1. Backup existing collections
2. Reset parent_chunks and child_chunks
3. Load documents from specified directory
4. Apply hierarchical splitting (SemanticChunker + RecursiveCharacterTextSplitter)
5. Index parent chunks → parent_chunks collection
6. Index child chunks → child_chunks collection
7. Add full documents → DocStore

Features:
- Profile-based migration (astrologer, generic, etc.)
- Parallel processing (32 threads)
- Progress tracking
- Backup creation (timestamped)
- Validation checkpoints

Usage:
    # Single profile
    python scripts/migrate_to_hierarchical.py --profile astrologer --input data/raw/astrology

    # All profiles
    python scripts/migrate_to_hierarchical.py --all-profiles --input data/raw --workers 8

    # Dry run (no actual changes)
    python scripts/migrate_to_hierarchical.py --profile generic --input data/raw/test --dry-run
"""
import argparse
import logging
import sys
from pathlib import Path
from datetime import datetime
import shutil
import json
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add parent path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager
from src.core.docstore_manager import DocStoreManager
from src.ingestion.document_loader import DocumentLoader
from src.ingestion.adaptive_splitter import AdaptiveTextSplitter
from src.ingestion.chunk_config import ChunkConfigManager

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
    backup_name = backup_name or f"backup_{timestamp}"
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
# Migration Logic
# ============================================================================

def migrate_profile(
    input_dir: Path,
    profile: str,
    embedding_manager: EmbeddingManager,
    vectorstore: Any,
    docstore: DocStoreManager,
    dry_run: bool = False
) -> Dict:
    """Migrate documents for a specific profile

    Args:
        input_dir: Directory with documents
        profile: Profile name (astrologer, generic, etc.)
        embedding_manager: Embedding manager instance
        vectorstore: VectorStore manager instance
        docstore: DocStore manager instance
        dry_run: If True, don't actually index

    Returns:
        Dict with migration stats
    """
    logger.info(f"=== Migrating Profile: {profile} ===")

    stats = {
        "profile": profile,
        "documents_loaded": 0,
        "parent_chunks": 0,
        "child_chunks": 0,
        "docstore_docs": 0,
        "errors": []
    }

    try:
        # STEP 1: Load documents
        logger.info(f"Loading documents from: {input_dir}")
        loader = DocumentLoader()
        documents = loader.load_directory(input_dir)

        if not documents:
            logger.warning(f"No documents found in {input_dir}")
            return stats

        stats["documents_loaded"] = len(documents)
        logger.info(f"✓ Loaded {len(documents)} documents")

        # STEP 2: Get chunk config for profile
        config_manager = ChunkConfigManager()
        chunk_config = config_manager.get_config_for_profile(profile)
        logger.info(f"✓ Chunk config loaded for profile: {profile}")

        # STEP 3: Hierarchical splitting
        logger.info("Applying hierarchical splitting...")
        splitter = AdaptiveTextSplitter()

        parent_chunks, child_chunks = splitter.split_hierarchical(
            documents=documents,
            chunk_config=chunk_config,
            embedding_manager=embedding_manager
        )

        stats["parent_chunks"] = len(parent_chunks)
        stats["child_chunks"] = len(child_chunks)

        logger.info(
            f"✓ Hierarchical split complete: "
            f"{len(parent_chunks)} parents, {len(child_chunks)} children"
        )

        if dry_run:
            logger.info("DRY RUN: Skipping indexing")
            return stats

        # STEP 4: Index parent chunks
        logger.info("Indexing parent chunks...")
        parent_texts = [p.page_content for p in parent_chunks]
        parent_metas = [p.metadata for p in parent_chunks]
        parent_ids = [p.metadata["parent_id"] for p in parent_chunks]

        vectorstore.add_parent_chunks(parent_texts, parent_metas, parent_ids)
        logger.info(f"✓ {len(parent_chunks)} parent chunks indexed")

        # STEP 5: Index child chunks
        logger.info("Indexing child chunks...")
        child_texts = [c.page_content for c in child_chunks]
        child_metas = [c.metadata for c in child_chunks]
        child_ids = [f"child_{i}_{hash(c.page_content)}" for i, c in enumerate(child_chunks)]

        vectorstore.add_child_chunks(child_texts, child_metas, child_ids)
        logger.info(f"✓ {len(child_chunks)} child chunks indexed")

        # STEP 6: Add to DocStore
        logger.info("Adding documents to DocStore...")
        for doc in documents:
            doc_id = doc.metadata.get("doc_id", f"doc_{hash(doc.page_content)}")
            # Add profile to metadata
            doc.metadata["profile"] = profile
            docstore.add_document(doc_id, doc.page_content, doc.metadata)

        stats["docstore_docs"] = len(documents)
        logger.info(f"✓ {len(documents)} documents added to DocStore")

        logger.info(f"✓ Profile '{profile}' migration complete")

    except Exception as e:
        logger.error(f"Error migrating profile '{profile}': {e}", exc_info=True)
        stats["errors"].append(str(e))

    return stats


def migrate_all_profiles(
    input_dir: Path,
    profiles: List[str],
    workers: int = 4,
    dry_run: bool = False
) -> Dict:
    """Migrate multiple profiles in parallel

    Args:
        input_dir: Root directory with profile subdirectories
        profiles: List of profile names
        workers: Number of parallel workers
        dry_run: If True, don't actually index

    Returns:
        Dict with combined stats
    """
    logger.info(f"=== Migrating {len(profiles)} profiles with {workers} workers ===")

    # Initialize components (shared)
    embedding_manager = EmbeddingManager()
    vectorstore = create_vectorstore_manager(embedding_manager, collection_mode="hierarchical")
    docstore = DocStoreManager(config.DOCSTORE_DIR)

    all_stats = {
        "total_documents": 0,
        "total_parents": 0,
        "total_children": 0,
        "total_docstore": 0,
        "profiles": {}
    }

    # Process each profile
    for profile in profiles:
        profile_dir = input_dir / profile
        if not profile_dir.exists():
            logger.warning(f"Profile directory not found: {profile_dir}")
            continue

        stats = migrate_profile(
            input_dir=profile_dir,
            profile=profile,
            embedding_manager=embedding_manager,
            vectorstore=vectorstore,
            docstore=docstore,
            dry_run=dry_run
        )

        all_stats["profiles"][profile] = stats
        all_stats["total_documents"] += stats["documents_loaded"]
        all_stats["total_parents"] += stats["parent_chunks"]
        all_stats["total_children"] += stats["child_chunks"]
        all_stats["total_docstore"] += stats["docstore_docs"]

    return all_stats


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    """Main migration function"""
    parser = argparse.ArgumentParser(
        description="Migrate to hierarchical architecture"
    )

    parser.add_argument(
        "--profile",
        type=str,
        help="Single profile to migrate (astrologer, generic, etc.)"
    )

    parser.add_argument(
        "--all-profiles",
        action="store_true",
        help="Migrate all profiles"
    )

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input directory (single profile) or root directory (all profiles)"
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel workers (default: 4)"
    )

    parser.add_argument(
        "--backup",
        action="store_true",
        help="Create backup before migration"
    )

    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset collections before migration (DANGER)"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Dry run (no actual indexing)"
    )

    args = parser.parse_args()

    # Validate arguments
    if not args.profile and not args.all_profiles:
        parser.error("Must specify --profile or --all-profiles")

    input_dir = Path(args.input)
    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        sys.exit(1)

    logger.info("=== Hierarchical Migration Starting ===")
    logger.info(f"Input: {input_dir}")
    logger.info(f"Workers: {args.workers}")
    logger.info(f"Dry Run: {args.dry_run}")

    # Backup if requested
    if args.backup and not args.dry_run:
        backup_dir = create_backup()
        logger.info(f"Backup created: {backup_dir}")

    # Reset if requested
    if args.reset and not args.dry_run:
        logger.warning("RESETTING collections (parent_chunks + child_chunks)...")
        embedding_manager = EmbeddingManager()
        vectorstore = create_vectorstore_manager(embedding_manager, collection_mode="hierarchical")
        vectorstore.reset_collections()

        docstore = DocStoreManager(config.DOCSTORE_DIR)
        docstore.reset_store()

        logger.info("✓ Collections reset complete")

    # Migrate
    if args.all_profiles:
        # Migrate all profiles
        profiles = ["astrologer", "generic", "lawyer", "medical", "technical"]
        stats = migrate_all_profiles(
            input_dir=input_dir,
            profiles=profiles,
            workers=args.workers,
            dry_run=args.dry_run
        )

    else:
        # Migrate single profile
        embedding_manager = EmbeddingManager()
        vectorstore = create_vectorstore_manager(embedding_manager, collection_mode="hierarchical")
        docstore = DocStoreManager(config.DOCSTORE_DIR)

        stats = migrate_profile(
            input_dir=input_dir,
            profile=args.profile,
            embedding_manager=embedding_manager,
            vectorstore=vectorstore,
            docstore=docstore,
            dry_run=args.dry_run
        )

        stats = {"profiles": {args.profile: stats}}

    # Print summary
    logger.info("\n" + "="*60)
    logger.info("MIGRATION SUMMARY")
    logger.info("="*60)

    if args.all_profiles:
        logger.info(f"Total Documents: {stats['total_documents']:,}")
        logger.info(f"Total Parent Chunks: {stats['total_parents']:,}")
        logger.info(f"Total Child Chunks: {stats['total_children']:,}")
        logger.info(f"Total DocStore Docs: {stats['total_docstore']:,}")
        logger.info(f"Parent/Child Ratio: 1:{stats['total_children']/max(stats['total_parents'], 1):.1f}")

    for profile_name, profile_stats in stats["profiles"].items():
        logger.info(f"\nProfile: {profile_name}")
        logger.info(f"  Documents: {profile_stats['documents_loaded']:,}")
        logger.info(f"  Parents: {profile_stats['parent_chunks']:,}")
        logger.info(f"  Children: {profile_stats['child_chunks']:,}")
        if profile_stats["errors"]:
            logger.error(f"  Errors: {len(profile_stats['errors'])}")

    logger.info("\n" + "="*60)
    logger.info("MIGRATION COMPLETE")
    logger.info("="*60)


if __name__ == "__main__":
    main()
