"""Cleanup Script: Remove Small Chunks from Qdrant

Removes chunks smaller than MIN_CHUNK_TOKENS from both collections.

Usage:
    # Dry run (preview only)
    python scripts/cleanup_small_chunks.py --dry-run

    # Execute cleanup
    python scripts/cleanup_small_chunks.py

    # Custom threshold
    python scripts/cleanup_small_chunks.py --min-tokens 75
"""
import argparse
import logging
import sys
from pathlib import Path
from typing import List, Set
from tqdm import tqdm

# Add parent path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from qdrant_client import QdrantClient
from qdrant_client.models import PointIdsList

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def estimate_tokens(text: str) -> int:
    """Estimate token count (rough: 4 chars ~ 1 token)"""
    return len(text) // 4


def find_small_chunks(
    client: QdrantClient,
    collection: str,
    min_tokens: int
) -> List[str]:
    """Find all chunk IDs smaller than min_tokens

    Args:
        client: Qdrant client
        collection: Collection name
        min_tokens: Minimum token threshold

    Returns:
        List of point IDs to delete
    """
    small_ids = []
    offset = None
    total_scanned = 0

    logger.info(f"Scanning {collection} for chunks < {min_tokens} tokens...")

    while True:
        results, offset = client.scroll(
            collection_name=collection,
            limit=1000,
            offset=offset,
            with_payload=["text"],
            with_vectors=False
        )

        if not results:
            break

        for point in results:
            total_scanned += 1
            text = point.payload.get("text", "")
            tokens = estimate_tokens(text)

            if tokens < min_tokens:
                small_ids.append(point.id)

        if offset is None:
            break

    logger.info(f"Scanned {total_scanned:,} chunks, found {len(small_ids):,} small chunks")
    return small_ids


def delete_chunks(
    client: QdrantClient,
    collection: str,
    chunk_ids: List[str],
    batch_size: int = 500,
    dry_run: bool = False
) -> int:
    """Delete chunks by ID

    Args:
        client: Qdrant client
        collection: Collection name
        chunk_ids: List of point IDs to delete
        batch_size: Batch size for delete operations
        dry_run: If True, don't actually delete

    Returns:
        Number of chunks deleted
    """
    if not chunk_ids:
        logger.info(f"No chunks to delete in {collection}")
        return 0

    if dry_run:
        logger.info(f"DRY RUN: Would delete {len(chunk_ids):,} chunks from {collection}")
        return len(chunk_ids)

    deleted = 0

    with tqdm(total=len(chunk_ids), desc=f"Deleting from {collection}") as pbar:
        for i in range(0, len(chunk_ids), batch_size):
            batch = chunk_ids[i:i + batch_size]

            client.delete(
                collection_name=collection,
                points_selector=PointIdsList(points=batch)
            )

            deleted += len(batch)
            pbar.update(len(batch))

    logger.info(f"Deleted {deleted:,} chunks from {collection}")
    return deleted


def main():
    parser = argparse.ArgumentParser(
        description="Remove small chunks from Qdrant collections"
    )

    parser.add_argument(
        "--min-tokens",
        type=int,
        default=config.MIN_CHUNK_TOKENS,
        help=f"Minimum token threshold (default: {config.MIN_CHUNK_TOKENS})"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview changes without deleting"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Batch size for delete operations (default: 500)"
    )

    args = parser.parse_args()

    # Connect to Qdrant
    client = QdrantClient(url=config.QDRANT_URL, timeout=300)
    logger.info(f"Connected to Qdrant at {config.QDRANT_URL}")

    logger.info("=" * 60)
    logger.info("SMALL CHUNKS CLEANUP")
    logger.info("=" * 60)
    logger.info(f"Minimum tokens: {args.min_tokens}")
    logger.info(f"Dry run: {args.dry_run}")
    logger.info("=" * 60)

    total_deleted = 0

    for collection in ["parent_chunks", "child_chunks"]:
        logger.info(f"\n=== Processing {collection} ===")

        # Find small chunks
        small_ids = find_small_chunks(client, collection, args.min_tokens)

        # Delete them
        deleted = delete_chunks(
            client=client,
            collection=collection,
            chunk_ids=small_ids,
            batch_size=args.batch_size,
            dry_run=args.dry_run
        )

        total_deleted += deleted

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("CLEANUP SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total chunks removed: {total_deleted:,}")

    if args.dry_run:
        logger.info("\nDRY RUN - No actual changes were made")
        logger.info("Run without --dry-run to execute cleanup")
    else:
        logger.info("\nCleanup complete!")

    logger.info("=" * 60)


if __name__ == "__main__":
    main()
