"""Migration Script: Profile Update in Qdrant (Metadata-Only)

Migrates documents from one profile to another by updating payload metadata.
Does NOT recalculate embeddings - extremely fast.

Process:
1. Scroll through collection with source profile filter
2. Update payload["profile"] to target profile
3. Upsert points with updated payload (same vectors)
4. Update DocStore documents

Usage:
    # Dry run (preview only)
    python scripts/migrate_profile_qdrant.py --from generic --to shamanic_healing --dry-run

    # Execute migration
    python scripts/migrate_profile_qdrant.py --from generic --to shamanic_healing

    # Count chunks per profile
    python scripts/migrate_profile_qdrant.py --stats
"""
import argparse
import logging
import sys
import json
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm

# Add parent path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter, FieldCondition, MatchValue, PointStruct,
    UpdateStatus, ScrollRequest
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def get_profile_stats(client: QdrantClient) -> Dict[str, Dict[str, int]]:
    """Get chunk count per profile for both collections"""
    stats = {"parent_chunks": {}, "child_chunks": {}}

    for collection in ["parent_chunks", "child_chunks"]:
        try:
            # Get all unique profiles by scrolling
            offset = None
            profiles = {}

            while True:
                results, offset = client.scroll(
                    collection_name=collection,
                    limit=10000,
                    offset=offset,
                    with_payload=["profile"],
                    with_vectors=False
                )

                if not results:
                    break

                for point in results:
                    profile = point.payload.get("profile", "unknown")
                    profiles[profile] = profiles.get(profile, 0) + 1

                if offset is None:
                    break

            stats[collection] = profiles

        except Exception as e:
            logger.error(f"Error getting stats for {collection}: {e}")
            stats[collection] = {"error": str(e)}

    return stats


def count_by_profile(client: QdrantClient, collection: str, profile: str) -> int:
    """Count points with specific profile"""
    try:
        result = client.count(
            collection_name=collection,
            count_filter=Filter(
                must=[
                    FieldCondition(
                        key="profile",
                        match=MatchValue(value=profile)
                    )
                ]
            )
        )
        return result.count
    except Exception as e:
        logger.error(f"Error counting {collection} with profile {profile}: {e}")
        return -1


def migrate_collection(
    client: QdrantClient,
    collection: str,
    source_profile: str,
    target_profile: str,
    batch_size: int = 500,
    dry_run: bool = False
) -> int:
    """Migrate all points from source to target profile in a collection

    Args:
        client: Qdrant client
        collection: Collection name
        source_profile: Source profile to migrate from
        target_profile: Target profile to migrate to
        batch_size: Batch size for upsert operations
        dry_run: If True, don't actually modify data

    Returns:
        Number of points migrated
    """
    logger.info(f"=== Migrating {collection}: {source_profile} → {target_profile} ===")

    # Count total points to migrate
    total = count_by_profile(client, collection, source_profile)

    if total <= 0:
        logger.warning(f"No points found with profile '{source_profile}' in {collection}")
        return 0

    logger.info(f"Found {total:,} points to migrate")

    if dry_run:
        logger.info(f"DRY RUN: Would migrate {total:,} points")
        return total

    # Scroll and update in batches
    migrated = 0
    offset = None

    with tqdm(total=total, desc=f"Migrating {collection}") as pbar:
        while True:
            # Scroll with vectors (required for upsert)
            results, offset = client.scroll(
                collection_name=collection,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(
                            key="profile",
                            match=MatchValue(value=source_profile)
                        )
                    ]
                ),
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=True
            )

            if not results:
                break

            # Prepare updated points
            updated_points = []
            for point in results:
                # Update profile in payload
                new_payload = dict(point.payload)
                new_payload["profile"] = target_profile

                updated_points.append(
                    PointStruct(
                        id=point.id,
                        vector=point.vector,
                        payload=new_payload
                    )
                )

            # Upsert updated points
            if updated_points:
                client.upsert(
                    collection_name=collection,
                    points=updated_points,
                    wait=True
                )

                migrated += len(updated_points)
                pbar.update(len(updated_points))

            if offset is None:
                break

    logger.info(f"✓ Migrated {migrated:,} points in {collection}")
    return migrated


def migrate_docstore(
    source_profile: str,
    target_profile: str,
    dry_run: bool = False
) -> int:
    """Update profile in DocStore JSON files

    Args:
        source_profile: Source profile
        target_profile: Target profile
        dry_run: If True, don't modify files

    Returns:
        Number of documents updated
    """
    logger.info(f"=== Migrating DocStore: {source_profile} → {target_profile} ===")

    docstore_dir = config.DOCSTORE_DIR

    if not docstore_dir.exists():
        logger.warning(f"DocStore directory not found: {docstore_dir}")
        return 0

    json_files = list(docstore_dir.glob("*.json"))
    logger.info(f"Found {len(json_files)} documents in DocStore")

    updated = 0

    for json_file in tqdm(json_files, desc="Updating DocStore"):
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                doc_data = json.load(f)

            # Check if document has source profile
            current_profile = doc_data.get('metadata', {}).get('profile')

            if current_profile != source_profile:
                continue

            if dry_run:
                updated += 1
                continue

            # Update profile
            doc_data['metadata']['profile'] = target_profile

            with open(json_file, 'w', encoding='utf-8') as f:
                json.dump(doc_data, f, ensure_ascii=False, indent=2)

            updated += 1

        except Exception as e:
            logger.error(f"Error processing {json_file}: {e}")

    logger.info(f"✓ Updated {updated:,} DocStore documents")
    return updated


def main():
    parser = argparse.ArgumentParser(
        description="Migrate documents between profiles in Qdrant (metadata-only)"
    )

    parser.add_argument(
        "--from",
        dest="source_profile",
        type=str,
        help="Source profile (e.g., 'generic')"
    )

    parser.add_argument(
        "--to",
        dest="target_profile",
        type=str,
        help="Target profile (e.g., 'shamanic_healing')"
    )

    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show profile statistics only"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Dry run (preview changes without modifying data)"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Batch size for upsert operations (default: 500)"
    )

    args = parser.parse_args()

    # Connect to Qdrant
    client = QdrantClient(url=config.QDRANT_URL, timeout=300)
    logger.info(f"Connected to Qdrant at {config.QDRANT_URL}")

    # Stats mode
    if args.stats:
        logger.info("=== Profile Statistics ===")
        stats = get_profile_stats(client)

        for collection, profiles in stats.items():
            print(f"\n{collection}:")
            if isinstance(profiles, dict) and "error" not in profiles:
                for profile, count in sorted(profiles.items()):
                    print(f"  {profile}: {count:,}")
            else:
                print(f"  Error: {profiles}")
        return

    # Validate migration arguments
    if not args.source_profile or not args.target_profile:
        parser.error("Must specify both --from and --to for migration")

    logger.info("=" * 60)
    logger.info("PROFILE MIGRATION (Qdrant)")
    logger.info("=" * 60)
    logger.info(f"Source Profile: {args.source_profile}")
    logger.info(f"Target Profile: {args.target_profile}")
    logger.info(f"Dry Run: {args.dry_run}")
    logger.info(f"Batch Size: {args.batch_size}")
    logger.info("=" * 60)

    # Migrate parent chunks
    parents_migrated = migrate_collection(
        client=client,
        collection="parent_chunks",
        source_profile=args.source_profile,
        target_profile=args.target_profile,
        batch_size=args.batch_size,
        dry_run=args.dry_run
    )

    # Migrate child chunks
    children_migrated = migrate_collection(
        client=client,
        collection="child_chunks",
        source_profile=args.source_profile,
        target_profile=args.target_profile,
        batch_size=args.batch_size,
        dry_run=args.dry_run
    )

    # Migrate DocStore
    docstore_migrated = migrate_docstore(
        source_profile=args.source_profile,
        target_profile=args.target_profile,
        dry_run=args.dry_run
    )

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("MIGRATION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Parent Chunks Migrated: {parents_migrated:,}")
    logger.info(f"Child Chunks Migrated: {children_migrated:,}")
    logger.info(f"DocStore Documents Updated: {docstore_migrated:,}")
    logger.info(f"Total Chunks Migrated: {parents_migrated + children_migrated:,}")

    if args.dry_run:
        logger.info("\nDRY RUN - No actual changes were made")
    else:
        logger.info("\n✓ Migration complete!")

    logger.info("=" * 60)


if __name__ == "__main__":
    main()
