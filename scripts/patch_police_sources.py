#!/usr/bin/env python
"""Patch roman_policier corpus with source metadata.

This script:
1. Extracts source info from chunk content where available
2. Updates Qdrant metadata with source field for all roman_policier chunks
3. Enables proper citation display in RAG outputs

Usage:
    python scripts/patch_police_sources.py
    python scripts/patch_police_sources.py --dry-run  # Preview only
"""

import sys
import re
import logging
from pathlib import Path
from typing import Dict, Optional

# Add project to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
import httpx

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def extract_source_from_text(text: str) -> Optional[str]:
    """Extract source filename from chunk text if present.

    Looks for pattern: source: filename.ext original_format:
    """
    match = re.search(r'source:\s*(.+?)\s*original_format:', text[:500])
    if match:
        source = match.group(1).strip()
        # Remove extension for stem matching
        if source.endswith('.epub'):
            return source[:-5]
        elif source.endswith('.txt'):
            return source[:-4]
        return source
    return None


def get_doc_source_mapping(client: QdrantClient) -> Dict[str, str]:
    """Build mapping from doc_id to source name.

    Scans all parent chunks to extract source from text content.
    """
    logger.info("Building doc_id -> source mapping...")

    result = client.scroll(
        collection_name='parent_chunks',
        scroll_filter=Filter(
            must=[FieldCondition(key='profile', match=MatchValue(value='roman_policier'))]
        ),
        limit=10000,
        with_payload=['doc_id', 'text']
    )

    doc_sources = {}
    for point in result[0]:
        doc_id = point.payload.get('doc_id', '')
        if not doc_id or doc_id in doc_sources:
            continue

        text = point.payload.get('text', '')
        source = extract_source_from_text(text)

        if source:
            doc_sources[doc_id] = source
            logger.info(f"  {doc_id[:40]}... -> {source}")
        else:
            # Default to generic Agatha Christie (most of corpus)
            doc_sources[doc_id] = "Agatha Christie - Collection"

    logger.info(f"Found {len(doc_sources)} unique documents")
    return doc_sources


def patch_collection(
    client: QdrantClient,
    collection: str,
    doc_sources: Dict[str, str],
    dry_run: bool = False
) -> int:
    """Patch all chunks in collection with source metadata.

    Args:
        client: Qdrant client
        collection: Collection name
        doc_sources: doc_id -> source mapping
        dry_run: If True, don't actually update

    Returns:
        Number of points updated
    """
    logger.info(f"Patching collection: {collection}")

    # Paginate through all roman_policier chunks
    all_points = []
    offset = None
    batch_size = 1000

    while True:
        try:
            result = client.scroll(
                collection_name=collection,
                scroll_filter=Filter(
                    must=[FieldCondition(key='profile', match=MatchValue(value='roman_policier'))]
                ),
                limit=batch_size,
                offset=offset,
                with_payload=['doc_id']
            )
            points, next_offset = result
            all_points.extend(points)
            logger.info(f"  Fetched {len(points)} points (total: {len(all_points)})")

            if next_offset is None:
                break
            offset = next_offset
        except Exception as e:
            logger.error(f"  Error fetching batch: {e}")
            break

    logger.info(f"  Total points to patch: {len(all_points)}")

    if not all_points:
        return 0

    # Group by source for batch updates
    source_to_ids = {}
    for point in all_points:
        doc_id = point.payload.get('doc_id', '')
        source = doc_sources.get(doc_id, 'Agatha Christie - Collection')

        if source not in source_to_ids:
            source_to_ids[source] = []
        source_to_ids[source].append(point.id)

    updated = 0
    for source, ids in source_to_ids.items():
        logger.info(f"  Updating {len(ids)} points with source: {source[:50]}...")

        if not dry_run:
            # Batch update in chunks of 500
            for i in range(0, len(ids), 500):
                batch_ids = ids[i:i+500]
                try:
                    client.set_payload(
                        collection_name=collection,
                        payload={"source": source},
                        points=batch_ids
                    )
                except Exception as e:
                    logger.error(f"  Error updating batch: {e}")

        updated += len(ids)

    return updated


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Patch roman_policier sources in Qdrant")
    parser.add_argument('--dry-run', action='store_true', help="Preview only, don't update")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("PATCH POLICE SOURCES")
    logger.info("=" * 60)

    if args.dry_run:
        logger.info("[DRY RUN MODE - No changes will be made]")

    # Connect to Qdrant with increased timeout
    client = QdrantClient(host='localhost', port=6333, timeout=120)

    # Build source mapping
    doc_sources = get_doc_source_mapping(client)

    # Patch both collections
    total_updated = 0
    for collection in ['parent_chunks', 'child_chunks']:
        updated = patch_collection(client, collection, doc_sources, dry_run=args.dry_run)
        total_updated += updated

    logger.info("=" * 60)
    logger.info(f"COMPLETE: {total_updated} points {'would be ' if args.dry_run else ''}updated")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
