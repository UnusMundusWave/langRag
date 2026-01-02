#!/usr/bin/env python3
"""Migration directe ChromaDB -> Qdrant (sans ré-embedding)

Copie les embeddings existants de ChromaDB vers Qdrant.
Beaucoup plus rapide que la ré-ingestion (~5min vs ~35min).

Usage:
    python scripts/migrate_chromadb_to_qdrant.py
"""
import sys
from pathlib import Path
import logging
from typing import List, Dict
import time
from uuid import uuid4

# Ajout chemin parent
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    PayloadSchemaType, TextIndexParams, TokenizerType
)

# ChromaDB import
import chromadb
from chromadb.config import Settings as ChromaSettings

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_chromadb_client():
    """Get ChromaDB client"""
    return chromadb.Client(ChromaSettings(
        chroma_db_impl="duckdb+parquet",
        persist_directory=str(config.CHROMA_PERSIST_DIR),
        anonymized_telemetry=False
    ))


def get_qdrant_client():
    """Get Qdrant client"""
    return QdrantClient(url=config.QDRANT_URL)


def ensure_qdrant_collections(qdrant: QdrantClient):
    """Create Qdrant collections if needed"""
    collections = [c.name for c in qdrant.get_collections().collections]

    for collection_name in ["parent_chunks", "child_chunks"]:
        if collection_name not in collections:
            logger.info(f"Creating collection: {collection_name}")
            qdrant.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=config.EMBEDDING_DIMENSION,
                    distance=Distance.COSINE
                )
            )
            # Add payload indexes
            qdrant.create_payload_index(
                collection_name=collection_name,
                field_name="profile",
                field_schema=PayloadSchemaType.KEYWORD
            )
            qdrant.create_payload_index(
                collection_name=collection_name,
                field_name="doc_id",
                field_schema=PayloadSchemaType.KEYWORD
            )
        else:
            # Check if empty
            info = qdrant.get_collection(collection_name)
            if info.points_count > 0:
                logger.warning(f"Collection {collection_name} has {info.points_count} points. Skipping.")
                return False
    return True


def migrate_collection(
    chroma_collection,
    qdrant: QdrantClient,
    qdrant_collection_name: str,
    batch_size: int = 500
):
    """Migrate a ChromaDB collection to Qdrant"""
    logger.info(f"Migrating {chroma_collection.name} -> {qdrant_collection_name}")

    # Get all data from ChromaDB
    logger.info("Fetching data from ChromaDB...")
    data = chroma_collection.get(
        include=["embeddings", "metadatas", "documents"]
    )

    ids = data["ids"]
    embeddings = data["embeddings"]
    metadatas = data["metadatas"]
    documents = data["documents"]

    total = len(ids)
    logger.info(f"Found {total:,} vectors to migrate")

    if total == 0:
        logger.warning("No vectors to migrate")
        return 0

    # Migrate in batches
    migrated = 0
    start_time = time.time()

    for i in range(0, total, batch_size):
        batch_ids = ids[i:i+batch_size]
        batch_embeddings = embeddings[i:i+batch_size]
        batch_metadatas = metadatas[i:i+batch_size]
        batch_documents = documents[i:i+batch_size] if documents else [None] * len(batch_ids)

        # Create Qdrant points
        points = []
        for j, (id_, embedding, metadata, document) in enumerate(
            zip(batch_ids, batch_embeddings, batch_metadatas, batch_documents)
        ):
            # Build payload
            payload = dict(metadata) if metadata else {}
            if document:
                payload["content"] = document

            # Generate numeric ID (Qdrant prefers numeric IDs)
            # Use hash of original ID
            numeric_id = abs(hash(id_)) % (2**63)

            points.append(PointStruct(
                id=numeric_id,
                vector=embedding,
                payload=payload
            ))

        # Upsert to Qdrant
        qdrant.upsert(
            collection_name=qdrant_collection_name,
            points=points
        )

        migrated += len(batch_ids)
        elapsed = time.time() - start_time
        rate = migrated / elapsed if elapsed > 0 else 0
        logger.info(f"  Progress: {migrated:,}/{total:,} ({100*migrated/total:.1f}%) - {rate:.0f} vec/s")

    elapsed = time.time() - start_time
    logger.info(f"[OK] Migrated {migrated:,} vectors in {elapsed:.1f}s")
    return migrated


def main():
    logger.info("=== MIGRATION ChromaDB -> Qdrant ===")

    # Connect to both
    logger.info("Connecting to ChromaDB...")
    # Hardcoded path since ChromaDB is being removed from config
    chroma_path = config.DATA_DIR / "vectorstore" / "chroma_db"
    chroma = chromadb.PersistentClient(
        path=str(chroma_path),
        settings=ChromaSettings(anonymized_telemetry=False)
    )

    logger.info("Connecting to Qdrant...")
    qdrant = get_qdrant_client()

    # Check Qdrant
    try:
        collections = qdrant.get_collections()
        logger.info(f"[OK] Qdrant connected ({len(collections.collections)} collections)")
    except Exception as e:
        logger.error(f"Cannot connect to Qdrant: {e}")
        logger.error("Make sure Docker is running: docker-compose up -d")
        return 1

    # Ensure collections exist
    if not ensure_qdrant_collections(qdrant):
        logger.info("Qdrant collections already have data. Use --reset to clear.")
        return 0

    # Get ChromaDB collections
    chroma_collections = chroma.list_collections()
    logger.info(f"ChromaDB collections: {[c.name for c in chroma_collections]}")

    # Migrate parent_chunks
    parent_col = None
    child_col = None

    for col in chroma_collections:
        if "parent" in col.name.lower():
            parent_col = chroma.get_collection(col.name)
        elif "child" in col.name.lower():
            child_col = chroma.get_collection(col.name)

    total_migrated = 0

    if parent_col:
        total_migrated += migrate_collection(parent_col, qdrant, "parent_chunks")
    else:
        logger.warning("No parent collection found in ChromaDB")

    if child_col:
        total_migrated += migrate_collection(child_col, qdrant, "child_chunks")
    else:
        logger.warning("No child collection found in ChromaDB")

    # Verify
    logger.info("\n=== VERIFICATION ===")
    for name in ["parent_chunks", "child_chunks"]:
        info = qdrant.get_collection(name)
        logger.info(f"{name}: {info.points_count:,} points")

    logger.info(f"\n[OK] Migration complete: {total_migrated:,} vectors migrated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
