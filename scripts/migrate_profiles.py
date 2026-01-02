#!/usr/bin/env python3
"""Script de migration pour mettre à jour les profils des chunks existants

Usage:
    # Voir la distribution actuelle
    python scripts/migrate_profiles.py --stats

    # Migrer tous les chunks de 'generic' vers 'astrology'
    python scripts/migrate_profiles.py --from generic --to astrology

    # Simulation (dry-run)
    python scripts/migrate_profiles.py --from generic --to astrology --dry-run
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager


def get_profile_stats(vectorstore: Any) -> dict:
    """Get profile distribution statistics"""
    print("Chargement des métadonnées...")

    # Get all from child collection
    all_data = vectorstore.child_collection.get(include=['metadatas'])

    profiles = {}
    for meta in all_data['metadatas']:
        p = meta.get('profile', 'unknown')
        profiles[p] = profiles.get(p, 0) + 1

    return profiles


def migrate_profiles(
    vectorstore: Any,
    from_profile: str,
    to_profile: str,
    dry_run: bool = False
) -> int:
    """Migrate chunks from one profile to another

    Args:
        vectorstore: instance
        from_profile: Source profile
        to_profile: Target profile
        dry_run: If True, only simulate

    Returns:
        Number of chunks migrated
    """
    print(f"\nMigration: '{from_profile}' -> '{to_profile}'")
    print(f"Mode: {'DRY RUN (simulation)' if dry_run else 'RÉEL'}")
    print()

    # Get all chunks with source profile
    print(f"Recherche des chunks avec profile='{from_profile}'...")

    results = vectorstore.child_collection.get(
        where={"profile": from_profile},
        include=['metadatas']
    )

    chunk_ids = results['ids']
    metadatas = results['metadatas']

    print(f"Trouvé: {len(chunk_ids):,} chunks à migrer")

    if len(chunk_ids) == 0:
        print("Aucun chunk à migrer.")
        return 0

    if dry_run:
        print("\n[DRY RUN] Aucune modification effectuée.")
        return len(chunk_ids)

    # Update metadata for each chunk
    print(f"\nMise à jour des métadonnées...")

    batch_size = 1000
    total = len(chunk_ids)
    migrated = 0

    for i in range(0, total, batch_size):
        batch_ids = chunk_ids[i:i+batch_size]
        batch_metas = metadatas[i:i+batch_size]

        # Update profile in metadata
        new_metas = []
        for meta in batch_metas:
            new_meta = dict(meta)
            new_meta['profile'] = to_profile
            new_metas.append(new_meta)

        # Update in ChromaDB
        vectorstore.child_collection.update(
            ids=batch_ids,
            metadatas=new_metas
        )

        migrated += len(batch_ids)
        print(f"  Progression: {migrated:,}/{total:,} ({100*migrated/total:.1f}%)")

    # Also update parent collection
    print(f"\nMise à jour de la collection parents...")

    parent_results = vectorstore.parent_collection.get(
        where={"profile": from_profile},
        include=['metadatas']
    )

    parent_ids = parent_results['ids']
    parent_metas = parent_results['metadatas']

    print(f"Trouvé: {len(parent_ids):,} parents à migrer")

    for i in range(0, len(parent_ids), batch_size):
        batch_ids = parent_ids[i:i+batch_size]
        batch_metas = parent_metas[i:i+batch_size]

        new_metas = []
        for meta in batch_metas:
            new_meta = dict(meta)
            new_meta['profile'] = to_profile
            new_metas.append(new_meta)

        vectorstore.parent_collection.update(
            ids=batch_ids,
            metadatas=new_metas
        )

    print(f"\n✅ Migration terminée: {migrated:,} chunks + {len(parent_ids):,} parents")

    return migrated


def migrate_docstore(from_profile: str, to_profile: str, dry_run: bool = False) -> int:
    """Migrate profiles in DocStore JSON files

    Args:
        from_profile: Source profile
        to_profile: Target profile
        dry_run: If True, only simulate

    Returns:
        Number of documents migrated
    """
    print(f"\n=== MIGRATION DOCSTORE ===")
    print(f"Migration: '{from_profile}' -> '{to_profile}'")
    print(f"Mode: {'DRY RUN (simulation)' if dry_run else 'RÉEL'}")

    docstore_dir = config.DOCSTORE_DIR
    if not docstore_dir.exists():
        print(f"DocStore non trouvé: {docstore_dir}")
        return 0

    json_files = list(docstore_dir.glob("*.json"))
    print(f"Fichiers JSON trouvés: {len(json_files)}")

    migrated = 0
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                doc_data = json.load(f)

            current_profile = doc_data.get('metadata', {}).get('profile', 'unknown')

            if current_profile == from_profile:
                if not dry_run:
                    # Update profile in metadata
                    if 'metadata' not in doc_data:
                        doc_data['metadata'] = {}
                    doc_data['metadata']['profile'] = to_profile

                    # Write back
                    with open(json_file, 'w', encoding='utf-8') as f:
                        json.dump(doc_data, f, ensure_ascii=False)

                migrated += 1
                if migrated % 10 == 0:
                    print(f"  Progression: {migrated} documents...")

        except Exception as e:
            print(f"Erreur {json_file.name}: {e}")

    print(f"[OK] DocStore: {migrated} documents migres")
    return migrated


def main():
    parser = argparse.ArgumentParser(
        description="Migration des profils dans ChromaDB"
    )

    parser.add_argument(
        "--stats",
        action="store_true",
        help="Afficher les statistiques de profils"
    )

    parser.add_argument(
        "--from",
        dest="from_profile",
        type=str,
        help="Profil source (ex: generic)"
    )

    parser.add_argument(
        "--to",
        dest="to_profile",
        type=str,
        help="Profil cible (ex: astrology)"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulation sans modification"
    )

    args = parser.parse_args()

    # Initialize
    print("=== MIGRATION DES PROFILS ===\n")
    print("Initialisation...")

    embedding_manager = EmbeddingManager()
    vectorstore = create_vectorstore_manager(embedding_manager, collection_mode="hierarchical")

    if args.stats:
        # Show stats
        profiles = get_profile_stats(vectorstore)
        print("\n=== DISTRIBUTION DES PROFILS ===\n")
        total = sum(profiles.values())
        for profile, count in sorted(profiles.items(), key=lambda x: -x[1]):
            pct = 100 * count / total
            print(f"  {profile}: {count:,} chunks ({pct:.1f}%)")
        print(f"\n  TOTAL: {total:,} chunks")
        return

    if args.from_profile and args.to_profile:
        # Migrate ChromaDB collections
        migrated = migrate_profiles(
            vectorstore,
            args.from_profile,
            args.to_profile,
            dry_run=args.dry_run
        )

        # Migrate DocStore JSON files
        docstore_migrated = migrate_docstore(
            args.from_profile,
            args.to_profile,
            dry_run=args.dry_run
        )

        if not args.dry_run:
            # Show new stats
            print("\n=== NOUVELLE DISTRIBUTION ===\n")
            profiles = get_profile_stats(vectorstore)
            for profile, count in sorted(profiles.items(), key=lambda x: -x[1]):
                print(f"  {profile}: {count:,} chunks")
            print(f"\nDocStore: {docstore_migrated} documents migrés")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
