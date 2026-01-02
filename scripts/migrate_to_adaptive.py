"""Migration orchestrator: Migrate existing corpus to adaptive chunking

This script orchestrates the full migration workflow:
1. Backup ChromaDB collection
2. Analyze entire corpus with LLM (per profile)
3. Reset ChromaDB collection
4. Re-ingest with adaptive chunking
5. Log completion and next steps

Usage:
    # Migrate single profile
    python scripts/migrate_to_adaptive.py \\
        --profile astrologer \\
        --input data/raw/astrology

    # Migrate all profiles
    python scripts/migrate_to_adaptive.py \\
        --all-profiles \\
        --input data/raw

    # Dry-run (analysis only, no ingestion)
    python scripts/migrate_to_adaptive.py \\
        --profile astrologer \\
        --input data/raw/astrology \\
        --dry-run

Features:
- Automatic backup before migration
- Per-profile processing
- Dry-run mode for testing
- Rollback instructions
- Comprehensive logging
"""

import argparse
import logging
import subprocess
import shutil
from pathlib import Path
from datetime import datetime
import sys
import json

# Add parent path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config

logger = logging.getLogger(__name__)


def backup_chroma_collection(backup_dir: Path, skip_backup: bool = False) -> Path:
    """Backup ChromaDB collection to timestamped directory

    Args:
        backup_dir: Base backup directory
        skip_backup: Skip backup (DANGEROUS)

    Returns:
        Path to backup directory (or None if skipped)
    """
    if skip_backup:
        logger.warning("⚠️  Backup skipped (--skip-backup enabled)")
        return None

    # Create timestamped backup path
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"chroma_backup_{timestamp}"

    logger.info(f"Creating backup: {backup_path}")

    # Check if ChromaDB directory exists
    if not config.CHROMA_PERSIST_DIR.exists():
        logger.warning(f"ChromaDB directory not found: {config.CHROMA_PERSIST_DIR}")
        logger.warning("Skipping backup (nothing to backup)")
        return None

    # Copy ChromaDB directory
    try:
        shutil.copytree(config.CHROMA_PERSIST_DIR, backup_path)
        logger.info(f"✓ Backup created: {backup_path}")
        return backup_path
    except Exception as e:
        logger.error(f"Backup failed: {e}")
        raise RuntimeError(f"Backup failed: {e}")


def run_corpus_analysis(
    profile: str,
    input_dir: Path,
    workers: int,
    force: bool
) -> bool:
    """Run analyze_corpus.py for a profile

    Args:
        profile: Target profile
        input_dir: Directory containing documents
        workers: Number of parallel workers
        force: Re-analyze even if configs exist

    Returns:
        True if successful, False otherwise
    """
    logger.info(f"[{profile}] Running corpus analysis...")

    cmd = [
        sys.executable,
        "scripts/analyze_corpus.py",
        "--input", str(input_dir),
        "--profile", profile,
        "--workers", str(workers)
    ]

    if force:
        cmd.append("--force")

    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True
        )

        logger.info(f"[{profile}] ✓ Analysis complete")
        logger.debug(f"Analysis output:\n{result.stdout}")
        return True

    except subprocess.CalledProcessError as e:
        logger.error(f"[{profile}] ✗ Analysis failed: {e}")
        logger.error(f"Error output:\n{e.stderr}")
        return False


def run_adaptive_ingestion(
    profile: str,
    input_dir: Path,
    batch_size: int,
    reset: bool
) -> bool:
    """Run ingest_documents.py with adaptive chunking

    Args:
        profile: Target profile
        input_dir: Directory containing documents
        batch_size: Batch size for ingestion
        reset: Reset collection before ingestion

    Returns:
        True if successful, False otherwise
    """
    logger.info(f"[{profile}] Running adaptive ingestion...")

    cmd = [
        sys.executable,
        "scripts/ingest_documents.py",
        "--input", str(input_dir),
        "--profile", profile,
        "--use-adaptive-chunking",
        "--batch-size", str(batch_size)
    ]

    if reset:
        cmd.append("--reset")

    try:
        # Run interactively (pass through stdin for reset confirmation)
        process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        )

        # Auto-confirm reset if needed
        if reset:
            stdout, _ = process.communicate(input="OUI\n")
        else:
            stdout, _ = process.communicate()

        if process.returncode != 0:
            logger.error(f"[{profile}] ✗ Ingestion failed (exit code {process.returncode})")
            logger.error(f"Output:\n{stdout}")
            return False

        logger.info(f"[{profile}] ✓ Ingestion complete")
        logger.debug(f"Ingestion output:\n{stdout}")
        return True

    except Exception as e:
        logger.error(f"[{profile}] ✗ Ingestion failed: {e}")
        return False


def migrate_profile(
    profile: str,
    input_dir: Path,
    workers: int,
    batch_size: int,
    force_analysis: bool,
    reset_collection: bool,
    dry_run: bool
) -> dict:
    """Migrate a single profile to adaptive chunking

    Args:
        profile: Target profile
        input_dir: Directory containing documents
        workers: Analysis workers
        batch_size: Ingestion batch size
        force_analysis: Re-analyze even if configs exist
        reset_collection: Reset collection before ingestion
        dry_run: Analysis only, skip ingestion

    Returns:
        Migration stats dict
    """
    stats = {
        "profile": profile,
        "analysis_success": False,
        "ingestion_success": False,
        "skipped_ingestion": dry_run
    }

    # Step 1: Analyze corpus
    stats["analysis_success"] = run_corpus_analysis(
        profile=profile,
        input_dir=input_dir,
        workers=workers,
        force=force_analysis
    )

    if not stats["analysis_success"]:
        logger.error(f"[{profile}] Migration failed at analysis step")
        return stats

    # Step 2: Ingest with adaptive chunking (unless dry-run)
    if dry_run:
        logger.info(f"[{profile}] Dry-run mode: skipping ingestion")
        stats["ingestion_success"] = True  # Consider success in dry-run
    else:
        stats["ingestion_success"] = run_adaptive_ingestion(
            profile=profile,
            input_dir=input_dir,
            batch_size=batch_size,
            reset=reset_collection
        )

    return stats


def print_migration_summary(
    profiles_migrated: list,
    backup_path: Path,
    dry_run: bool
):
    """Print migration summary and next steps

    Args:
        profiles_migrated: List of profile stats dicts
        backup_path: Path to backup (or None)
        dry_run: Whether this was a dry-run
    """
    print("\n" + "=" * 80)
    print("  MIGRATION SUMMARY")
    print("=" * 80)

    if dry_run:
        print("\n⚠️  DRY-RUN MODE: Analysis only, ingestion skipped\n")

    # Per-profile results
    for stats in profiles_migrated:
        profile = stats["profile"]
        analysis = "✓" if stats["analysis_success"] else "✗"
        ingestion = "✓" if stats["ingestion_success"] else "✗" if not dry_run else "⊝"

        print(f"{profile:20} | Analysis: {analysis} | Ingestion: {ingestion}")

    # Backup info
    print(f"\nBackup location: {backup_path if backup_path else 'None (skipped)'}")

    # Next steps
    print("\n" + "-" * 80)
    print("NEXT STEPS:")
    print("-" * 80)

    if dry_run:
        print("1. Review analysis reports in data/chunking_configs/{profile}/")
        print("2. Run migration without --dry-run to complete ingestion")
    else:
        print("1. Validate migration:")
        print("   python scripts/validate_chunking.py")
        print("\n2. Test retrieval quality:")
        print("   python scripts/query_rag.py --profile {profile}")
        print("\n3. If issues occur, rollback with:")
        if backup_path:
            print(f"   cp -r {backup_path}/* {config.CHROMA_PERSIST_DIR}/")
        else:
            print("   (No backup available)")

    print("\n" + "=" * 80 + "\n")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Migrate corpus to adaptive chunking",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Profile selection
    profile_group = parser.add_mutually_exclusive_group(required=True)
    profile_group.add_argument(
        "--profile",
        type=str,
        choices=config.AVAILABLE_PROFILES,
        help="Single profile to migrate"
    )
    profile_group.add_argument(
        "--all-profiles",
        action="store_true",
        help="Migrate all profiles"
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Base directory containing profile documents"
    )

    parser.add_argument(
        "--backup-dir",
        type=Path,
        default=None,
        help="Backup directory (default: data/backups)"
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Analysis workers (default: 4)"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Ingestion batch size (default: 100)"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Analysis only, skip ingestion"
    )

    parser.add_argument(
        "--skip-backup",
        action="store_true",
        help="Skip backup (DANGEROUS)"
    )

    parser.add_argument(
        "--force-analysis",
        action="store_true",
        help="Re-analyze even if configs exist"
    )

    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)"
    )

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Validate input directory
    if not args.input.exists():
        logger.error(f"Input directory not found: {args.input}")
        sys.exit(1)

    # Determine profiles to migrate
    if args.all_profiles:
        profiles = config.AVAILABLE_PROFILES
    else:
        profiles = [args.profile]

    # Set backup directory
    backup_dir = args.backup_dir or (config.DATA_DIR / "backups")
    backup_dir.mkdir(parents=True, exist_ok=True)

    # Display migration plan
    print("=" * 80)
    print("  ADAPTIVE CHUNKING MIGRATION")
    print("=" * 80)
    print(f"Profiles:     {', '.join(profiles)}")
    print(f"Input:        {args.input}")
    print(f"Workers:      {args.workers}")
    print(f"Batch size:   {args.batch_size}")
    print(f"Dry-run:      {'YES (analysis only)' if args.dry_run else 'NO'}")
    print(f"Backup:       {'SKIP (DANGEROUS)' if args.skip_backup else 'YES'}")
    print("=" * 80)
    print()

    # Backup (unless dry-run or skip-backup)
    backup_path = None
    if not args.dry_run and not args.skip_backup:
        backup_path = backup_chroma_collection(backup_dir, args.skip_backup)
        print()

    # Migrate each profile
    all_stats = []
    for i, profile in enumerate(profiles, 1):
        print(f"\n[{i}/{len(profiles)}] Migrating profile: {profile}")
        print("-" * 80)

        # Determine input directory for profile
        if args.all_profiles:
            # Assume structure: data/raw/{profile}/
            profile_input_dir = args.input / profile
            if not profile_input_dir.exists():
                logger.warning(f"Profile directory not found: {profile_input_dir}, skipping")
                continue
        else:
            profile_input_dir = args.input

        stats = migrate_profile(
            profile=profile,
            input_dir=profile_input_dir,
            workers=args.workers,
            batch_size=args.batch_size,
            force_analysis=args.force_analysis,
            reset_collection=not args.dry_run,  # Reset only if not dry-run
            dry_run=args.dry_run
        )

        all_stats.append(stats)

    # Print summary
    print_migration_summary(all_stats, backup_path, args.dry_run)

    # Exit with error if any migrations failed
    failed = [s for s in all_stats if not (s["analysis_success"] and s["ingestion_success"])]
    if failed:
        logger.error(f"{len(failed)} profile(s) failed migration")
        sys.exit(1)

    logger.info("Migration complete!")


if __name__ == "__main__":
    main()
