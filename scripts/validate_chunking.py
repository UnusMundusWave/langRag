"""Validation script: Compare chunking quality before/after migration

This script analyzes the ChromaDB collection to generate statistics about
chunk distributions, version breakdown, and quality metrics.

Usage:
    # Validate all profiles
    python scripts/validate_chunking.py

    # Validate specific profile
    python scripts/validate_chunking.py --profile astrologer

    # Generate detailed report
    python scripts/validate_chunking.py --detailed --output reports/validation.json

Features:
- Chunk size distribution analysis (mean, median, std dev)
- Version breakdown (v1_fixed vs v2_llm_guided)
- Per-profile statistics
- Fallback rate analysis
- JSON report generation
"""

import argparse
import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
from collections import Counter, defaultdict
import statistics
import sys

# Add parent path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager

logger = logging.getLogger(__name__)


def get_all_chunks(vectorstore: Any, profile: Optional[str] = None) -> List[Dict]:
    """Retrieve all chunks from ChromaDB

    Args:
        vectorstore: instance
        profile: Filter by profile (None = all profiles)

    Returns:
        List of chunk metadata dicts
    """
    try:
        # Get collection
        collection = vectorstore.collection

        # Query all documents (ChromaDB max limit)
        where_filter = {"profile": profile} if profile else None

        results = collection.get(
            where=where_filter,
            include=["metadatas"]
        )

        if not results or not results["metadatas"]:
            logger.warning(f"No chunks found{' for profile ' + profile if profile else ''}")
            return []

        logger.info(f"Retrieved {len(results['metadatas'])} chunks")
        return results["metadatas"]

    except Exception as e:
        logger.error(f"Failed to retrieve chunks: {e}")
        return []


def analyze_chunk_sizes(chunks: List[Dict]) -> Dict:
    """Analyze chunk size distribution

    Args:
        chunks: List of chunk metadata dicts

    Returns:
        Statistics dict with mean, median, std dev, min, max
    """
    # Extract chunk lengths
    lengths = []
    for chunk in chunks:
        # Try chunk_length first, fallback to chunk_size_chars
        length = chunk.get("chunk_length") or chunk.get("chunk_size_chars", 0)
        if length and length > 0:
            lengths.append(length)

    if not lengths:
        return {
            "total_chunks": len(chunks),
            "mean": 0,
            "median": 0,
            "std_dev": 0,
            "min": 0,
            "max": 0
        }

    return {
        "total_chunks": len(chunks),
        "mean": statistics.mean(lengths),
        "median": statistics.median(lengths),
        "std_dev": statistics.stdev(lengths) if len(lengths) > 1 else 0,
        "min": min(lengths),
        "max": max(lengths),
        "percentile_25": statistics.quantiles(lengths, n=4)[0] if len(lengths) > 1 else 0,
        "percentile_75": statistics.quantiles(lengths, n=4)[2] if len(lengths) > 1 else 0
    }


def analyze_version_breakdown(chunks: List[Dict]) -> Dict:
    """Analyze chunking version distribution

    Args:
        chunks: List of chunk metadata dicts

    Returns:
        Dict with version counts
    """
    versions = [chunk.get("chunking_version", "unknown") for chunk in chunks]
    version_counts = Counter(versions)

    return {
        "total_chunks": len(chunks),
        "versions": dict(version_counts),
        "v1_fixed_count": version_counts.get("v1_fixed", 0),
        "v2_llm_guided_count": version_counts.get("v2_llm_guided", 0),
        "unknown_count": version_counts.get("unknown", 0)
    }


def analyze_chunk_types(chunks: List[Dict]) -> Dict:
    """Analyze chunk type distribution

    Args:
        chunks: List of chunk metadata dicts

    Returns:
        Dict with chunk type counts
    """
    chunk_types = [chunk.get("chunk_type", "unknown") for chunk in chunks]
    type_counts = Counter(chunk_types)

    return {
        "total_chunks": len(chunks),
        "chunk_types": dict(type_counts)
    }


def analyze_structure_types(chunks: List[Dict]) -> Dict:
    """Analyze structure type distribution

    Args:
        chunks: List of chunk metadata dicts

    Returns:
        Dict with structure type counts
    """
    structures = [chunk.get("structure", "unknown") for chunk in chunks]
    structure_counts = Counter(structures)

    return {
        "total_chunks": len(chunks),
        "structures": dict(structure_counts)
    }


def analyze_fallback_rate(chunks: List[Dict]) -> Dict:
    """Analyze fallback usage rate

    Args:
        chunks: List of chunk metadata dicts

    Returns:
        Dict with fallback statistics
    """
    v2_chunks = [c for c in chunks if c.get("chunking_version") == "v2_llm_guided"]

    if not v2_chunks:
        return {
            "total_v2_chunks": 0,
            "fallback_count": 0,
            "fallback_rate": 0.0
        }

    fallback_count = sum(1 for c in v2_chunks if c.get("fallback_used", False))

    return {
        "total_v2_chunks": len(v2_chunks),
        "fallback_count": fallback_count,
        "fallback_rate": fallback_count / len(v2_chunks) if v2_chunks else 0.0
    }


def analyze_per_profile(vectorstore: Any, profiles: List[str]) -> Dict:
    """Generate per-profile statistics

    Args:
        vectorstore: instance
        profiles: List of profiles to analyze

    Returns:
        Dict with per-profile stats
    """
    profile_stats = {}

    for profile in profiles:
        logger.info(f"Analyzing profile: {profile}")

        chunks = get_all_chunks(vectorstore, profile)

        if not chunks:
            profile_stats[profile] = {"total_chunks": 0, "error": "No chunks found"}
            continue

        profile_stats[profile] = {
            "total_chunks": len(chunks),
            "chunk_sizes": analyze_chunk_sizes(chunks),
            "versions": analyze_version_breakdown(chunks),
            "chunk_types": analyze_chunk_types(chunks),
            "structures": analyze_structure_types(chunks),
            "fallback_rate": analyze_fallback_rate(chunks)
        }

    return profile_stats


def print_validation_report(stats: Dict, detailed: bool = False):
    """Print validation report to console

    Args:
        stats: Statistics dictionary
        detailed: Show detailed statistics
    """
    print("\n" + "=" * 80)
    print("  CHUNKING VALIDATION REPORT")
    print("=" * 80)

    # Overall stats
    overall = stats.get("overall", {})
    print(f"\nTotal chunks: {overall.get('total_chunks', 0):,}")

    # Version breakdown
    versions = overall.get("versions", {})
    print(f"\nVersion breakdown:")
    for version, count in versions.get("versions", {}).items():
        pct = 100 * count / max(versions.get("total_chunks", 1), 1)
        print(f"  {version}: {count:,} ({pct:.1f}%)")

    # Fallback rate
    fallback = overall.get("fallback_rate", {})
    if fallback.get("total_v2_chunks", 0) > 0:
        print(f"\nFallback rate: {fallback['fallback_rate']*100:.1f}% "
              f"({fallback['fallback_count']}/{fallback['total_v2_chunks']} v2 chunks)")

    # Per-profile stats
    profile_stats = stats.get("per_profile", {})
    if profile_stats:
        print(f"\n{'-' * 80}")
        print("PER-PROFILE STATISTICS")
        print(f"{'-' * 80}")

        for profile, pstats in profile_stats.items():
            if "error" in pstats:
                print(f"\n{profile}: {pstats['error']}")
                continue

            print(f"\n{profile}:")
            print(f"  Total chunks: {pstats['total_chunks']:,}")

            # Chunk sizes
            sizes = pstats.get("chunk_sizes", {})
            if sizes.get("total_chunks", 0) > 0:
                print(f"  Mean length: {sizes['mean']:.0f} chars")
                print(f"  Median length: {sizes['median']:.0f} chars")
                print(f"  Std dev: {sizes['std_dev']:.0f} chars")
                print(f"  Range: {sizes['min']:.0f} - {sizes['max']:.0f} chars")

                if detailed:
                    print(f"  25th percentile: {sizes.get('percentile_25', 0):.0f} chars")
                    print(f"  75th percentile: {sizes.get('percentile_75', 0):.0f} chars")

            # Chunk types (detailed only)
            if detailed:
                chunk_types = pstats.get("chunk_types", {}).get("chunk_types", {})
                if chunk_types:
                    print(f"  Chunk types: {', '.join(f'{k}={v}' for k, v in chunk_types.items())}")

                structures = pstats.get("structures", {}).get("structures", {})
                if structures:
                    print(f"  Structures: {', '.join(f'{k}={v}' for k, v in structures.items())}")

            # Fallback rate
            fb = pstats.get("fallback_rate", {})
            if fb.get("total_v2_chunks", 0) > 0:
                print(f"  Fallback rate: {fb['fallback_rate']*100:.1f}%")

    print("\n" + "=" * 80 + "\n")


def save_validation_report(stats: Dict, output_path: Path):
    """Save validation report to JSON file

    Args:
        stats: Statistics dictionary
        output_path: Output file path
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    logger.info(f"Validation report saved: {output_path}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Validate chunking quality after migration"
    )

    parser.add_argument(
        "--profile",
        type=str,
        choices=config.AVAILABLE_PROFILES + ["all"],
        default="all",
        help="Profile to validate (default: all)"
    )

    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Show detailed statistics"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Save report to JSON file"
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

    # Initialize vectorstore
    logger.info("Initializing vectorstore...")
    try:
        embedding_manager = EmbeddingManager()
        vectorstore = create_vectorstore_manager(embedding_manager)
    except Exception as e:
        logger.error(f"Failed to initialize vectorstore: {e}")
        sys.exit(1)

    # Get collection stats
    collection_stats = vectorstore.get_collection_stats()
    logger.info(f"Collection: {collection_stats['document_count']} total chunks")

    # Determine profiles to analyze
    if args.profile == "all":
        profiles = config.AVAILABLE_PROFILES
    else:
        profiles = [args.profile]

    # Analyze collection
    logger.info("Analyzing collection...")

    stats = {
        "timestamp": vectorstore.get_collection_stats().get("last_update", "unknown"),
        "collection": config.CHROMA_COLLECTION_NAME,
        "overall": {},
        "per_profile": {}
    }

    # Overall statistics
    all_chunks = get_all_chunks(vectorstore)
    stats["overall"] = {
        "total_chunks": len(all_chunks),
        "chunk_sizes": analyze_chunk_sizes(all_chunks),
        "versions": analyze_version_breakdown(all_chunks),
        "chunk_types": analyze_chunk_types(all_chunks),
        "structures": analyze_structure_types(all_chunks),
        "fallback_rate": analyze_fallback_rate(all_chunks)
    }

    # Per-profile statistics
    stats["per_profile"] = analyze_per_profile(vectorstore, profiles)

    # Print report
    print_validation_report(stats, detailed=args.detailed)

    # Save to file if requested
    if args.output:
        save_validation_report(stats, args.output)

    logger.info("Validation complete!")


if __name__ == "__main__":
    main()
