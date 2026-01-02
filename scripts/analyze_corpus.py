"""Preprocessing script: Analyze corpus and generate chunking configurations

This script scans a directory of documents and uses LLM analysis to generate
optimal chunking configurations for each document. Configurations are saved
to data/chunking_configs/{profile}/ for later use during ingestion.

Usage:
    python scripts/analyze_corpus.py \\
        --input data/raw/astrology \\
        --profile astrologer \\
        --workers 4 \\
        --batch-size 100

Features:
- Parallel LLM analysis with ThreadPoolExecutor
- Progress tracking and statistics
- Automatic fallback to profile defaults on errors
- Skip already-analyzed documents (unless --force)
- Analysis report generation (JSON)
"""

import argparse
import logging
import json
from pathlib import Path
from typing import List, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import time
import sys

# Add parent path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.llm_analyzer import LLMDocumentAnalyzer
from src.ingestion.chunk_config import ChunkConfig, get_config_filename
from config.config import config

logger = logging.getLogger(__name__)


# Supported document formats
SUPPORTED_FORMATS = {".pdf", ".txt", ".md", ".epub"}


def scan_documents(input_dir: Path) -> List[Path]:
    """Scan directory for supported document formats

    Args:
        input_dir: Directory containing documents

    Returns:
        List of document paths (PDF, TXT, MD, EPUB)
    """
    documents = []

    for file_path in input_dir.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_FORMATS:
            documents.append(file_path)

    logger.info(f"Found {len(documents)} documents in {input_dir}")
    return sorted(documents)


def analyze_single_document(
    doc_path: Path,
    profile: str,
    output_dir: Path,
    analyzer: LLMDocumentAnalyzer,
    force: bool
) -> Tuple[str, bool, bool]:
    """Analyze a single document and save config

    Args:
        doc_path: Path to document
        profile: Target profile
        output_dir: Output directory for configs
        analyzer: LLMDocumentAnalyzer instance
        force: Re-analyze even if config exists

    Returns:
        Tuple of (status, success, fallback_used)
        - status: "success", "error", "skipped"
        - success: True if analysis succeeded
        - fallback_used: True if profile defaults used
    """
    config_filename = get_config_filename(doc_path)
    config_path = output_dir / config_filename

    # Skip if config exists (unless --force)
    if config_path.exists() and not force:
        logger.debug(f"Skipping {doc_path.name} (config exists)")
        return ("skipped", True, False)

    try:
        # Analyze document
        chunk_config = analyzer.analyze_document(doc_path, profile)

        # Save config
        chunk_config.save(config_path)

        status = "success"
        fallback_used = chunk_config.fallback_used

        logger.debug(
            f"✓ {doc_path.name}: {chunk_config.chunk_size_tokens} tokens, "
            f"{chunk_config.chunk_type}, {chunk_config.structure}"
            f"{' (fallback)' if fallback_used else ''}"
        )

        return (status, True, fallback_used)

    except Exception as e:
        logger.error(f"✗ {doc_path.name}: {e}", exc_info=True)
        return ("error", False, False)


def analyze_corpus_batch(
    input_dir: Path,
    profile: str,
    output_dir: Path,
    batch_size: int,
    workers: int,
    force: bool
) -> Dict:
    """Analyze entire corpus with parallel workers

    Args:
        input_dir: Directory containing documents
        profile: Target profile
        output_dir: Output directory for configs
        batch_size: Progress logging interval
        workers: Number of parallel LLM workers
        force: Re-analyze even if configs exist

    Returns:
        Statistics dict with counts and timing
    """
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Scan documents
    documents = scan_documents(input_dir)

    if not documents:
        logger.warning(f"No documents found in {input_dir}")
        return {"total": 0, "analyzed": 0, "errors": 0, "skipped": 0}

    # Initialize analyzer
    analyzer = LLMDocumentAnalyzer()

    # Statistics
    stats = {
        "total": len(documents),
        "analyzed": 0,
        "errors": 0,
        "skipped": 0,
        "fallback_count": 0,
        "start_time": datetime.now().isoformat(),
        "profile": profile,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir)
    }

    start_time = time.time()
    processed = 0

    logger.info(
        f"Starting analysis: {len(documents)} documents, "
        f"{workers} workers, profile={profile}"
    )

    # Process with ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as executor:
        # Submit all tasks
        futures = {
            executor.submit(
                analyze_single_document,
                doc_path,
                profile,
                output_dir,
                analyzer,
                force
            ): doc_path
            for doc_path in documents
        }

        # Process results as they complete
        for future in as_completed(futures):
            doc_path = futures[future]

            try:
                status, success, fallback_used = future.result()

                if status == "success":
                    stats["analyzed"] += 1
                    if fallback_used:
                        stats["fallback_count"] += 1
                elif status == "error":
                    stats["errors"] += 1
                elif status == "skipped":
                    stats["skipped"] += 1

                processed += 1

                # Log progress every batch_size documents
                if processed % batch_size == 0:
                    elapsed = time.time() - start_time
                    rate = processed / elapsed
                    remaining = (len(documents) - processed) / rate if rate > 0 else 0

                    logger.info(
                        f"Progress: {processed}/{len(documents)} "
                        f"({100*processed/len(documents):.1f}%) - "
                        f"{rate:.1f} docs/s - "
                        f"ETA: {remaining/60:.1f} min"
                    )

            except Exception as e:
                logger.error(f"Future failed for {doc_path}: {e}")
                stats["errors"] += 1
                processed += 1

    # Final timing
    stats["duration_seconds"] = time.time() - start_time
    stats["end_time"] = datetime.now().isoformat()
    stats["avg_time_per_doc"] = stats["duration_seconds"] / len(documents)

    return stats


def save_analysis_report(stats: Dict, output_dir: Path):
    """Save analysis statistics to JSON report

    Args:
        stats: Statistics dictionary
        output_dir: Output directory for report
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = output_dir / f"analysis_report_{timestamp}.json"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    logger.info(f"Analysis report saved: {report_path}")


def print_summary(stats: Dict):
    """Print analysis summary to console

    Args:
        stats: Statistics dictionary
    """
    print("\n" + "="*80)
    print("  CORPUS ANALYSIS SUMMARY")
    print("="*80)
    print(f"\nProfile: {stats['profile']}")
    print(f"Input: {stats['input_dir']}")
    print(f"Output: {stats['output_dir']}")
    print(f"\nResults:")
    print(f"  Total documents: {stats['total']}")
    print(f"  Analyzed: {stats['analyzed']}")
    print(f"  Skipped (existing configs): {stats['skipped']}")
    print(f"  Errors: {stats['errors']}")
    print(f"  Fallback used: {stats['fallback_count']} ({100*stats['fallback_count']/max(stats['analyzed'],1):.1f}%)")
    print(f"\nPerformance:")
    print(f"  Duration: {stats['duration_seconds']/60:.1f} minutes")
    print(f"  Avg time per doc: {stats['avg_time_per_doc']:.2f}s")
    print(f"  Throughput: {stats['total']/stats['duration_seconds']:.2f} docs/s")
    print("\n" + "="*80 + "\n")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Analyze corpus and generate chunking configurations"
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Directory containing documents"
    )

    parser.add_argument(
        "--profile",
        type=str,
        required=True,
        choices=config.AVAILABLE_PROFILES,
        help="Target profile (astrologer, lawyer, etc.)"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Config cache directory (default: {config.CHUNKING_CONFIG_DIR})"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Progress logging interval (default: 100)"
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel LLM workers (default: 4)"
    )

    parser.add_argument(
        "--force",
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

    # Set output directory
    output_dir = args.output or (config.CHUNKING_CONFIG_DIR / args.profile)

    # Run analysis
    stats = analyze_corpus_batch(
        input_dir=args.input,
        profile=args.profile,
        output_dir=output_dir,
        batch_size=args.batch_size,
        workers=args.workers,
        force=args.force
    )

    # Save report
    save_analysis_report(stats, output_dir)

    # Print summary
    print_summary(stats)

    # Exit with error code if errors occurred
    if stats["errors"] > 0:
        logger.warning(f"{stats['errors']} errors occurred during analysis")
        sys.exit(1)

    logger.info("Analysis complete!")


if __name__ == "__main__":
    main()
