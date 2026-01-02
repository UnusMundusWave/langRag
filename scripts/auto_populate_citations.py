"""Auto-populate source_citations.json from corpus directory.

Scans a directory for documents (PDF, EPUB, etc.) and extracts
title/author metadata to generate citation entries.

Usage:
    # Dry run (preview only)
    python scripts/auto_populate_citations.py --corpus "D:/Resultats/astro" --dry-run

    # Execute update
    python scripts/auto_populate_citations.py --corpus "D:/Resultats/astro"

    # With LLM extraction for missing metadata
    python scripts/auto_populate_citations.py --corpus "D:/Resultats/astro" --use-llm
"""
import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

# Add parent path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.metadata_extractor import MetadataExtractor
from config.config import config

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Supported file extensions
SUPPORTED_EXTENSIONS = {".pdf", ".epub", ".txt", ".md", ".docx"}

# Citation JSON path
CITATIONS_FILE = config.PROJECT_ROOT / "config" / "source_citations.json"


def load_existing_citations() -> Dict:
    """Load existing source_citations.json"""
    if CITATIONS_FILE.exists():
        with open(CITATIONS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {"version": "1.0", "sources": {}}


def save_citations(data: Dict) -> None:
    """Save source_citations.json"""
    with open(CITATIONS_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved citations to {CITATIONS_FILE}")


def generate_short_title(title: str) -> str:
    """Generate a short title for citations.

    Args:
        title: Full title

    Returns:
        Short title (max 30 chars)
    """
    if not title:
        return "Unknown"

    # Remove common prefixes
    prefixes = ["L'", "La ", "Le ", "Les ", "The ", "A ", "An "]
    short = title
    for prefix in prefixes:
        if short.startswith(prefix):
            short = short[len(prefix):]
            break

    # Truncate at first punctuation or 30 chars
    for char in [",", ":", "-", "("]:
        if char in short:
            short = short.split(char)[0].strip()

    if len(short) > 30:
        short = short[:27] + "..."

    return short.strip()


def generate_author_short(author: str) -> str:
    """Generate short author format (First Initial. Last).

    Args:
        author: Full author name

    Returns:
        Short format like "S. Chermet-Carroy"
    """
    if not author:
        return ""

    parts = author.split()
    if len(parts) >= 2:
        first_initial = parts[0][0] + "."
        last_name = parts[-1]
        return f"{first_initial} {last_name}"
    return author


def scan_corpus_directory(corpus_path: Path) -> List[Path]:
    """Scan directory for supported documents.

    Args:
        corpus_path: Path to corpus directory

    Returns:
        List of document paths
    """
    documents = []

    for ext in SUPPORTED_EXTENSIONS:
        documents.extend(corpus_path.glob(f"*{ext}"))
        documents.extend(corpus_path.glob(f"**/*{ext}"))  # Subdirectories

    # Remove duplicates and sort
    documents = sorted(set(documents))
    logger.info(f"Found {len(documents)} documents in {corpus_path}")

    return documents


def create_citation_entry(
    file_path: Path,
    metadata: Dict[str, Optional[str]]
) -> Dict:
    """Create a citation entry for a document.

    Args:
        file_path: Path to document
        metadata: Extracted metadata {"title", "author"}

    Returns:
        Citation entry dict
    """
    title = metadata.get("title") or file_path.stem
    author = metadata.get("author")

    short_title = generate_short_title(title)
    author_short = generate_author_short(author) if author else ""

    if author_short:
        default_citation = f"{short_title} ({author_short})"
    else:
        default_citation = short_title

    entry = {
        "title": title,
        "author": author,
        "short_title": short_title,
        "default_citation": default_citation,
        "chapters": []  # Could be populated later
    }

    return entry


def get_source_key(file_path: Path) -> str:
    """Get the source key (filename stem) used in Qdrant metadata.

    This must match what's stored in the 'source' field during ingestion.

    Args:
        file_path: Path to document

    Returns:
        Source key string
    """
    return file_path.stem


def main():
    parser = argparse.ArgumentParser(
        description="Auto-populate source_citations.json from corpus"
    )

    parser.add_argument(
        "--corpus",
        type=str,
        required=True,
        help="Path to corpus directory (e.g., D:/Resultats/astro)"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview changes without saving"
    )

    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Use LLM to extract metadata from document content"
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing entries"
    )

    args = parser.parse_args()

    # Convert corpus path
    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        logger.error(f"Corpus path does not exist: {corpus_path}")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("AUTO-POPULATE SOURCE CITATIONS")
    logger.info("=" * 60)
    logger.info(f"Corpus: {corpus_path}")
    logger.info(f"Dry run: {args.dry_run}")
    logger.info(f"Use LLM: {args.use_llm}")
    logger.info(f"Overwrite: {args.overwrite}")
    logger.info("=" * 60)

    # Initialize extractor
    llm_client = None
    if args.use_llm:
        try:
            from src.core.llm_client import LMStudioClient
            llm_client = LMStudioClient()
            llm_client.test_connection()
            logger.info("LLM client initialized for metadata extraction")
        except Exception as e:
            logger.warning(f"Could not initialize LLM: {e}")
            llm_client = None

    extractor = MetadataExtractor(llm_client=llm_client)

    # Load existing citations
    citations = load_existing_citations()
    existing_count = len(citations.get("sources", {}))
    logger.info(f"Existing citations: {existing_count}")

    # Scan corpus
    documents = scan_corpus_directory(corpus_path)

    # Process each document
    added = 0
    skipped = 0
    updated = 0

    for doc_path in documents:
        source_key = get_source_key(doc_path)

        # Check if already exists
        if source_key in citations["sources"]:
            if args.overwrite:
                logger.debug(f"Updating: {source_key}")
            else:
                logger.debug(f"Skipping (exists): {source_key}")
                skipped += 1
                continue

        # Extract metadata
        logger.info(f"Processing: {doc_path.name}")
        try:
            metadata = extractor.extract(doc_path)
        except Exception as e:
            logger.warning(f"Failed to extract metadata: {e}")
            metadata = {"title": None, "author": None}

        # Create citation entry
        entry = create_citation_entry(doc_path, metadata)

        # Add to citations
        if source_key in citations["sources"]:
            citations["sources"][source_key] = entry
            updated += 1
            logger.info(f"  Updated: {entry['default_citation']}")
        else:
            citations["sources"][source_key] = entry
            added += 1
            logger.info(f"  Added: {entry['default_citation']}")

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Documents processed: {len(documents)}")
    logger.info(f"New entries added: {added}")
    logger.info(f"Entries updated: {updated}")
    logger.info(f"Entries skipped: {skipped}")
    logger.info(f"Total entries: {len(citations['sources'])}")

    if args.dry_run:
        logger.info("\nDRY RUN - No changes saved")
        logger.info("\nPreview of new entries:")
        for key, entry in list(citations["sources"].items())[-5:]:
            logger.info(f"  {key[:40]}... -> {entry['default_citation']}")
    else:
        save_citations(citations)
        logger.info(f"\nSaved to {CITATIONS_FILE}")

    logger.info("=" * 60)


if __name__ == "__main__":
    main()
