"""Document Quality Inspector

Inspects documents in DocStore to verify quality and detect issues.

Features:
- Show full document content
- Display statistics (chars, words, lines)
- Detect potential issues (too short, corrupted, etc.)
- List all documents with quality metrics

Usage:
    # Inspect specific document
    python scripts/inspect_document.py --doc-id doc_1337532982991214692_0_5b2e37cc

    # List all documents with quality metrics
    python scripts/inspect_document.py --list

    # List documents by profile
    python scripts/inspect_document.py --list --profile astrology

    # Show suspicious documents (< 1000 chars)
    python scripts/inspect_document.py --suspicious --min-chars 1000
"""
import argparse
import logging
import sys
from pathlib import Path
import json
from typing import List, Dict

# Add parent path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.docstore_manager import DocStoreManager

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def inspect_document(docstore: DocStoreManager, doc_id: str) -> None:
    """Inspect a specific document

    Args:
        docstore: DocStore manager
        doc_id: Document ID to inspect
    """
    doc = docstore.get_document(doc_id)

    if not doc:
        logger.error(f"Document not found: {doc_id}")
        return

    content = doc.get('content', '')
    metadata = doc.get('metadata', {})

    # Calculate statistics
    char_count = len(content)
    word_count = len(content.split())
    line_count = len(content.split('\n'))

    # Quality assessment
    issues = []
    if char_count < 100:
        issues.append("⚠️  VERY SHORT - Possibly corrupted")
    elif char_count < 1000:
        issues.append("⚠️  SHORT - May be incomplete")
    elif char_count < 5000:
        issues.append("ℹ️  Small document - Could be valid for short content")

    if word_count < 50:
        issues.append("⚠️  Very few words - Check content validity")

    # Display
    print("\n" + "="*80)
    print(f"📄 DOCUMENT INSPECTION: {doc_id}")
    print("="*80)

    print("\n📊 Statistics:")
    print(f"  Characters: {char_count:,}")
    print(f"  Words: {word_count:,}")
    print(f"  Lines: {line_count:,}")
    print(f"  Avg chars/line: {char_count/max(line_count, 1):.1f}")

    print("\n📝 Metadata:")
    for key, value in metadata.items():
        print(f"  {key}: {value}")

    if issues:
        print("\n⚠️  Quality Issues:")
        for issue in issues:
            print(f"  {issue}")

    print("\n📖 Content Preview (first 500 chars):")
    print("-" * 80)
    print(content[:500])
    if len(content) > 500:
        print(f"\n... ({len(content) - 500} more characters)")
    print("-" * 80)

    print("\n📖 Content Preview (last 500 chars):")
    print("-" * 80)
    print(content[-500:] if len(content) > 500 else content)
    print("-" * 80)

    print("\n" + "="*80)


def list_documents(
    docstore: DocStoreManager,
    profile: str = None,
    suspicious: bool = False,
    min_chars: int = 1000
) -> None:
    """List all documents with quality metrics

    Args:
        docstore: DocStore manager
        profile: Optional profile filter
        suspicious: Only show suspicious documents
        min_chars: Minimum character count for suspicious filter
    """
    # Scan all documents
    json_files = list(docstore.storage_dir.glob("*.json"))
    logger.info(f"Scanning {len(json_files)} documents...")

    documents = []

    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                doc_data = json.load(f)

            doc_profile = doc_data.get('metadata', {}).get('profile', 'unknown')
            doc_id = doc_data.get('doc_id', 'unknown')
            source = doc_data.get('metadata', {}).get('source', 'unknown')
            content = doc_data.get('content', '')

            # Filter by profile
            if profile and doc_profile != profile:
                continue

            char_count = len(content)
            word_count = len(content.split())

            # Filter suspicious
            if suspicious and char_count >= min_chars:
                continue

            documents.append({
                'doc_id': doc_id,
                'profile': doc_profile,
                'source': Path(source).name,
                'char_count': char_count,
                'word_count': word_count,
                'quality': 'OK' if char_count >= 5000 else ('SHORT' if char_count >= 1000 else 'VERY SHORT')
            })

        except Exception as e:
            logger.error(f"Error reading {json_file}: {e}")

    # Sort by character count (ascending)
    documents.sort(key=lambda d: d['char_count'])

    # Display
    print("\n" + "="*100)
    print("📚 DOCUMENT QUALITY REPORT")
    print("="*100)
    print(f"\nTotal documents: {len(documents)}")

    if suspicious:
        print(f"Showing only documents < {min_chars} chars")

    print("\n{:<45} {:<20} {:<12} {:>10} {:>10}".format(
        "Doc ID", "Source", "Profile", "Chars", "Quality"
    ))
    print("-" * 100)

    for doc in documents:
        source_truncated = doc['source'][:18] + '...' if len(doc['source']) > 20 else doc['source']

        # Color quality
        quality_symbol = {
            'OK': '✅',
            'SHORT': '⚠️ ',
            'VERY SHORT': '🔴'
        }.get(doc['quality'], '❓')

        print("{:<45} {:<20} {:<12} {:>10,} {:>3} {}".format(
            doc['doc_id'][:43] + '...',
            source_truncated,
            doc['profile'],
            doc['char_count'],
            quality_symbol,
            doc['quality']
        ))

    # Summary statistics
    print("\n" + "="*100)
    print("📊 SUMMARY")
    print("="*100)

    total_chars = sum(d['char_count'] for d in documents)
    avg_chars = total_chars / len(documents) if documents else 0

    quality_counts = {
        'OK': len([d for d in documents if d['quality'] == 'OK']),
        'SHORT': len([d for d in documents if d['quality'] == 'SHORT']),
        'VERY SHORT': len([d for d in documents if d['quality'] == 'VERY SHORT'])
    }

    print(f"Total characters: {total_chars:,}")
    print(f"Average chars/doc: {avg_chars:,.0f}")
    print(f"\nQuality Distribution:")
    print(f"  ✅ OK (≥5,000 chars): {quality_counts['OK']}")
    print(f"  ⚠️  SHORT (1,000-4,999 chars): {quality_counts['SHORT']}")
    print(f"  🔴 VERY SHORT (<1,000 chars): {quality_counts['VERY SHORT']}")

    if quality_counts['VERY SHORT'] > 0:
        print(f"\n⚠️  WARNING: {quality_counts['VERY SHORT']} documents are suspiciously short!")
        print("   Consider inspecting them with: python scripts/inspect_document.py --doc-id <DOC_ID>")

    print("="*100)


def main():
    """Main inspection function"""
    parser = argparse.ArgumentParser(
        description="Inspect document quality in DocStore"
    )

    parser.add_argument(
        "--doc-id",
        type=str,
        help="Specific document ID to inspect"
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="List all documents with quality metrics"
    )

    parser.add_argument(
        "--profile",
        type=str,
        help="Filter by profile"
    )

    parser.add_argument(
        "--suspicious",
        action="store_true",
        help="Show only suspicious documents (< min-chars)"
    )

    parser.add_argument(
        "--min-chars",
        type=int,
        default=1000,
        help="Minimum character count for suspicious filter (default: 1000)"
    )

    args = parser.parse_args()

    # Initialize DocStore
    docstore = DocStoreManager(config.DOCSTORE_DIR)

    if args.doc_id:
        # Inspect specific document
        inspect_document(docstore, args.doc_id)

    elif args.list:
        # List all documents
        list_documents(docstore, args.profile, args.suspicious, args.min_chars)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
