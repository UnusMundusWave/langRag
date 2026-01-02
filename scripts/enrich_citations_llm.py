"""Enrich source_citations.json using LLM extraction.

For entries with missing author or truncated titles, extracts first pages
from the source document and uses LLM to get proper metadata.

Usage:
    # Dry run (preview only)
    python scripts/enrich_citations_llm.py --corpus "D:/Resultats/astro" --dry-run

    # Execute enrichment
    python scripts/enrich_citations_llm.py --corpus "D:/Resultats/astro"

    # Force re-process all entries (even complete ones)
    python scripts/enrich_citations_llm.py --corpus "D:/Resultats/astro" --force-all
"""
import argparse
import json
import logging
import sys
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

# Add parent path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Citation JSON path
CITATIONS_FILE = config.PROJECT_ROOT / "config" / "source_citations.json"

# Supported file extensions
SUPPORTED_EXTENSIONS = {".pdf", ".epub", ".txt", ".md", ".docx"}


def load_citations() -> Dict:
    """Load source_citations.json"""
    if CITATIONS_FILE.exists():
        with open(CITATIONS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {"version": "1.0", "sources": {}}


def save_citations(data: Dict) -> None:
    """Save source_citations.json"""
    with open(CITATIONS_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved citations to {CITATIONS_FILE}")


def needs_enrichment(entry: Dict) -> bool:
    """Check if entry needs LLM enrichment.

    Returns True if:
    - author is null
    - title contains "..." (truncated)
    - short_title contains "..."
    - default_citation contains "..."
    """
    if entry.get("author") is None:
        return True

    title = entry.get("title", "")
    short_title = entry.get("short_title", "")
    citation = entry.get("default_citation", "")

    # Check for truncation markers
    if "..." in title or "..." in short_title or "..." in citation:
        return True

    # Check for very short titles (likely truncated)
    if len(title) < 10:
        return True

    return False


def find_markdown_file(source_key: str, corpus_path: Path) -> Optional[Path]:
    """Find pre-converted markdown file in converted_md directory.

    Args:
        source_key: The key from source_citations.json (filename stem)
        corpus_path: Path to corpus directory

    Returns:
        Path to markdown file or None if not found
    """
    md_dir = corpus_path / "converted_md"
    if not md_dir.exists():
        return None

    # Try exact match
    candidate = md_dir / f"{source_key}.md"
    if candidate.exists():
        return candidate

    # Try partial match (for truncated keys)
    for f in md_dir.glob("*.md"):
        if f.stem.startswith(source_key[:30]) or source_key.startswith(f.stem[:30]):
            return f

    return None


def find_source_file(source_key: str, corpus_path: Path) -> Optional[Path]:
    """Find the source file matching a citation key.

    Args:
        source_key: The key from source_citations.json (filename stem)
        corpus_path: Path to corpus directory

    Returns:
        Path to the file or None if not found
    """
    # Try exact match first
    for ext in SUPPORTED_EXTENSIONS:
        candidate = corpus_path / f"{source_key}{ext}"
        if candidate.exists():
            return candidate

    # Try partial match (for truncated keys)
    for ext in SUPPORTED_EXTENSIONS:
        for f in corpus_path.glob(f"*{ext}"):
            if f.stem.startswith(source_key[:30]) or source_key.startswith(f.stem[:30]):
                return f

    # Search in subdirectories
    for ext in SUPPORTED_EXTENSIONS:
        matches = list(corpus_path.glob(f"**/{source_key}{ext}"))
        if matches:
            return matches[0]

        # Partial match in subdirs
        for f in corpus_path.glob(f"**/*{ext}"):
            if f.stem.startswith(source_key[:30]) or source_key.startswith(f.stem[:30]):
                return f

    return None


def extract_first_pages_pdf(pdf_path: Path, max_chars: int = 6000) -> str:
    """Extract text from first pages of PDF.

    Args:
        pdf_path: Path to PDF file
        max_chars: Maximum characters to extract

    Returns:
        Extracted text
    """
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(pdf_path))

        text = ""
        for i in range(min(5, len(reader.pages))):  # First 5 pages
            try:
                page_text = reader.pages[i].extract_text()
                if page_text:
                    text += page_text + "\n\n"
                if len(text) > max_chars:
                    break
            except Exception:
                continue

        return text[:max_chars]

    except Exception as e:
        logger.warning(f"Error extracting PDF {pdf_path}: {e}")
        return ""


def extract_first_pages_epub(epub_path: Path, max_chars: int = 6000) -> str:
    """Extract text from first pages of EPUB.

    Args:
        epub_path: Path to EPUB file
        max_chars: Maximum characters to extract

    Returns:
        Extracted text
    """
    try:
        import ebooklib
        from ebooklib import epub
        from bs4 import BeautifulSoup

        book = epub.read_epub(str(epub_path))

        text = ""
        for item in book.get_items():
            if item.get_type() == ebooklib.ITEM_DOCUMENT:
                soup = BeautifulSoup(item.get_content(), 'html.parser')
                page_text = soup.get_text(separator='\n', strip=True)
                text += page_text + "\n\n"
                if len(text) > max_chars:
                    break

        return text[:max_chars]

    except Exception as e:
        logger.warning(f"Error extracting EPUB {epub_path}: {e}")
        return ""


def extract_first_pages_text(file_path: Path, max_chars: int = 6000) -> str:
    """Extract text from beginning of text file (MD, TXT).

    Args:
        file_path: Path to text file
        max_chars: Maximum characters to extract

    Returns:
        Extracted text
    """
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read(max_chars)
    except Exception as e:
        logger.warning(f"Error reading {file_path}: {e}")
        return ""


def extract_first_pages(file_path: Path) -> str:
    """Extract first pages from any supported document.

    Args:
        file_path: Path to document

    Returns:
        Extracted text
    """
    ext = file_path.suffix.lower()

    if ext == ".pdf":
        return extract_first_pages_pdf(file_path)
    elif ext == ".epub":
        return extract_first_pages_epub(file_path)
    elif ext in [".md", ".txt"]:
        return extract_first_pages_text(file_path)
    else:
        return extract_first_pages_text(file_path)


def extract_metadata_llm(llm_client, text: str, filename: str) -> Dict[str, Optional[str]]:
    """Use LLM to extract proper metadata from document text.

    Args:
        llm_client: LLM client instance
        text: First pages text
        filename: Original filename (for context)

    Returns:
        {"title": str, "author": str, "year": str|None}
    """
    prompt = f"""Tu dois extraire les métadonnées bibliographiques d'un document.

NOM DU FICHIER: {filename}

TEXTE DES PREMIÈRES PAGES:
{text[:5000]}

---

RÈGLES STRICTES:
1. Extrais le TITRE du livre. Si pas de titre clair dans le texte, utilise le nom de fichier comme titre.
2. Extrais l'AUTEUR. Si pas dans le texte, déduis-le du contexte ou du style.
3. Extrais l'ANNÉE si disponible.

AUTEURS CONNUS (utilise ces noms exacts):
- Les Rougon-Macquart, romans français classiques du 19e siècle: Émile Zola
- Livres d'astrologie karmique de Schulman: Martin Schulman
- Encyclopédie d'astrologie Parker: Derek Parker, Julia Parker
- Livres astrologiques de Stephen Arroyo: Stephen Arroyo
- Livres astrologiques de Robert Hand: Robert Hand
- Livres astrologiques de Liz Greene: Liz Greene

TITRES CLASSIQUES FRANÇAIS (cycle Rougon-Macquart):
- La Terre, La Curée, Nana, Germinal, L'Œuvre, Le Rêve, Le Ventre de Paris,
  La Fortune des Rougon, Son Excellence Eugène Rougon, La Débâcle, Le Docteur Pascal
  → Tous par Émile Zola

RÉPONDS UNIQUEMENT avec ce JSON (pas de texte avant/après):
{{"title": "Le Titre", "author": "Prénom Nom", "year": "1890", "publisher": null}}

NE LAISSE PAS title OU author NULL - utilise le nom de fichier comme fallback pour le titre.
"""

    try:
        response = llm_client.generate(prompt, temperature=0.1, max_tokens=500)

        # Clean response
        response = response.strip()
        if response.startswith("```"):
            response = re.sub(r'^```json?\s*', '', response)
            response = re.sub(r'\s*```$', '', response)

        # Find JSON in response
        json_match = re.search(r'\{[^}]+\}', response, re.DOTALL)
        if json_match:
            response = json_match.group()

        data = json.loads(response)
        return {
            "title": data.get("title"),
            "author": data.get("author"),
            "year": data.get("year"),
            "publisher": data.get("publisher")
        }

    except json.JSONDecodeError as e:
        logger.warning(f"LLM response not valid JSON: {e}")
        logger.debug(f"Response was: {response[:200]}")
        # Try fallback for known works
        return fallback_metadata(filename)
    except Exception as e:
        logger.warning(f"LLM extraction error: {e}")
        return fallback_metadata(filename)


def fallback_metadata(filename: str) -> Dict[str, Optional[str]]:
    """Fallback metadata extraction for known works.

    Args:
        filename: Source filename

    Returns:
        Metadata dict with best guess
    """
    # Clean filename
    name = filename.replace("_", " ").replace("-", " ")
    name = re.sub(r'\s*\(.*?\)\s*', '', name)  # Remove (Z-Library) etc
    name = name.strip()

    # Known Zola titles (Rougon-Macquart)
    zola_titles = {
        "La Terre": 1887, "La Curée": 1872, "Nana": 1880, "Germinal": 1885,
        "L'Œuvre": 1886, "Le Rêve": 1888, "Le Ventre de Paris": 1873,
        "La Fortune des Rougon": 1871, "Son Excellence Eugène Rougon": 1876,
        "La Débâcle": 1892, "Le Docteur Pascal": 1893, "L'Argent": 1891,
        "Au bonheur des dames": 1883, "La joie de vivre": 1884,
        "La faute de l'abbé Mouret": 1875, "La conquête de Plassans": 1874,
        "Une page d'amour": 1878, "Pot-bouille": 1882, "L Œuvre": 1886,
        "La Bête Humaine": 1890
    }

    for title, year in zola_titles.items():
        if title.lower().replace("'", " ").replace("'", " ") in name.lower().replace("'", " ").replace("'", " "):
            return {
                "title": title,
                "author": "Émile Zola",
                "year": str(year),
                "publisher": None
            }

    # Known astrology authors by keyword
    astro_keywords = {
        "Karmic Astrology": ("Martin Schulman", None),
        "Parker": ("Derek Parker, Julia Parker", None),
        "Arroyo": ("Stephen Arroyo", None),
        "Robert Hand": ("Robert Hand", None),
        "Dane Rudhyar": ("Dane Rudhyar", None),
    }

    for keyword, (author, year) in astro_keywords.items():
        if keyword.lower() in name.lower():
            return {
                "title": name,
                "author": author,
                "year": year,
                "publisher": None
            }

    # Default: use filename as title
    return {"title": name, "author": None, "year": None, "publisher": None}


def generate_citation(title: str, author: str, year: str = None) -> Tuple[str, str]:
    """Generate short_title and default_citation.

    Args:
        title: Full title
        author: Full author name
        year: Publication year (optional)

    Returns:
        (short_title, default_citation)
    """
    # Generate short title
    short_title = title

    # Remove common prefixes
    for prefix in ["L'", "La ", "Le ", "Les ", "The ", "A ", "An "]:
        if short_title.startswith(prefix):
            short_title = short_title[len(prefix):]
            break

    # Truncate at subtitle markers
    for marker in [":", " - ", " – ", " — ", " ("]:
        if marker in short_title:
            short_title = short_title.split(marker)[0].strip()

    # Limit length
    if len(short_title) > 40:
        short_title = short_title[:37] + "..."

    # Generate author short form
    author_short = ""
    if author:
        parts = author.split()
        if "and" in author.lower() or "," in author or "&" in author:
            # Multiple authors - use first author et al.
            first_author = author.split(",")[0].split(" and ")[0].split(" & ")[0].strip()
            parts = first_author.split()
            if len(parts) >= 2:
                author_short = f"{parts[0][0]}. {parts[-1]} et al."
            else:
                author_short = first_author
        elif len(parts) >= 2:
            author_short = f"{parts[0][0]}. {parts[-1]}"
        else:
            author_short = author

    # Generate citation
    if author_short:
        if year:
            default_citation = f"{short_title} ({author_short}, {year})"
        else:
            default_citation = f"{short_title} ({author_short})"
    else:
        if year:
            default_citation = f"{short_title} ({year})"
        else:
            default_citation = short_title

    return short_title, default_citation


def main():
    parser = argparse.ArgumentParser(
        description="Enrich source_citations.json using LLM extraction"
    )

    parser.add_argument(
        "--corpus",
        type=str,
        required=True,
        help="Path to corpus directory"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview changes without saving"
    )

    parser.add_argument(
        "--force-all",
        action="store_true",
        help="Re-process all entries, not just incomplete ones"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of entries to process (0 = all)"
    )

    args = parser.parse_args()

    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        logger.error(f"Corpus path does not exist: {corpus_path}")
        sys.exit(1)

    # Initialize LLM
    try:
        from src.core.llm_client import LMStudioClient
        llm = LMStudioClient()
        llm.test_connection()
        logger.info("LLM client initialized")
    except Exception as e:
        logger.error(f"Could not initialize LLM: {e}")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("ENRICH CITATIONS WITH LLM")
    logger.info("=" * 60)
    logger.info(f"Corpus: {corpus_path}")
    logger.info(f"Dry run: {args.dry_run}")
    logger.info(f"Force all: {args.force_all}")
    logger.info("=" * 60)

    # Load citations
    citations = load_citations()
    total_entries = len(citations.get("sources", {}))
    logger.info(f"Total entries: {total_entries}")

    # Find entries needing enrichment
    to_enrich = []
    for key, entry in citations["sources"].items():
        if args.force_all or needs_enrichment(entry):
            to_enrich.append(key)

    logger.info(f"Entries to enrich: {len(to_enrich)}")

    if args.limit > 0:
        to_enrich = to_enrich[:args.limit]
        logger.info(f"Limited to: {len(to_enrich)}")

    # Process each entry
    enriched = 0
    failed = 0
    skipped = 0

    for key in to_enrich:
        entry = citations["sources"][key]
        logger.info(f"\nProcessing: {key[:50]}...")

        # Try markdown file first (better quality)
        md_file = find_markdown_file(key, corpus_path)
        if md_file:
            logger.info(f"  Found MD: {md_file.name}")
            text = extract_first_pages_text(md_file)
            source_name = md_file.stem
        else:
            # Fall back to original source file
            source_file = find_source_file(key, corpus_path)
            if not source_file:
                logger.warning(f"  Source file not found, skipping")
                skipped += 1
                continue
            logger.info(f"  Found: {source_file.name}")
            text = extract_first_pages(source_file)
            source_name = source_file.name

        if not text or len(text) < 100:
            logger.warning(f"  Could not extract text, skipping")
            skipped += 1
            continue

        logger.info(f"  Extracted {len(text)} chars")

        # Use LLM to extract metadata
        metadata = extract_metadata_llm(llm, text, source_name)

        if not metadata.get("title"):
            logger.warning(f"  LLM could not extract title")
            failed += 1
            continue

        # Update entry
        old_title = entry.get("title", "")
        old_author = entry.get("author", "")

        new_title = metadata["title"]
        new_author = metadata.get("author")
        year = metadata.get("year")

        short_title, default_citation = generate_citation(new_title, new_author, year)

        entry["title"] = new_title
        entry["author"] = new_author
        entry["short_title"] = short_title
        entry["default_citation"] = default_citation

        if year:
            entry["year"] = year
        if metadata.get("publisher"):
            entry["publisher"] = metadata["publisher"]

        logger.info(f"  Title: {old_title[:30]}... -> {new_title[:50]}")
        logger.info(f"  Author: {old_author} -> {new_author}")
        logger.info(f"  Citation: {default_citation}")

        enriched += 1

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("ENRICHMENT SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Entries processed: {len(to_enrich)}")
    logger.info(f"Successfully enriched: {enriched}")
    logger.info(f"Failed (LLM error): {failed}")
    logger.info(f"Skipped (no source): {skipped}")

    if args.dry_run:
        logger.info("\nDRY RUN - No changes saved")
    else:
        save_citations(citations)
        logger.info(f"\nSaved to {CITATIONS_FILE}")

    logger.info("=" * 60)


if __name__ == "__main__":
    main()
