"""Document Preprocessor: Convert all formats to Markdown

Normalizes PDF, EPUB, DOCX, TXT to structured Markdown for optimal RAG chunking.

Features:
- Format-specific converters with structure preservation
- Pandoc fallback for robust conversion
- OCR fallback for image-heavy PDFs
- Metadata enrichment
- UTF-8 handling

Dependencies:
    pip install pymupdf4llm beautifulsoup4 python-docx pytesseract Pillow
    choco install pandoc  # Windows
    brew install pandoc   # macOS
    apt install pandoc    # Linux
"""
import logging
import re
import subprocess
import zipfile
from pathlib import Path
from typing import Optional, Dict
from datetime import datetime
import sys

logger = logging.getLogger(__name__)


class DocumentPreprocessor:
    """Convert various document formats to Markdown"""

    SUPPORTED_FORMATS = {'.pdf', '.epub', '.docx', '.txt', '.md'}

    def __init__(self, output_dir: Optional[Path] = None):
        """Initialize preprocessor

        Args:
            output_dir: Directory for output MD files (default: same as input)
        """
        self.output_dir = output_dir
        logger.info("DocumentPreprocessor initialized")

    def preprocess_to_md(self, file_path: str) -> str:
        """Convert document to Markdown

        Args:
            file_path: Path to input document

        Returns:
            Path to output .md file

        Raises:
            ValueError: If format not supported
            FileNotFoundError: If input file missing
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        suffix = file_path.suffix.lower()

        if suffix not in self.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported format: {suffix}. Supported: {self.SUPPORTED_FORMATS}")

        # Determine output path
        output_dir = self.output_dir or file_path.parent
        output_path = output_dir / f"{file_path.stem}.md"

        logger.info(f"Converting {file_path.name} ({suffix}) → {output_path.name}")

        try:
            # Route to format-specific converter
            if suffix == '.pdf':
                markdown_content = self._convert_pdf(file_path)
            elif suffix == '.epub':
                markdown_content = self._convert_epub(file_path)
            elif suffix == '.docx':
                markdown_content = self._convert_docx(file_path)
            elif suffix == '.txt':
                markdown_content = self._convert_txt(file_path)
            elif suffix == '.md':
                # Already Markdown, just add metadata
                markdown_content = file_path.read_text(encoding='utf-8')
            else:
                # Should never reach here due to check above
                raise ValueError(f"Format {suffix} not handled")

            # Add metadata header
            enriched_content = self._add_metadata_header(
                content=markdown_content,
                source_file=file_path
            )

            # Write output
            output_path.write_text(enriched_content, encoding='utf-8')

            logger.info(f"[OK] Converted: {output_path} ({len(enriched_content)} chars)")
            return str(output_path)

        except Exception as e:
            logger.error(f"Conversion failed for {file_path.name}: {e}")
            # Try pandoc fallback (not for PDFs - pandoc cannot read PDFs)
            if suffix != '.pdf':
                try:
                    logger.info("Attempting pandoc fallback...")
                    return self._pandoc_fallback(file_path, output_path)
                except Exception as fallback_error:
                    logger.error(f"Pandoc fallback failed: {fallback_error}")
                    raise RuntimeError(f"All conversion methods failed: {e}") from e
            else:
                raise RuntimeError(f"PDF conversion failed: {e}") from e

    def _convert_pdf(self, file_path: Path) -> str:
        """Convert PDF to Markdown using pymupdf4llm

        Preserves tables, images, and structure.
        Falls back to OCR for image-heavy PDFs.
        """
        try:
            import pymupdf4llm

            logger.info(f"Converting PDF with pymupdf4llm: {file_path.name}")

            # Convert to markdown (pymupdf4llm handles tables and images)
            markdown_content = pymupdf4llm.to_markdown(str(file_path))

            # Check if content is sparse (might be image-heavy)
            if len(markdown_content.strip()) < 100:
                logger.warning("PDF appears image-heavy, attempting OCR fallback...")
                return self._pdf_ocr_fallback(file_path)

            return markdown_content

        except ImportError:
            logger.warning("pymupdf4llm not installed, using basic PyMuPDF fallback")
            return self._convert_pdf_basic(file_path)
        except Exception as e:
            logger.error(f"pymupdf4llm conversion failed: {e}")
            logger.warning("Attempting basic PyMuPDF text extraction...")
            try:
                return self._convert_pdf_basic(file_path)
            except Exception as basic_error:
                logger.error(f"Basic PDF extraction failed: {basic_error}")
                raise

    def _convert_pdf_basic(self, file_path: Path) -> str:
        """Basic PDF text extraction using PyMuPDF (fallback method)

        This is a simpler, more robust fallback when pymupdf4llm fails.
        """
        try:
            import fitz  # PyMuPDF

            logger.info(f"Converting PDF with basic PyMuPDF: {file_path.name}")

            doc = fitz.open(file_path)
            markdown_lines = []
            total_text_length = 0

            for page_num, page in enumerate(doc, start=1):
                # Get text from page
                text = page.get_text("text")

                if text.strip():
                    total_text_length += len(text)
                    markdown_lines.append(f"## Page {page_num}\n\n{text}\n")

            doc.close()

            # Check if content is sparse (might be image-heavy)
            if total_text_length < 100:
                logger.warning("PDF appears image-heavy, attempting OCR fallback...")
                try:
                    return self._pdf_ocr_fallback(file_path)
                except Exception as ocr_error:
                    logger.error(f"OCR fallback failed: {ocr_error}")
                    # If OCR fails but we have some text, return what we have
                    if markdown_lines:
                        logger.warning("Returning extracted text without OCR")
                        return "\n".join(markdown_lines)
                    # If no text at all, provide a placeholder
                    logger.warning(f"No text extracted from {file_path.name}, creating placeholder")
                    return f"# {file_path.stem}\n\n*This PDF appears to be image-based and could not be processed with OCR.*\n"

            return "\n".join(markdown_lines)

        except ImportError:
            logger.error("PyMuPDF not installed. Install with: pip install PyMuPDF")
            raise
        except Exception as e:
            logger.error(f"Basic PDF conversion failed: {e}")
            raise

    def _pdf_ocr_fallback(self, file_path: Path) -> str:
        """OCR fallback for image-based PDFs using Tesseract (parallel processing)"""
        try:
            import fitz  # PyMuPDF
            from PIL import Image
            import pytesseract
            import io
            import os
            from concurrent.futures import ThreadPoolExecutor, as_completed

            # Configure Tesseract paths for common installations
            self._configure_tesseract()

            logger.warning(f"PDF appears image-heavy, attempting OCR fallback (32 threads)...")

            doc = fitz.open(file_path)
            total_pages = len(doc)

            # Define OCR function for a single page
            def ocr_page(page_num: int) -> tuple:
                """OCR a single page and return (page_num, text)"""
                page = doc[page_num - 1]  # 0-indexed
                pix = page.get_pixmap(dpi=300)  # High DPI for OCR
                img_bytes = pix.tobytes("png")
                img = Image.open(io.BytesIO(img_bytes))
                text = pytesseract.image_to_string(img, lang='eng')
                return (page_num, text)

            # Process all pages in parallel with 32 threads
            results = {}
            with ThreadPoolExecutor(max_workers=32) as executor:
                futures = {
                    executor.submit(ocr_page, page_num): page_num
                    for page_num in range(1, total_pages + 1)
                }

                for future in as_completed(futures):
                    try:
                        page_num, text = future.result()
                        results[page_num] = text
                    except Exception as e:
                        page_num = futures[future]
                        logger.error(f"OCR failed for page {page_num}: {e}")
                        results[page_num] = ""

            doc.close()

            # Assemble results in page order
            markdown_lines = []
            for page_num in sorted(results.keys()):
                text = results[page_num]
                if text.strip():
                    markdown_lines.append(f"## Page {page_num}\n\n{text}\n")

            logger.info(f"OCR completed: {len(markdown_lines)}/{total_pages} pages extracted")

            return "\n".join(markdown_lines)

        except ImportError as e:
            logger.error(f"OCR dependencies missing: {e}")
            raise RuntimeError("OCR fallback requires: pip install PyMuPDF Pillow pytesseract")
        except Exception as e:
            # Check if it's a Tesseract language data error
            if 'traineddata' in str(e) or 'TESSDATA' in str(e):
                logger.error(
                    f"Tesseract language data missing. "
                    f"Install with: scoop install tesseract-languages "
                    f"or download from https://github.com/tesseract-ocr/tessdata"
                )
            raise

    def _configure_tesseract(self):
        """Configure Tesseract paths for common installations"""
        import os
        import pytesseract
        from pathlib import Path

        # Try to find tesseract executable
        tesseract_paths = [
            r'C:\Users\flamingo\scoop\apps\tesseract\current\tesseract.exe',
            r'C:\Program Files\Tesseract-OCR\tesseract.exe',
            r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
            '/usr/bin/tesseract',
            '/usr/local/bin/tesseract',
        ]

        tesseract_cmd = None
        for path in tesseract_paths:
            if Path(path).exists():
                tesseract_cmd = path
                break

        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
            logger.debug(f"Tesseract executable: {tesseract_cmd}")

            # Set TESSDATA_PREFIX for scoop installation (uses persist directory)
            if 'scoop' in tesseract_cmd:
                # Extract username from path for scoop persist directory
                if 'Users' in tesseract_cmd:
                    username = tesseract_cmd.split('Users')[1].split('scoop')[0].strip('\\/')
                    tessdata_dir = f"C:\\Users\\{username}\\scoop\\persist\\tesseract\\tessdata"
                else:
                    tessdata_dir = str(Path(tesseract_cmd).parent / 'tessdata')

                if Path(tessdata_dir).exists():
                    os.environ['TESSDATA_PREFIX'] = tessdata_dir
                    logger.debug(f"TESSDATA_PREFIX set to: {tessdata_dir}")
                else:
                    logger.warning(f"TESSDATA directory not found: {tessdata_dir}")
            # Set TESSDATA_PREFIX for standard Tesseract installation
            elif 'Tesseract-OCR' in tesseract_cmd:
                tessdata_dir = str(Path(tesseract_cmd).parent / 'tessdata')
                if Path(tessdata_dir).exists():
                    os.environ['TESSDATA_PREFIX'] = tessdata_dir
                    logger.debug(f"TESSDATA_PREFIX set to: {tessdata_dir}")
        else:
            logger.warning("Tesseract executable not found in common locations")

    def _convert_epub(self, file_path: Path) -> str:
        """Convert EPUB to Markdown

        Unzips EPUB, parses HTML chapters with BeautifulSoup,
        converts to Markdown preserving headers and structure.
        """
        try:
            from bs4 import BeautifulSoup

            logger.info(f"Converting EPUB: {file_path.name}")

            markdown_lines = []

            with zipfile.ZipFile(file_path, 'r') as epub_zip:
                # Find content files (usually in OEBPS/ or content/)
                html_files = [
                    name for name in epub_zip.namelist()
                    if name.endswith(('.html', '.xhtml', '.htm'))
                    and not name.startswith('__MACOSX')
                ]

                logger.info(f"Found {len(html_files)} HTML chapters in EPUB")

                for html_file in sorted(html_files):
                    try:
                        with epub_zip.open(html_file) as f:
                            html_content = f.read().decode('utf-8', errors='ignore')

                        # Parse HTML
                        soup = BeautifulSoup(html_content, 'html.parser')

                        # Convert to markdown-like structure
                        # Headers
                        for tag in soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6']):
                            level = int(tag.name[1])  # h1 → 1, h2 → 2, etc.
                            markdown_lines.append(f"{'#' * level} {tag.get_text(strip=True)}\n")

                        # Paragraphs
                        for p in soup.find_all('p'):
                            text = p.get_text(strip=True)
                            if text:
                                markdown_lines.append(f"{text}\n")

                        # Lists
                        for ul in soup.find_all('ul'):
                            for li in ul.find_all('li'):
                                markdown_lines.append(f"- {li.get_text(strip=True)}")
                            markdown_lines.append("")  # Blank line after list

                        for ol in soup.find_all('ol'):
                            for idx, li in enumerate(ol.find_all('li'), start=1):
                                markdown_lines.append(f"{idx}. {li.get_text(strip=True)}")
                            markdown_lines.append("")

                    except Exception as chapter_error:
                        logger.warning(f"Failed to parse {html_file}: {chapter_error}")
                        continue

            return "\n".join(markdown_lines)

        except ImportError:
            logger.warning("beautifulsoup4 not installed, using pandoc fallback")
            raise
        except Exception as e:
            logger.error(f"EPUB conversion failed: {e}")
            raise

    def _convert_docx(self, file_path: Path) -> str:
        """Convert DOCX to Markdown

        Parses DOCX XML, maps styles to Markdown:
        - Headings → # Headers
        - Bold/Italic → ** / *
        - Lists → - bullets
        - Tables → | markdown tables |
        """
        try:
            from docx import Document

            logger.info(f"Converting DOCX: {file_path.name}")

            doc = Document(file_path)
            markdown_lines = []

            for para in doc.paragraphs:
                text = para.text.strip()

                if not text:
                    markdown_lines.append("")  # Blank line
                    continue

                # Check if heading
                if para.style.name.startswith('Heading'):
                    # Extract heading level (Heading 1 → 1, Heading 2 → 2, etc.)
                    level_match = re.search(r'Heading (\d+)', para.style.name)
                    if level_match:
                        level = int(level_match.group(1))
                        markdown_lines.append(f"{'#' * level} {text}\n")
                    else:
                        markdown_lines.append(f"# {text}\n")
                else:
                    # Regular paragraph - check for bold/italic runs
                    formatted_text = self._format_runs(para.runs)
                    markdown_lines.append(f"{formatted_text}\n")

            # Handle tables
            for table in doc.tables:
                markdown_lines.append(self._table_to_markdown(table))
                markdown_lines.append("")

            return "\n".join(markdown_lines)

        except ImportError:
            logger.warning("python-docx not installed, using pandoc fallback")
            raise
        except Exception as e:
            logger.error(f"DOCX conversion failed: {e}")
            raise

    def _format_runs(self, runs) -> str:
        """Convert DOCX runs to Markdown with bold/italic"""
        formatted_parts = []

        for run in runs:
            text = run.text
            if run.bold and run.italic:
                formatted_parts.append(f"***{text}***")
            elif run.bold:
                formatted_parts.append(f"**{text}**")
            elif run.italic:
                formatted_parts.append(f"*{text}*")
            else:
                formatted_parts.append(text)

        return "".join(formatted_parts)

    def _table_to_markdown(self, table) -> str:
        """Convert DOCX table to Markdown table"""
        markdown_rows = []

        for row_idx, row in enumerate(table.rows):
            cells = [cell.text.strip() for cell in row.cells]
            markdown_rows.append("| " + " | ".join(cells) + " |")

            # Add header separator after first row
            if row_idx == 0:
                markdown_rows.append("| " + " | ".join(["---"] * len(cells)) + " |")

        return "\n".join(markdown_rows)

    def _convert_txt(self, file_path: Path) -> str:
        """Convert TXT to Markdown

        Detects simple structure:
        - ALL CAPS lines → # Headers
        - Indented lines → Lists
        - Blank lines → Paragraphs
        """
        logger.info(f"Converting TXT: {file_path.name}")

        content = file_path.read_text(encoding='utf-8', errors='ignore')
        lines = content.split('\n')

        markdown_lines = []

        for line in lines:
            stripped = line.strip()

            if not stripped:
                markdown_lines.append("")  # Preserve blank lines
                continue

            # Detect ALL CAPS as headers
            if stripped.isupper() and len(stripped.split()) <= 10:
                markdown_lines.append(f"# {stripped}\n")
            # Detect bullet points (lines starting with -, *, •)
            elif re.match(r'^[-*•]\s+', stripped):
                markdown_lines.append(stripped)
            # Detect numbered lists (1. 2. etc.)
            elif re.match(r'^\d+\.\s+', stripped):
                markdown_lines.append(stripped)
            # Detect indented as sub-lists
            elif line.startswith(('  ', '\t')):
                markdown_lines.append(f"  - {stripped}")
            else:
                # Regular paragraph
                markdown_lines.append(stripped)

        return "\n".join(markdown_lines)

    def _add_metadata_header(self, content: str, source_file: Path) -> str:
        """Add YAML front matter with metadata"""
        metadata = f"""---
source: {source_file.name}
original_format: {source_file.suffix}
converted_date: {datetime.now().isoformat()}
---

"""
        return metadata + content

    def _find_pandoc(self) -> str:
        """Find pandoc executable on system

        Returns:
            Path to pandoc executable

        Raises:
            FileNotFoundError: If pandoc not found
        """
        import shutil

        # Try standard locations
        pandoc_paths = [
            'pandoc',  # In PATH
            'pandoc.exe',  # Windows in PATH
            r'C:\Users\flamingo\AppData\Local\Programs\pandoc\pandoc.exe',  # Our install
            r'C:\Program Files\Pandoc\pandoc.exe',  # Standard install
            r'C:\Program Files (x86)\Pandoc\pandoc.exe',  # 32-bit install
        ]

        for pandoc_path in pandoc_paths:
            # Check if it exists as absolute path
            if Path(pandoc_path).exists():
                return str(pandoc_path)

            # Check if it's in PATH
            found = shutil.which(pandoc_path)
            if found:
                return found

        raise FileNotFoundError(
            "Pandoc not found. Install with: "
            "choco install pandoc (Windows) or "
            "brew install pandoc (macOS) or "
            "apt install pandoc (Linux)"
        )

    def _pandoc_fallback(self, input_path: Path, output_path: Path) -> str:
        """Fallback converter using Pandoc CLI

        Requires pandoc to be installed on system.
        """
        logger.info(f"Using pandoc to convert {input_path.name}")

        # Find pandoc executable
        try:
            pandoc_exe = self._find_pandoc()
        except FileNotFoundError as e:
            raise RuntimeError(str(e))

        # Determine input format for pandoc
        format_map = {
            '.pdf': 'pdf',
            '.epub': 'epub',
            '.docx': 'docx',
            '.txt': 'plain',
            '.html': 'html',
        }

        input_format = format_map.get(input_path.suffix.lower(), 'markdown')

        # Call pandoc
        cmd = [
            pandoc_exe,
            '-f', input_format,
            '-t', 'markdown',
            '--wrap=none',  # Don't wrap lines
            '--standalone',
            '-o', str(output_path),
            str(input_path)
        ]

        try:
            result = subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                timeout=60
            )

            logger.info(f"[OK] Pandoc conversion successful: {output_path.name}")

            # Read the output
            markdown_content = output_path.read_text(encoding='utf-8')

            # Add metadata
            enriched = self._add_metadata_header(markdown_content, input_path)
            output_path.write_text(enriched, encoding='utf-8')

            return str(output_path)

        except subprocess.CalledProcessError as e:
            logger.error(f"Pandoc failed: {e.stderr}")
            raise RuntimeError(f"Pandoc conversion failed: {e.stderr}")
        except FileNotFoundError:
            raise RuntimeError(
                "Pandoc not found. Install with: choco install pandoc (Windows) "
                "or brew install pandoc (macOS) or apt install pandoc (Linux)"
            )


# CLI Interface
def main():
    """CLI entry point"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert documents to Markdown for RAG ingestion"
    )
    parser.add_argument(
        '--input',
        '-i',
        required=True,
        help='Input file path (PDF/EPUB/DOCX/TXT)'
    )
    parser.add_argument(
        '--output-dir',
        '-o',
        help='Output directory (default: same as input)'
    )
    parser.add_argument(
        '--verbose',
        '-v',
        action='store_true',
        help='Verbose logging'
    )

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(levelname)s:%(name)s:%(message)s'
    )

    # Convert
    preprocessor = DocumentPreprocessor(
        output_dir=Path(args.output_dir) if args.output_dir else None
    )

    try:
        output_path = preprocessor.preprocess_to_md(args.input)
        print(f"[OK] Conversion successful: {output_path}")
        sys.exit(0)
    except Exception as e:
        print(f"✗ Conversion failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
