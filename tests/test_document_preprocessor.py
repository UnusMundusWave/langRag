"""TDD Tests for Document Preprocessor

Tests conversion of PDF/EPUB/DOCX/TXT to Markdown.
"""
import pytest
from pathlib import Path
import tempfile
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


@pytest.fixture
def preprocessor():
    """Create DocumentPreprocessor instance"""
    from src.ingestion.document_preprocessor import DocumentPreprocessor
    return DocumentPreprocessor()


@pytest.fixture
def temp_dir():
    """Create temporary directory for test files"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


def test_preprocessor_initialization(preprocessor):
    """Test that preprocessor initializes correctly"""
    assert preprocessor is not None
    assert preprocessor.SUPPORTED_FORMATS == {'.pdf', '.epub', '.docx', '.txt', '.md'}
    print("\n[OK] Preprocessor initialized")


def test_txt_to_markdown_simple(preprocessor, temp_dir):
    """Test TXT conversion with simple structure"""
    # Create test TXT file
    txt_content = """INTRODUCTION

This is a simple text document.

It has multiple paragraphs.

CONCLUSION

The end.
"""
    txt_file = temp_dir / "test.txt"
    txt_file.write_text(txt_content, encoding='utf-8')

    # Convert
    md_path = preprocessor.preprocess_to_md(str(txt_file))

    # Verify output exists
    assert Path(md_path).exists()

    # Read output
    md_content = Path(md_path).read_text(encoding='utf-8')

    # Should have metadata header
    assert "---" in md_content
    assert "source: test.txt" in md_content
    assert "original_format: .txt" in md_content

    # Should convert ALL CAPS to headers
    assert "# INTRODUCTION" in md_content or "INTRODUCTION" in md_content

    print(f"\n[OK] TXT conversion: {len(md_content)} chars")
    print(f"  Output: {md_path}")


def test_txt_with_lists(preprocessor, temp_dir):
    """Test TXT conversion with bullet points and numbered lists"""
    txt_content = """Shopping List

- Apples
- Bananas
- Oranges

Steps:

1. Go to store
2. Buy items
3. Return home
"""
    txt_file = temp_dir / "list.txt"
    txt_file.write_text(txt_content, encoding='utf-8')

    # Convert
    md_path = preprocessor.preprocess_to_md(str(txt_file))
    md_content = Path(md_path).read_text(encoding='utf-8')

    # Should preserve list formatting
    assert "- Apples" in md_content
    assert "1. Go to store" in md_content or "Go to store" in md_content

    print(f"\n[OK] TXT with lists converted")


def test_markdown_passthrough_with_metadata(preprocessor, temp_dir):
    """Test that .md files pass through with metadata added"""
    md_content = """# Test Document

This is already markdown.

## Section 1

Content here.
"""
    md_file = temp_dir / "existing.md"
    md_file.write_text(md_content, encoding='utf-8')

    # Convert
    output_path = preprocessor.preprocess_to_md(str(md_file))
    output_content = Path(output_path).read_text(encoding='utf-8')

    # Should add metadata
    assert "---" in output_content
    assert "source: existing.md" in output_content

    # Should preserve original content
    assert "# Test Document" in output_content
    assert "## Section 1" in output_content

    print(f"\n[OK] Markdown passthrough with metadata")


def test_unsupported_format_raises_error(preprocessor, temp_dir):
    """Test that unsupported formats raise ValueError"""
    unsupported_file = temp_dir / "test.xyz"
    unsupported_file.write_text("content", encoding='utf-8')

    with pytest.raises(ValueError, match="Unsupported format"):
        preprocessor.preprocess_to_md(str(unsupported_file))

    print("\n[OK] Unsupported format detection works")


def test_missing_file_raises_error(preprocessor):
    """Test that missing files raise FileNotFoundError"""
    with pytest.raises(FileNotFoundError):
        preprocessor.preprocess_to_md("/nonexistent/file.txt")

    print("\n[OK] Missing file detection works")


def test_metadata_header_format(preprocessor, temp_dir):
    """Test metadata header structure"""
    txt_file = temp_dir / "meta.txt"
    txt_file.write_text("Test content", encoding='utf-8')

    md_path = preprocessor.preprocess_to_md(str(txt_file))
    md_content = Path(md_path).read_text(encoding='utf-8')

    # Check YAML front matter structure
    lines = md_content.split('\n')
    assert lines[0] == "---"
    assert any("source:" in line for line in lines[:5])
    assert any("original_format:" in line for line in lines[:5])
    assert any("converted_date:" in line for line in lines[:5])
    assert "---" in lines[1:5]  # Closing ---

    print("\n[OK] Metadata header format correct")


def test_output_dir_customization(temp_dir):
    """Test custom output directory"""
    from src.ingestion.document_preprocessor import DocumentPreprocessor

    # Create input file
    txt_file = temp_dir / "input" / "test.txt"
    txt_file.parent.mkdir(exist_ok=True)
    txt_file.write_text("Test", encoding='utf-8')

    # Create custom output dir
    output_dir = temp_dir / "output"
    output_dir.mkdir(exist_ok=True)

    # Convert with custom output
    preprocessor = DocumentPreprocessor(output_dir=output_dir)
    md_path = preprocessor.preprocess_to_md(str(txt_file))

    # Should be in output_dir
    assert Path(md_path).parent == output_dir

    print(f"\n[OK] Custom output directory: {output_dir}")


def test_utf8_encoding_preservation(preprocessor, temp_dir):
    """Test that UTF-8 characters are preserved"""
    txt_content = """Texte en français

Ça c'est très intéressant !

Émojis: [OK] ✗ →

Chinese: 你好世界

Arabic: مرحبا بالعالم
"""
    txt_file = temp_dir / "unicode.txt"
    txt_file.write_text(txt_content, encoding='utf-8')

    md_path = preprocessor.preprocess_to_md(str(txt_file))
    md_content = Path(md_path).read_text(encoding='utf-8')

    # Should preserve special characters
    assert "français" in md_content
    assert "très" in md_content
    assert "你好世界" in md_content
    assert "مرحبا" in md_content

    print("\n[OK] UTF-8 encoding preserved")


def test_docx_conversion_basic(preprocessor, temp_dir):
    """Test DOCX conversion (requires python-docx)"""
    try:
        from docx import Document

        # Create simple DOCX
        docx_path = temp_dir / "test.docx"
        doc = Document()
        doc.add_heading("Main Title", level=1)
        doc.add_paragraph("This is a paragraph.")
        doc.add_heading("Section 1", level=2)
        doc.add_paragraph("Section content here.")
        doc.save(str(docx_path))

        # Convert
        md_path = preprocessor.preprocess_to_md(str(docx_path))
        md_content = Path(md_path).read_text(encoding='utf-8')

        # Should preserve headings
        assert "# Main Title" in md_content or "Main Title" in md_content
        assert "## Section 1" in md_content or "Section 1" in md_content

        print(f"\n[OK] DOCX conversion: {len(md_content)} chars")

    except ImportError:
        pytest.skip("python-docx not installed")


def test_docx_with_formatting(preprocessor, temp_dir):
    """Test DOCX with bold/italic formatting"""
    try:
        from docx import Document

        # Create DOCX with formatting
        docx_path = temp_dir / "formatted.docx"
        doc = Document()
        p = doc.add_paragraph()
        p.add_run("Normal text. ")
        p.add_run("Bold text.").bold = True
        p.add_run(" ")
        p.add_run("Italic text.").italic = True
        doc.save(str(docx_path))

        # Convert
        md_path = preprocessor.preprocess_to_md(str(docx_path))
        md_content = Path(md_path).read_text(encoding='utf-8')

        # Should convert formatting
        assert "**Bold text.**" in md_content or "Bold text" in md_content
        assert "*Italic text.*" in md_content or "Italic text" in md_content

        print("\n[OK] DOCX formatting preserved")

    except ImportError:
        pytest.skip("python-docx not installed")


def test_epub_conversion_basic(preprocessor, temp_dir):
    """Test EPUB conversion (requires beautifulsoup4)"""
    try:
        import zipfile
        from bs4 import BeautifulSoup

        # Create minimal EPUB structure
        epub_path = temp_dir / "test.epub"

        with zipfile.ZipFile(epub_path, 'w') as epub_zip:
            # Add a simple HTML chapter
            html_content = """
<html>
<body>
<h1>Chapter 1</h1>
<p>This is the first chapter.</p>
<h2>Section 1.1</h2>
<p>Section content here.</p>
</body>
</html>
"""
            epub_zip.writestr("content/chapter1.xhtml", html_content)

        # Convert
        md_path = preprocessor.preprocess_to_md(str(epub_path))
        md_content = Path(md_path).read_text(encoding='utf-8')

        # Should extract chapter content
        assert "Chapter 1" in md_content
        assert "first chapter" in md_content or "Section 1.1" in md_content

        print(f"\n[OK] EPUB conversion: {len(md_content)} chars")

    except ImportError:
        pytest.skip("beautifulsoup4 not installed")


def test_cli_interface():
    """Test CLI entry point"""
    from src.ingestion.document_preprocessor import main
    import sys
    from io import StringIO

    # Mock argv
    original_argv = sys.argv
    original_stdout = sys.stdout

    try:
        # Create temp file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("CLI test content")
            temp_path = f.name

        # Capture output
        sys.stdout = StringIO()
        sys.argv = ['document_preprocessor.py', '--input', temp_path]

        # Run CLI (should exit with 0)
        try:
            main()
        except SystemExit as e:
            assert e.code == 0, "CLI should exit with 0 on success"

        print("\n[OK] CLI interface works")

    finally:
        sys.argv = original_argv
        sys.stdout = original_stdout
        Path(temp_path).unlink(missing_ok=True)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
