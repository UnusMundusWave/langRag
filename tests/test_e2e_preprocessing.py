"""End-to-End Test: EPUB → MD → SemanticChunkerSOTA

Tests the complete pipeline:
1. EPUB preprocessing to Markdown
2. Markdown loading
3. Format-aware semantic chunking
4. Parent-child hierarchy validation
"""
import pytest
from pathlib import Path
import tempfile
import zipfile
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


@pytest.fixture
def test_epub():
    """Create a test EPUB file"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        epub_path = tmpdir / "test_astrology.epub"

        # Create EPUB structure with astrological content
        html_content = """
<html>
<head><title>Astrological Guide</title></head>
<body>

<h1>Chapter 1: The Luminaries</h1>

<h2>The Sun</h2>
<p>The Sun represents your core identity and life purpose. It is the center of your chart and symbolizes your ego, willpower, and sense of self. The Sun's zodiac sign describes how you express yourself and what drives you in life.</p>

<p>When analyzing the Sun, astrologers consider its sign, house position, and aspects to other planets. A well-aspected Sun indicates confidence and clarity of purpose, while challenging aspects may suggest struggles with self-expression or identity.</p>

<h2>The Moon</h2>
<p>The Moon governs your emotions, instincts, and subconscious mind. It represents your inner world, emotional needs, and how you nurture yourself and others. The Moon's sign reveals your emotional nature and what makes you feel secure.</p>

<p>The Moon cycles through all twelve zodiac signs approximately every 28 days, reflecting the changing tides of our emotional landscape. Its phases also hold significance in astrological timing.</p>

<h1>Chapter 2: Personal Planets</h1>

<h2>Mercury</h2>
<p>Mercury rules communication, thinking, and information processing. It describes how you learn, speak, and connect ideas. Mercury's position in your chart shows your intellectual style and communication preferences.</p>

<ul>
<li>Sign: Communication style</li>
<li>House: Areas of mental focus</li>
<li>Aspects: How thoughts connect to other life areas</li>
</ul>

<h2>Venus</h2>
<p>Venus governs love, beauty, values, and pleasure. It reveals what you find attractive and how you express affection. Venus also rules finances and material possessions, showing what you value and how you attract resources.</p>

<p>The placement of Venus can indicate relationship patterns, artistic talents, and aesthetic preferences. It's a key planet for understanding compatibility in synastry.</p>

<h2>Mars</h2>
<p>Mars represents your drive, ambition, and how you assert yourself. It governs action, desire, and physical energy. Mars shows how you pursue goals and handle conflict.</p>

<p>A strong Mars placement can indicate athletic ability, leadership skills, and passionate intensity. Challenging Mars aspects may manifest as anger issues or impulsiveness.</p>

</body>
</html>
"""

        with zipfile.ZipFile(epub_path, 'w') as epub_zip:
            epub_zip.writestr("content/chapter1.xhtml", html_content)

        yield epub_path


def test_epub_to_markdown_conversion(test_epub):
    """Test EPUB preprocessing to Markdown"""
    from src.ingestion.document_preprocessor import DocumentPreprocessor

    preprocessor = DocumentPreprocessor(output_dir=test_epub.parent / "converted")
    (test_epub.parent / "converted").mkdir(exist_ok=True)

    # Convert EPUB to MD
    md_path = preprocessor.preprocess_to_md(str(test_epub))

    # Verify MD file created
    assert Path(md_path).exists()

    # Read MD content
    md_content = Path(md_path).read_text(encoding='utf-8')

    # Should have metadata
    assert "---" in md_content
    assert "source:" in md_content

    # Should preserve structure
    assert "Luminaries" in md_content or "Sun" in md_content
    assert "Moon" in md_content or "Mercury" in md_content

    print(f"\n[OK] EPUB converted to Markdown: {len(md_content)} chars")
    print(f"  Output: {md_path}")

    return md_path


def test_markdown_semantic_chunking(test_epub):
    """Test semantic chunking on converted Markdown"""
    from src.ingestion.document_preprocessor import DocumentPreprocessor
    from src.ingestion.semantic_chunking_sota import SemanticChunkerSOTA
    from src.core.embedding_manager import EmbeddingManager
    from langchain.schema import Document

    # Step 1: Convert EPUB to MD
    preprocessor = DocumentPreprocessor(output_dir=test_epub.parent / "converted")
    (test_epub.parent / "converted").mkdir(exist_ok=True)
    md_path = preprocessor.preprocess_to_md(str(test_epub))

    # Step 2: Load MD as document
    md_content = Path(md_path).read_text(encoding='utf-8')

    # Remove YAML front matter for chunking
    if md_content.startswith("---"):
        parts = md_content.split("---", 2)
        if len(parts) >= 3:
            md_content = parts[2].strip()

    doc = Document(
        page_content=md_content,
        metadata={"source": str(md_path), "doc_id": "test_astro_001"}
    )

    # Step 3: Semantic chunking
    emb_manager = EmbeddingManager()
    chunker = SemanticChunkerSOTA(embedding_manager=emb_manager)

    parents, children = chunker.chunk_with_format_detection(
        documents=[doc],
        profile="astrology"
    )

    # Verify results
    assert len(parents) > 0, "Should create parent chunks"
    assert len(children) > 0, "Should create child chunks"
    assert len(children) >= len(parents), "Should have at least as many children as parents"

    # Check metadata
    for parent in parents:
        assert "parent_id" in parent.metadata
        assert "profile" in parent.metadata
        assert parent.metadata["profile"] == "astrology"

    for child in children:
        assert "parent_id" in child.metadata
        assert "child_index" in child.metadata
        assert "profile" in child.metadata

    # Check parent-child relationships
    from collections import defaultdict
    children_by_parent = defaultdict(list)
    for child in children:
        children_by_parent[child.metadata["parent_id"]].append(child)

    print(f"\n[OK] Semantic chunking complete:")
    print(f"  Parents: {len(parents)}")
    print(f"  Children: {len(children)}")
    print(f"  Ratio: 1:{len(children)/len(parents):.1f}")
    print(f"\n  Parent breakdown:")
    for parent_id, child_list in list(children_by_parent.items())[:3]:
        print(f"    {parent_id}: {len(child_list)} children")

    return parents, children


def test_e2e_pipeline_with_multiple_formats():
    """Test end-to-end pipeline with TXT and MD files"""
    from src.ingestion.document_preprocessor import DocumentPreprocessor
    from src.ingestion.semantic_chunking_sota import SemanticChunkerSOTA
    from src.core.embedding_manager import EmbeddingManager
    from langchain.schema import Document

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create TXT file
        txt_content = """ASTROLOGICAL HOUSES

The Twelve Houses

The astrological houses represent different life areas. Each house governs specific themes and experiences.

First House: Self and Identity
Your appearance, personality, and how others perceive you.

Second House: Resources and Values
Material possessions, finances, and what you value.

Third House: Communication
Learning, siblings, short trips, and daily communication.
"""
        txt_file = tmpdir / "houses.txt"
        txt_file.write_text(txt_content, encoding='utf-8')

        # Create MD file
        md_content = """# Planetary Aspects

## Major Aspects

### Conjunction (0°)
Planets are together, energies blend intensely.

### Opposition (180°)
Planets face each other, creating tension and awareness.

### Trine (120°)
Harmonious flow of energy between planets.

### Square (90°)
Challenge and friction that drives growth.
"""
        md_file = tmpdir / "aspects.md"
        md_file.write_text(md_content, encoding='utf-8')

        # Pre-process TXT
        preprocessor = DocumentPreprocessor(output_dir=tmpdir / "converted")
        (tmpdir / "converted").mkdir(exist_ok=True)

        txt_md_path = preprocessor.preprocess_to_md(str(txt_file))

        # Load both MD files
        documents = []

        for md_path in [txt_md_path, md_file]:
            md_path = Path(md_path)  # Convert to Path if string
            content = md_path.read_text(encoding='utf-8')

            # Remove YAML if present
            if content.startswith("---"):
                parts = content.split("---", 2)
                if len(parts) >= 3:
                    content = parts[2].strip()

            doc = Document(
                page_content=content,
                metadata={
                    "source": str(md_path),
                    "doc_id": f"doc_{md_path.stem}"
                }
            )
            documents.append(doc)

        # Chunk all documents
        emb_manager = EmbeddingManager()
        chunker = SemanticChunkerSOTA(embedding_manager=emb_manager)

        parents, children = chunker.chunk_with_format_detection(
            documents=documents,
            profile="astrology"
        )

        # Verify
        assert len(parents) >= len(documents), "Should have at least one parent per document"
        assert len(children) >= len(parents), "Should have at least as many children as parents"

        # Check that both documents are represented
        doc_ids = set(p.metadata.get("doc_id") for p in parents)
        assert len(doc_ids) == 2, "Should have chunks from both documents"

        print(f"\n[OK] E2E multi-format pipeline:")
        print(f"  Input: 1 TXT + 1 MD")
        print(f"  Parents: {len(parents)}")
        print(f"  Children: {len(children)}")
        print(f"  Documents represented: {len(doc_ids)}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
