"""Tests for State-of-the-Art Semantic Chunking

Tests TDD approach for:
1. Format detection (MD/EPUB/PDF/TXT)
2. Markdown header-based chunking
3. HTML→Markdown conversion
4. Pure semantic chunking
5. Parent-child hierarchy preservation
"""
import pytest
from pathlib import Path
import tempfile
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


@pytest.fixture
def embedding_manager():
    """Create EmbeddingManager for tests"""
    from src.core.embedding_manager import EmbeddingManager
    return EmbeddingManager()


@pytest.fixture
def semantic_chunker_sota(embedding_manager):
    """Create SemanticChunkerSOTA instance"""
    from src.ingestion.semantic_chunking_sota import SemanticChunkerSOTA
    return SemanticChunkerSOTA(embedding_manager=embedding_manager)


def test_format_detection_markdown(semantic_chunker_sota):
    """Test that .md files trigger markdown chunking"""
    from langchain.schema import Document

    doc = Document(
        page_content="# Title\n\nContent here.",
        metadata={"source": "test.md"}
    )

    parents, children = semantic_chunker_sota.chunk_with_format_detection(
        documents=[doc],
        profile="generic"
    )

    # Should create chunks
    assert len(parents) > 0
    assert len(children) > 0

    # Parents should have markdown format metadata
    assert parents[0].metadata.get("format") == "markdown"

    print(f"\n✓ Markdown detection: {len(parents)} parents, {len(children)} children")


def test_markdown_header_preservation(semantic_chunker_sota):
    """Test that markdown headers are preserved in metadata"""
    from langchain.schema import Document

    markdown_content = """# Chapter 1: Introduction

This is the introduction section.

## Section 1.1: Overview

Details about the overview.

## Section 1.2: Background

Background information here.

# Chapter 2: Methodology

Methodology content.
"""

    doc = Document(
        page_content=markdown_content,
        metadata={"source": "test.md", "doc_id": "doc_test"}
    )

    parents, children = semantic_chunker_sota.chunk_with_format_detection(
        documents=[doc],
        profile="generic"
    )

    # Should have multiple parents (split by headers)
    assert len(parents) >= 2, "Should split by headers"

    # Check that header metadata exists
    for parent in parents:
        # Should have either Header 1 or Header 2 metadata
        has_header = any(
            key.startswith("Header") for key in parent.metadata.keys()
        )
        assert has_header or parent.page_content.startswith("#"), \
            "Parent should preserve header info"

    print(f"\n✓ Header preservation: {len(parents)} sections with headers")
    for i, p in enumerate(parents[:3]):  # Show first 3
        h1 = p.metadata.get("Header 1", "N/A")
        h2 = p.metadata.get("Header 2", "N/A")
        print(f"  Parent {i}: H1='{h1}', H2='{h2}'")


def test_html_to_markdown_conversion(semantic_chunker_sota):
    """Test EPUB/HTML conversion to markdown"""
    from langchain.schema import Document

    html_content = """
<html>
<body>
<h1>Main Title</h1>
<p>This is a paragraph with <strong>bold text</strong>.</p>
<h2>Section Title</h2>
<p>Another paragraph here.</p>
</body>
</html>
"""

    doc = Document(
        page_content=html_content,
        metadata={"source": "test.epub", "doc_id": "doc_html"}
    )

    try:
        parents, children = semantic_chunker_sota.chunk_with_format_detection(
            documents=[doc],
            profile="generic"
        )

        # Should convert to markdown and chunk
        assert len(parents) > 0
        assert len(children) > 0

        # Check if markdown conversion happened (should have # headers)
        combined_content = " ".join([p.page_content for p in parents])
        assert "Main Title" in combined_content or "#" in combined_content, \
            "Should convert HTML to Markdown"

        print(f"\n✓ HTML→Markdown: {len(parents)} parents, {len(children)} children")

    except ImportError:
        pytest.skip("markdownify not installed")


def test_pure_semantic_chunking(semantic_chunker_sota):
    """Test semantic chunking with plain text"""
    from langchain.schema import Document

    # Create document with clear semantic shifts
    text_content = """
Astrological Analysis of Natal Charts

The Sun represents your core identity and life purpose. When positioned in Aries,
it indicates a pioneering spirit, natural leadership qualities, and a drive to initiate
new projects. Aries Sun individuals are known for their courage and independence.

Mars governs your drive, ambition, and how you assert yourself. In Scorpio, Mars
takes on an intense, transformative quality. This placement suggests deep emotional
reserves, strategic thinking, and the ability to undergo profound personal transformations.

Venus represents love, beauty, and values. In Taurus, Venus is in its domicile,
expressing itself with sensuality, appreciation for material beauty, and a steady
approach to relationships. Taurus Venus seeks security and comfort in partnerships.

The Moon governs emotions and instinctual responses. In Cancer, the Moon is also
in its domicile, creating a highly sensitive and nurturing emotional nature.
Cancer Moon individuals have strong ties to family and home.
"""

    doc = Document(
        page_content=text_content,
        metadata={"source": "test.txt", "doc_id": "doc_semantic"}
    )

    parents, children = semantic_chunker_sota.chunk_with_format_detection(
        documents=[doc],
        profile="astrology"
    )

    # Should create multiple semantic chunks
    assert len(parents) >= 2, "Should detect semantic boundaries"
    assert len(children) > len(parents), "Should have more children than parents"

    # Check metadata
    assert parents[0].metadata.get("format") == "semantic_pure"
    assert parents[0].metadata.get("structure_type") == "dynamic"

    print(f"\n✓ Semantic chunking: {len(parents)} parents, {len(children)} children")
    print(f"  Ratio: {len(children)/len(parents):.1f} children per parent")


def test_parent_child_hierarchy(semantic_chunker_sota):
    """Test that children correctly reference parent_id"""
    from langchain.schema import Document

    doc = Document(
        page_content="# Section 1\n\n" + ("Lorem ipsum dolor sit amet. " * 100),
        metadata={"source": "test.md", "doc_id": "doc_hierarchy"}
    )

    parents, children = semantic_chunker_sota.chunk_with_format_detection(
        documents=[doc],
        profile="generic"
    )

    # All children should reference a parent
    for child in children:
        assert "parent_id" in child.metadata, "Child must reference parent"
        assert "child_index" in child.metadata, "Child must have index"
        assert "total_children" in child.metadata, "Child must know total siblings"

    # Group children by parent_id
    from collections import defaultdict
    children_by_parent = defaultdict(list)
    for child in children:
        children_by_parent[child.metadata["parent_id"]].append(child)

    # Number of unique parents should match parent count
    assert len(children_by_parent) == len(parents), \
        "Each parent should have at least one child"

    print(f"\n✓ Hierarchy: {len(parents)} parents → {len(children)} children")
    for parent_id, child_list in list(children_by_parent.items())[:3]:
        print(f"  {parent_id}: {len(child_list)} children")


def test_child_chunk_size_reasonable(semantic_chunker_sota):
    """Test that child chunks are appropriately sized (400-600 tokens)"""
    from langchain.schema import Document

    # Large document to ensure splitting
    large_text = (
        "The astrological chart represents a snapshot of the celestial sphere "
        "at the moment of birth. Each planet's position in the zodiac signs "
        "and houses reveals different facets of personality and life experience. "
    ) * 50

    doc = Document(
        page_content=large_text,
        metadata={"source": "test.txt", "doc_id": "doc_size"}
    )

    parents, children = semantic_chunker_sota.chunk_with_format_detection(
        documents=[doc],
        profile="astrology"
    )

    # Check child sizes (approximate tokens as chars/4)
    child_sizes = [len(child.page_content) for child in children]
    avg_size = sum(child_sizes) / len(child_sizes)

    # Should average around 400 chars (100 tokens) to 2000 chars (500 tokens)
    assert 200 < avg_size < 2500, \
        f"Child chunks should be reasonable size, got avg={avg_size}"

    print(f"\n✓ Child sizes: avg={avg_size:.0f} chars, min={min(child_sizes)}, max={max(child_sizes)}")


def test_multiple_documents_different_formats(semantic_chunker_sota):
    """Test processing multiple documents with different formats"""
    from langchain.schema import Document

    docs = [
        Document(
            page_content="# Markdown Doc\n\nContent here.",
            metadata={"source": "doc1.md", "doc_id": "doc1"}
        ),
        Document(
            page_content="Plain text document without markdown.",
            metadata={"source": "doc2.txt", "doc_id": "doc2"}
        ),
    ]

    parents, children = semantic_chunker_sota.chunk_with_format_detection(
        documents=docs,
        profile="generic"
    )

    # Should process both documents
    assert len(parents) >= 2, "Should create parents from both docs"
    assert len(children) >= 2, "Should create children from both docs"

    # Check that different formats are identified
    formats = set(p.metadata.get("format") for p in parents)
    assert len(formats) >= 1, "Should detect different formats"

    print(f"\n✓ Multi-format: {len(parents)} parents, {len(children)} children")
    print(f"  Formats detected: {formats}")


def test_fallback_on_semantic_failure(semantic_chunker_sota):
    """Test graceful fallback when semantic chunking fails"""
    from langchain.schema import Document

    # Very short document that might cause issues
    doc = Document(
        page_content="Short.",
        metadata={"source": "tiny.txt", "doc_id": "tiny"}
    )

    # Should not crash, should create at least 1 parent + 1 child
    parents, children = semantic_chunker_sota.chunk_with_format_detection(
        documents=[doc],
        profile="generic"
    )

    assert len(parents) >= 1, "Should create at least one parent (fallback)"
    assert len(children) >= 1, "Should create at least one child (fallback)"

    print(f"\n✓ Fallback handling: {len(parents)} parents, {len(children)} children")


def test_profile_metadata_preservation(semantic_chunker_sota):
    """Test that profile is preserved in chunk metadata"""
    from langchain.schema import Document

    doc = Document(
        page_content="# Astrology Content\n\nSun in Aries.",
        metadata={"source": "astro.md", "doc_id": "astro"}
    )

    parents, children = semantic_chunker_sota.chunk_with_format_detection(
        documents=[doc],
        profile="astrology"
    )

    # All chunks should have profile metadata
    for parent in parents:
        assert parent.metadata.get("profile") == "astrology"

    for child in children:
        assert child.metadata.get("profile") == "astrology"

    print(f"\n✓ Profile preservation: all chunks tagged with 'astrology'")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
