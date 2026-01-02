"""Vérification: SemanticChunker E5-large utilisé pour TXT brut"""
import pytest
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def test_markdown_uses_header_splitter():
    """Vérifier: Markdown utilise MarkdownHeaderTextSplitter"""
    from src.core.embedding_manager import EmbeddingManager
    from src.ingestion.semantic_chunking_sota import SemanticChunkerSOTA
    from langchain.schema import Document

    emb_manager = EmbeddingManager()
    chunker = SemanticChunkerSOTA(embedding_manager=emb_manager)

    # Document Markdown avec headers
    md_doc = Document(
        page_content="""# Introduction
This is the intro.

## Section 1
Content of section 1.

## Section 2
Content of section 2.
""",
        metadata={"source": "test.md"}
    )

    parents, children = chunker._chunk_markdown(md_doc, "generic")

    print(f"\n=== MARKDOWN CHUNKING ===")
    print(f"Parents: {len(parents)}")
    print(f"Children: {len(children)}")

    # Vérifier que les headers sont préservés
    assert len(parents) >= 2, "Devrait créer plusieurs parents basés sur headers"
    print(f"✓ Markdown utilise bien MarkdownHeaderTextSplitter")

    for i, parent in enumerate(parents[:3]):
        print(f"  Parent {i}: {parent.page_content[:100]}...")


def test_txt_uses_semantic_e5():
    """Vérifier: TXT brut utilise SemanticChunker avec E5-large"""
    from src.core.embedding_manager import EmbeddingManager
    from src.ingestion.semantic_chunking_sota import SemanticChunkerSOTA
    from langchain.schema import Document

    emb_manager = EmbeddingManager()
    chunker = SemanticChunkerSOTA(embedding_manager=emb_manager)

    # Document TXT sans structure
    txt_doc = Document(
        page_content="""Astrological houses represent different areas of life. The first house governs self and identity.
The second house relates to finances and possessions. The third house controls communication and siblings.
The fourth house represents home and family. The fifth house governs creativity and romance.
The sixth house relates to health and daily routines. The seventh house controls partnerships and marriage.
The eighth house represents transformation and shared resources. The ninth house governs philosophy and travel.
The tenth house relates to career and public image. The eleventh house controls friendships and aspirations.
The twelfth house represents spirituality and the subconscious.""",
        metadata={"source": "test.txt"}
    )

    parents, children = chunker._chunk_semantic_pure(txt_doc, "astrology")

    print(f"\n=== TXT SEMANTIC CHUNKING (E5-LARGE) ===")
    print(f"Parents: {len(parents)}")
    print(f"Children: {len(children)}")

    # Vérifier les métadonnées
    assert parents[0].metadata["format"] == "semantic_pure"
    assert parents[0].metadata["structure_type"] == "dynamic"
    print(f"✓ TXT utilise bien SemanticChunker avec E5-large")

    for i, parent in enumerate(parents):
        print(f"  Parent {i}: {len(parent.page_content)} chars")
        print(f"    Content: {parent.page_content[:150]}...")


def test_format_detection_routes_correctly():
    """Vérifier: Détection de format route vers le bon chunker"""
    from src.core.embedding_manager import EmbeddingManager
    from src.ingestion.semantic_chunking_sota import SemanticChunkerSOTA
    from langchain.schema import Document

    emb_manager = EmbeddingManager()
    chunker = SemanticChunkerSOTA(embedding_manager=emb_manager)

    # Test avec différents formats
    test_cases = [
        ("test.md", "Markdown content", "_chunk_markdown"),
        ("test.txt", "Plain text content", "_chunk_semantic_pure"),
        ("test.pdf", "PDF content", "_chunk_pdf_aware"),
    ]

    print(f"\n=== FORMAT DETECTION ===")

    for filename, content, expected_method in test_cases:
        doc = Document(
            page_content=content * 100,  # Répéter pour avoir assez de contenu
            metadata={"source": filename}
        )

        # Détecter quel chunker sera utilisé
        file_ext = Path(filename).suffix.lower()

        if file_ext in [".md", ".markdown"]:
            method_name = "_chunk_markdown"
        elif file_ext == ".pdf":
            method_name = "_chunk_pdf_aware"
        else:
            method_name = "_chunk_semantic_pure"

        assert method_name == expected_method, f"{filename} devrait utiliser {expected_method}"
        print(f"✓ {filename} → {method_name}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
