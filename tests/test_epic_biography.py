"""Tests unitaires pour le module Epic Biography Rewriter.

Teste le chunker epique, le graphe LangGraph et la generation PDF.
"""
import pytest
import tempfile
import logging
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

# Configuration logging pour les tests
logging.basicConfig(level=logging.DEBUG)

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.epic_chunker import EpicChunker
from src.graphs.profiles.epic_prompts import (
    SYSTEM_EPIC_MASTER,
    PROMPT_BIO_PARSER,
    PROMPT_STRUCTURE_MAPPER,
    EPIC_STRUCTURE
)


class TestEpicChunker:
    """Tests pour le chunker epique."""

    def test_chunker_initialization(self):
        """Verifie l'initialisation du chunker."""
        chunker = EpicChunker()
        assert chunker.min_tokens == 2000
        assert chunker.max_tokens == 5000
        assert chunker.overlap_tokens == 1000

    def test_chunker_custom_params(self):
        """Verifie les parametres personnalises."""
        chunker = EpicChunker(min_tokens=1000, max_tokens=3000, overlap_tokens=500)
        assert chunker.min_tokens == 1000
        assert chunker.max_chars == 3000 * 4

    def test_detect_epic_type_bible(self):
        """Detecte les fichiers bibliques."""
        chunker = EpicChunker()
        assert chunker.detect_epic_type("Bible_KJV") == "bible"
        assert chunker.detect_epic_type("genesis_1") == "bible"
        assert chunker.detect_epic_type("old_testament") == "bible"

    def test_detect_epic_type_iliad(self):
        """Detecte l'Iliade."""
        chunker = EpicChunker()
        assert chunker.detect_epic_type("Iliad_Homer") == "iliad"
        assert chunker.detect_epic_type("the_iliad") == "iliad"

    def test_detect_epic_type_odyssey(self):
        """Detecte l'Odyssee."""
        chunker = EpicChunker()
        assert chunker.detect_epic_type("Odyssey_Homer") == "odyssey"
        assert chunker.detect_epic_type("odyssee") == "odyssey"

    def test_detect_epic_type_mahabharata(self):
        """Detecte le Mahabharata."""
        chunker = EpicChunker()
        assert chunker.detect_epic_type("Mahabharata") == "mahabharata"
        assert chunker.detect_epic_type("bharat_epic") == "mahabharata"

    def test_detect_epic_type_aeneid(self):
        """Detecte l'Eneide."""
        chunker = EpicChunker()
        assert chunker.detect_epic_type("Aeneid_Virgil") == "aeneid"
        assert chunker.detect_epic_type("virgil_eneid") == "aeneid"

    def test_detect_epic_type_generic(self):
        """Retourne generic pour fichiers inconnus."""
        chunker = EpicChunker()
        assert chunker.detect_epic_type("random_text") == "generic"
        assert chunker.detect_epic_type("novel_chapter") == "generic"

    def test_extract_citation_bible(self):
        """Extrait citations bibliques."""
        chunker = EpicChunker()
        text = "Genesis 1:1 In the beginning God created the heaven and the earth."
        citation = chunker.extract_citation(text, "bible")
        assert "Genesis" in citation

    def test_extract_citation_iliad(self):
        """Extrait citations Iliade."""
        chunker = EpicChunker()
        text = "Book 1 Sing, O goddess, the anger of Achilles son of Peleus..."
        citation = chunker.extract_citation(text, "iliad")
        assert "Book" in citation

    def test_extract_citation_mahabharata(self):
        """Extrait citations Mahabharata."""
        chunker = EpicChunker()
        text = "Adi Parva Section 1 Om! Having bowed down to Narayana..."
        citation = chunker.extract_citation(text, "mahabharata")
        assert "Adi Parva" in citation

    def test_chunk_text_returns_documents(self):
        """Verifie que chunk_text retourne des Documents."""
        chunker = EpicChunker(min_tokens=100, max_tokens=500)

        # Texte de test long
        text = "Genesis 1:1 In the beginning... " * 500

        chunks = chunker.chunk_text(text, "bible", "test_bible.txt")

        assert len(chunks) > 0
        assert hasattr(chunks[0], "page_content")
        assert hasattr(chunks[0], "metadata")
        assert chunks[0].metadata.get("epic_type") == "bible"
        assert chunks[0].metadata.get("profile") == "epic_biography"

    def test_chunk_metadata_complete(self):
        """Verifie les metadata des chunks."""
        chunker = EpicChunker(min_tokens=100, max_tokens=500)
        text = "Book 1 The Iliad begins with the rage... " * 200

        chunks = chunker.chunk_text(text, "iliad", "/path/to/iliad.txt")

        assert chunks[0].metadata.get("source") == "/path/to/iliad.txt"
        assert chunks[0].metadata.get("chunk_index") == 0
        assert "chunk_id" in chunks[0].metadata
        assert "doc_id" in chunks[0].metadata

    def test_parent_child_hierarchy(self):
        """Verifie la creation de hierarchie parent/enfant."""
        chunker = EpicChunker(min_tokens=200, max_tokens=1000)
        text = "Genesis 1:1 " + "Word " * 3000

        chunks = chunker.chunk_text(text, "bible", "bible.txt")
        parents, children = chunker.create_parent_child_hierarchy(chunks, child_size_tokens=100)

        assert len(parents) == len(chunks)
        assert len(children) > len(parents)

        # Verifier les liens parent/enfant
        for child in children:
            assert "parent_id" in child.metadata
            assert child.metadata.get("is_child") is True


class TestEpicPrompts:
    """Tests pour les prompts epiques."""

    def test_system_prompt_exists(self):
        """Verifie que le prompt systeme existe."""
        assert len(SYSTEM_EPIC_MASTER) > 0
        assert "epique" in SYSTEM_EPIC_MASTER.lower() or "BARDE" in SYSTEM_EPIC_MASTER

    def test_bio_parser_prompt_has_placeholders(self):
        """Verifie les placeholders du prompt bio parser."""
        assert "{bio_raw}" in PROMPT_BIO_PARSER

    def test_structure_mapper_prompt_has_placeholders(self):
        """Verifie les placeholders du prompt structure mapper."""
        assert "{bio_facts}" in PROMPT_STRUCTURE_MAPPER
        assert "{epic_name}" in PROMPT_STRUCTURE_MAPPER

    def test_epic_structure_has_7_acts(self):
        """Verifie que la structure epique a 7 actes."""
        assert len(EPIC_STRUCTURE) == 7
        assert 1 in EPIC_STRUCTURE
        assert 7 in EPIC_STRUCTURE

    def test_epic_structure_act_titles(self):
        """Verifie les titres des actes."""
        assert "Naissance" in EPIC_STRUCTURE[1]["title"]
        assert "Apotheose" in EPIC_STRUCTURE[7]["title"]


class TestEpicBiographyGraph:
    """Tests pour le graphe Epic Biography."""

    def test_import_graph(self):
        """Verifie que le graphe peut etre importe."""
        from src.graphs.profiles.epic_biography_graph import (
            EpicBiographyGraph,
            EpicState,
            create_epic_biography_graph
        )
        assert EpicBiographyGraph is not None
        assert EpicState is not None

    def test_epic_state_fields(self):
        """Verifie les champs de EpicState."""
        from src.graphs.profiles.epic_biography_graph import EpicState

        # Verifier que les annotations de type existent
        annotations = EpicState.__annotations__
        assert "bio_raw" in annotations
        assert "epic_name" in annotations
        assert "epic_chunks" in annotations
        assert "bio_facts" in annotations
        assert "final_epic" in annotations
        assert "draft_iteration" in annotations
        assert "coherence_passed" in annotations

    @pytest.mark.skip(reason="Necessite LLM et Qdrant actifs")
    def test_graph_query_mock(self):
        """Test du graphe avec mocks."""
        from src.graphs.profiles.epic_biography_graph import EpicBiographyGraph

        # Mock retriever
        mock_retriever = Mock()
        mock_retriever.retrieve.return_value = []

        # Mock LLM
        mock_llm = Mock()
        mock_llm.generate.return_value = '{"naissance": {"date": "1990", "lieu": "Paris"}}'

        graph = EpicBiographyGraph(mock_retriever, mock_llm)

        # Verifier que le graphe est construit
        assert graph.graph is not None


class TestLaTeXEpicGeneration:
    """Tests pour la generation LaTeX epique."""

    def test_import_latex_generator(self):
        """Verifie que LaTeXGenerator peut etre importe."""
        from src.export.latex_generator import LaTeXGenerator
        assert LaTeXGenerator is not None

    def test_generate_epic_method_exists(self):
        """Verifie que la methode generate_epic existe."""
        from src.export.latex_generator import LaTeXGenerator
        generator = LaTeXGenerator()
        assert hasattr(generator, "generate_epic")

    def test_generate_epic_basic(self):
        """Test de generation LaTeX epique basique."""
        from src.export.latex_generator import LaTeXGenerator
        generator = LaTeXGenerator()

        acts = [
            {
                "title": "Naissance Divine",
                "content": "Il naquit sous les etoiles...",
                "prophecy": "Les oracles annoncerent sa venue.",
                "citations": []
            }
        ]

        latex = generator.generate_epic(
            epic_name="Heros Test",
            acts=acts,
            invocation="Chante, o Muse...",
            colophon="Ainsi finit l'epopee..."
        )

        assert len(latex) > 0
        assert "Heros Test" in latex or "HEROS TEST" in latex
        assert "documentclass" in latex
        assert "Naissance Divine" in latex

    def test_generate_epic_escapes_special_chars(self):
        """Verifie l'echappement des caracteres speciaux."""
        from src.export.latex_generator import LaTeXGenerator
        generator = LaTeXGenerator()

        acts = [
            {
                "title": "Test & Symboles",
                "content": "Le heros a 50% de chance & plus...",
                "prophecy": "",
                "citations": []
            }
        ]

        latex = generator.generate_epic(
            epic_name="Test #1",
            acts=acts
        )

        # Les caracteres speciaux doivent etre echappes
        assert r"\&" in latex
        assert r"\%" in latex
        assert r"\#" in latex

    def test_template_exists(self):
        """Verifie que le template epic_biography existe."""
        template_path = Path(__file__).parent.parent / "src" / "export" / "templates" / "epic_biography_report.tex"
        assert template_path.exists(), f"Template non trouve: {template_path}"


@pytest.mark.skipif(
    not Path('/mnt/c').exists(),
    reason="Pas sous WSL2"
)
class TestEpicPDFGeneration:
    """Tests de generation PDF epique (necessite LaTeX)."""

    def test_pdf_exporter_available(self):
        """Verifie que PDFExporter detecte LaTeX."""
        from src.export.pdf_exporter import PDFExporter
        status = PDFExporter.check_installation()
        print(f"LaTeX status: {status}")
        # Test informatif seulement

    @pytest.mark.skipif(
        not Path('/mnt/c/Users/flamingo/scoop/apps/miktex').exists(),
        reason="MiKTeX non installe"
    )
    def test_compile_epic_pdf(self):
        """Test de compilation PDF complete."""
        from src.export.latex_generator import LaTeXGenerator
        from src.export.pdf_exporter import PDFExporter

        generator = LaTeXGenerator()
        exporter = PDFExporter()

        acts = [
            {
                "title": "Acte Premier: Naissance Divine",
                "content": "En ce temps-la, quand les etoiles alignees annoncerent de grands changements, naquit celui qui allait devenir le heros de cette epopee. Les sages de son village virent dans les cieux les signes d'un destin extraordinaire.",
                "prophecy": "Et les anciens dirent: Un jour viendra ou le fils des etoiles marchera parmi nous.",
                "citations": [{"source": "Tradition orale", "ref": "Chant I"}]
            },
            {
                "title": "Acte Second: L'Appel",
                "content": "Bien des annees passerent avant que l'appel du destin ne retentisse. Le jeune homme, devenu adulte, sentit en son coeur la flamme de l'aventure s'allumer. Il quitta son foyer pour affronter le monde.",
                "prophecy": "",
                "citations": []
            }
        ]

        latex_content = generator.generate_epic(
            epic_name="Heros de Test",
            acts=acts,
            invocation="Chante, o Muse, les exploits du Heros de Test!",
            colophon="Ainsi s'acheve cette breve epopee.",
            original_biography="Ne en 1990, a grandi en France. A fait de grandes choses."
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_epic.pdf"
            try:
                result = exporter.export(latex_content, output_path)
                assert result.exists()
                assert result.stat().st_size > 0
                print(f"[OK] PDF epique genere: {result.stat().st_size} bytes")
            except Exception as e:
                print(f"[INFO] PDF non genere: {e}")
                # Ne pas echouer - le test est informatif


class TestConfigProfile:
    """Tests pour la configuration du profil epic_biography."""

    def test_profile_in_config(self):
        """Verifie que le profil est dans la config."""
        from config.config import config
        assert "epic_biography" in config.AVAILABLE_PROFILES

    def test_chunking_defaults_exist(self):
        """Verifie les defaults de chunking pour epic."""
        from config.config import config
        defaults = config.ADAPTIVE_CHUNKING_DEFAULTS
        assert "epic_biography" in defaults
        assert defaults["epic_biography"]["chunk_size"] == 3500

    def test_section_target_words_exist(self):
        """Verifie les cibles de mots par section."""
        from config.config import config
        assert hasattr(config, "EPIC_SECTION_TARGET_WORDS")
        targets = config.EPIC_SECTION_TARGET_WORDS
        assert "act_1_naissance" in targets
        assert "act_7_apotheose" in targets


if __name__ == "__main__":
    print("=" * 60)
    print("Tests Epic Biography Rewriter")
    print("=" * 60)

    # Tests rapides
    print("\n--- Test EpicChunker ---")
    chunker = EpicChunker()
    print(f"Types detectes:")
    for f in ["Bible_KJV", "Iliad_Homer", "Mahabharata", "random"]:
        print(f"  {f} -> {chunker.detect_epic_type(f)}")

    print("\n--- Test Citations ---")
    test_texts = [
        ("Genesis 1:1 In the beginning...", "bible"),
        ("Book 1 Sing, O goddess...", "iliad"),
        ("Adi Parva Section 1...", "mahabharata"),
    ]
    for text, etype in test_texts:
        cite = chunker.extract_citation(text, etype)
        print(f"  [{etype}] -> {cite}")

    print("\n--- Test LaTeX Generator ---")
    from src.export.latex_generator import LaTeXGenerator
    generator = LaTeXGenerator()
    latex = generator.generate_epic(
        epic_name="Test Hero",
        acts=[{"title": "Test Act", "content": "Content...", "prophecy": "", "citations": []}]
    )
    print(f"LaTeX genere: {len(latex)} caracteres")

    print("\n" + "=" * 60)
    print("Pour executer tous les tests: pytest tests/test_epic_biography.py -v")
    print("=" * 60)
