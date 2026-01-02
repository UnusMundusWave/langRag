"""Chunker specialise pour textes epiques 2k-5k tokens.

Chunking optimise pour Bible, Iliade, Odyssee, Mahabharata, Eneide.
Preserve les citations et references (Genesis 1:1, Book 1, etc.)
"""

from typing import List, Tuple, Dict, Optional
from pathlib import Path
from langchain.schema import Document
import re
import logging
import uuid

logger = logging.getLogger(__name__)


class EpicChunker:
    """Chunker specialise pour textes epiques avec preservation des citations."""

    # Tailles en tokens (approximatif: 1 token ~ 4 caracteres)
    DEFAULT_MIN_TOKENS = 2000
    DEFAULT_MAX_TOKENS = 5000
    DEFAULT_OVERLAP_TOKENS = 1000

    # Patterns de citation par type d'epopee
    CITATION_PATTERNS = {
        "bible": {
            "book": r"^(Genesis|Exodus|Leviticus|Numbers|Deuteronomy|Joshua|Judges|Ruth|1 Samuel|2 Samuel|1 Kings|2 Kings|1 Chronicles|2 Chronicles|Ezra|Nehemiah|Esther|Job|Psalms|Proverbs|Ecclesiastes|Song of Solomon|Isaiah|Jeremiah|Lamentations|Ezekiel|Daniel|Hosea|Joel|Amos|Obadiah|Jonah|Micah|Nahum|Habakkuk|Zephaniah|Haggai|Zechariah|Malachi)",
            "verse": r"(\d+:\d+(?:-\d+)?)",
            "chapter": r"Chapter (\d+)"
        },
        "iliad": {
            "book": r"Book (\d+|[IVXLC]+)",
            "line": r"[Ll]ines? (\d+(?:-\d+)?)"
        },
        "odyssey": {
            "book": r"Book (\d+|[IVXLC]+)",
            "line": r"[Ll]ines? (\d+(?:-\d+)?)"
        },
        "mahabharata": {
            "parva": r"(Adi|Sabha|Vana|Virata|Udyoga|Bhishma|Drona|Karna|Shalya|Sauptika|Stri|Shanti|Anushasana|Ashvamedhika|Ashramavasika|Mausala|Mahaprasthanika|Svargarohana) Parva",
            "section": r"Section (\d+)",
            "chapter": r"Chapter (\d+)"
        },
        "aeneid": {
            "book": r"Book (\d+|[IVXLC]+)",
            "line": r"[Ll]ines? (\d+(?:-\d+)?)"
        }
    }

    # Separateurs preferentiels par type
    SEPARATORS = {
        "bible": ["\n\n", "\n", ". ", " "],
        "iliad": ["\n\n", "\n", ". ", " "],
        "odyssey": ["\n\n", "\n", ". ", " "],
        "mahabharata": ["\n\n", "Section ", "\n", ". ", " "],
        "aeneid": ["\n\n", "\n", ". ", " "],
        "generic": ["\n\n", "\n", ". ", " "]
    }

    def __init__(
        self,
        min_tokens: int = DEFAULT_MIN_TOKENS,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        overlap_tokens: int = DEFAULT_OVERLAP_TOKENS
    ):
        """Initialise le chunker epique.

        Args:
            min_tokens: Taille minimum d'un chunk (2000 par defaut)
            max_tokens: Taille maximum d'un chunk (5000 par defaut)
            overlap_tokens: Overlap entre chunks (1000 par defaut)
        """
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens

        # Conversion tokens -> caracteres (approximatif)
        self.min_chars = min_tokens * 4
        self.max_chars = max_tokens * 4
        self.overlap_chars = overlap_tokens * 4

        logger.info(
            f"EpicChunker initialise: {min_tokens}-{max_tokens} tokens, "
            f"overlap {overlap_tokens}"
        )

    def detect_epic_type(self, filename: str) -> str:
        """Detecte le type d'epopee depuis le nom de fichier.

        Args:
            filename: Nom du fichier (stem, sans extension)

        Returns:
            Type d'epopee: "bible", "iliad", "odyssey", "mahabharata", "aeneid", "generic"
        """
        filename_lower = filename.lower()

        if any(x in filename_lower for x in ["bible", "genesis", "exodus", "kjv", "testament"]):
            return "bible"
        elif "iliad" in filename_lower:
            return "iliad"
        elif "odyss" in filename_lower:
            return "odyssey"
        elif any(x in filename_lower for x in ["mahab", "bharat"]):
            return "mahabharata"
        elif any(x in filename_lower for x in ["aeneid", "virgil", "eneid"]):
            return "aeneid"

        return "generic"

    def extract_citation(self, text: str, epic_type: str) -> str:
        """Extrait la reference de citation du debut du chunk.

        Args:
            text: Texte du chunk
            epic_type: Type d'epopee

        Returns:
            Reference formatee (ex: "Genesis 1:1-15", "Iliad Book 1, lines 1-50")
        """
        if epic_type not in self.CITATION_PATTERNS:
            return "ref_unknown"

        patterns = self.CITATION_PATTERNS[epic_type]
        citations = []

        # Chercher dans les 500 premiers caracteres
        search_text = text[:500]

        if epic_type == "bible":
            book_match = re.search(patterns["book"], search_text, re.IGNORECASE)
            verse_match = re.search(patterns["verse"], search_text)
            if book_match and verse_match:
                citations.append(f"{book_match.group(0)} {verse_match.group(1)}")
            elif book_match:
                citations.append(book_match.group(0))

        elif epic_type in ["iliad", "odyssey", "aeneid"]:
            book_match = re.search(patterns["book"], search_text, re.IGNORECASE)
            line_match = re.search(patterns.get("line", ""), search_text)
            if book_match:
                ref = f"Book {book_match.group(1)}"
                if line_match:
                    ref += f", lines {line_match.group(1)}"
                citations.append(ref)

        elif epic_type == "mahabharata":
            parva_match = re.search(patterns["parva"], search_text, re.IGNORECASE)
            section_match = re.search(patterns["section"], search_text)
            if parva_match:
                ref = parva_match.group(0)
                if section_match:
                    ref += f", Section {section_match.group(1)}"
                citations.append(ref)

        return citations[0] if citations else f"{epic_type}_chunk"

    def chunk_text(
        self,
        text: str,
        epic_type: str,
        source_file: str
    ) -> List[Document]:
        """Chunke un texte epique en documents.

        Args:
            text: Texte complet de l'epopee
            epic_type: Type d'epopee
            source_file: Chemin du fichier source

        Returns:
            Liste de Documents avec metadata
        """
        chunks = []
        separators = self.SEPARATORS.get(epic_type, self.SEPARATORS["generic"])

        # Strategie: split recursif avec separateurs
        segments = self._recursive_split(text, separators, self.min_chars, self.max_chars)

        for i, segment in enumerate(segments):
            # Extraire citation
            citation = self.extract_citation(segment, epic_type)

            # Generer IDs uniques
            doc_id = f"epic_{epic_type}_{Path(source_file).stem}"
            chunk_id = f"{doc_id}_chunk_{i:04d}"

            # Metadata
            metadata = {
                "source": source_file,
                "epic_type": epic_type,
                "citation": citation,
                "chunk_index": i,
                "total_chunks": len(segments),  # sera mis a jour
                "profile": "epic_biography",
                "doc_id": doc_id,
                "chunk_id": chunk_id,
                "chunk_tokens": len(segment) // 4  # approximatif
            }

            chunks.append(Document(page_content=segment, metadata=metadata))

        # Mettre a jour total_chunks
        for chunk in chunks:
            chunk.metadata["total_chunks"] = len(chunks)

        logger.info(
            f"Chunke {source_file}: {len(chunks)} chunks ({epic_type})"
        )

        return chunks

    def _recursive_split(
        self,
        text: str,
        separators: List[str],
        min_size: int,
        max_size: int
    ) -> List[str]:
        """Split recursif avec separateurs hierarchiques.

        Args:
            text: Texte a splitter
            separators: Liste de separateurs par ordre de preference
            min_size: Taille minimum d'un chunk
            max_size: Taille maximum d'un chunk

        Returns:
            Liste de segments
        """
        if len(text) <= max_size:
            return [text] if len(text) >= min_size else []

        # Essayer chaque separateur
        for sep in separators:
            if sep in text:
                parts = text.split(sep)

                # Regrouper les parties pour atteindre min_size
                chunks = []
                current_chunk = ""

                for part in parts:
                    if len(current_chunk) + len(part) + len(sep) < max_size:
                        current_chunk += (sep if current_chunk else "") + part
                    else:
                        if len(current_chunk) >= min_size:
                            chunks.append(current_chunk)
                        current_chunk = part

                        # Appliquer overlap
                        if chunks and self.overlap_chars > 0:
                            overlap_text = chunks[-1][-self.overlap_chars:]
                            current_chunk = overlap_text + sep + current_chunk

                # Dernier chunk
                if len(current_chunk) >= min_size:
                    chunks.append(current_chunk)

                if chunks:
                    return chunks

        # Fallback: decoupage brut
        chunks = []
        for i in range(0, len(text), max_size - self.overlap_chars):
            chunk = text[i:i + max_size]
            if len(chunk) >= min_size:
                chunks.append(chunk)

        return chunks

    def chunk_file(self, file_path: Path) -> List[Document]:
        """Chunke un fichier epique.

        Args:
            file_path: Chemin vers le fichier (.txt, .md)

        Returns:
            Liste de Documents
        """
        if not file_path.exists():
            logger.error(f"Fichier introuvable: {file_path}")
            return []

        # Lire le fichier
        try:
            text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = file_path.read_text(encoding="latin-1")

        # Detecter type
        epic_type = self.detect_epic_type(file_path.stem)

        # Chunker
        return self.chunk_text(text, epic_type, str(file_path))

    def chunk_directory(
        self,
        directory: Path,
        extensions: List[str] = [".txt", ".md"]
    ) -> Tuple[List[Document], Dict[str, int]]:
        """Chunke tous les fichiers epiques d'un repertoire.

        Args:
            directory: Repertoire contenant les epopees
            extensions: Extensions de fichiers a traiter

        Returns:
            Tuple (liste de Documents, stats par type d'epopee)
        """
        if not directory.exists():
            logger.error(f"Repertoire introuvable: {directory}")
            return [], {}

        all_chunks = []
        stats = {}

        for ext in extensions:
            for file_path in directory.glob(f"*{ext}"):
                chunks = self.chunk_file(file_path)
                all_chunks.extend(chunks)

                # Compter par type
                if chunks:
                    epic_type = chunks[0].metadata.get("epic_type", "unknown")
                    stats[epic_type] = stats.get(epic_type, 0) + len(chunks)

        logger.info(
            f"Repertoire {directory}: {len(all_chunks)} chunks total. "
            f"Stats: {stats}"
        )

        return all_chunks, stats

    def create_parent_child_hierarchy(
        self,
        chunks: List[Document],
        child_size_tokens: int = 600
    ) -> Tuple[List[Document], List[Document]]:
        """Cree hierarchie parent/enfant pour retrieval.

        Les parents sont les chunks epiques (2k-5k tokens).
        Les enfants sont des sous-chunks pour recherche (600 tokens).

        Args:
            chunks: Chunks parents epiques
            child_size_tokens: Taille des enfants en tokens

        Returns:
            Tuple (parents, children)
        """
        parents = chunks
        children = []
        child_size_chars = child_size_tokens * 4

        for parent in parents:
            parent_id = parent.metadata.get("chunk_id", str(uuid.uuid4()))
            parent_text = parent.page_content

            # Splitter le parent en enfants
            child_texts = self._recursive_split(
                parent_text,
                [". ", "\n", " "],
                child_size_chars // 2,  # min
                child_size_chars         # max
            )

            for j, child_text in enumerate(child_texts):
                child_metadata = parent.metadata.copy()
                child_metadata["parent_id"] = parent_id
                child_metadata["child_index"] = j
                child_metadata["is_child"] = True
                child_metadata["child_id"] = f"{parent_id}_child_{j:03d}"

                children.append(Document(
                    page_content=child_text,
                    metadata=child_metadata
                ))

        logger.info(
            f"Hierarchie creee: {len(parents)} parents, {len(children)} enfants"
        )

        return parents, children


# =============================================================================
# Test du module
# =============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=== Test EpicChunker ===\n")

    chunker = EpicChunker()

    # Test detection type
    test_files = [
        "Bible_KJV_Genesis",
        "Iliad_Homer",
        "odyssey_homer",
        "Mahabharata_complete",
        "Aeneid_Virgil",
        "random_text"
    ]

    print("Detection types:")
    for f in test_files:
        etype = chunker.detect_epic_type(f)
        print(f"  {f} -> {etype}")

    # Test extraction citation
    print("\nExtraction citations:")
    test_texts = [
        ("Genesis 1:1 In the beginning God created...", "bible"),
        ("Book 1 Sing, O goddess, the anger of Achilles...", "iliad"),
        ("Adi Parva Section 1 Om! Having bowed down...", "mahabharata"),
    ]

    for text, etype in test_texts:
        cite = chunker.extract_citation(text, etype)
        print(f"  [{etype}] {text[:30]}... -> {cite}")

    print("\n=== Test termine ===")
