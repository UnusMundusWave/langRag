"""Extraction automatique des métadonnées PDF.

Extrait titre et auteur depuis:
1. Métadonnées XMP/Dublin Core du PDF
2. Premières pages via LLM (fallback)
3. Nom de fichier nettoyé (fallback final)

Usage:
    from src.ingestion.metadata_extractor import MetadataExtractor

    extractor = MetadataExtractor(llm_client=my_llm)
    meta = extractor.extract_from_pdf(Path("book.pdf"))
    # {"title": "L'Astrologie Karmique", "author": "Sylvie Chermet-Carroy"}
"""
from pypdf import PdfReader
from pathlib import Path
from typing import Optional, Dict
import logging
import json
import re

logger = logging.getLogger(__name__)


class MetadataExtractor:
    """Extrait titre/auteur des documents via métadonnées ou LLM."""

    def __init__(self, llm_client=None):
        """Initialise l'extracteur.

        Args:
            llm_client: Client LLM optionnel pour extraction par analyse de texte
        """
        self.llm = llm_client

    def extract_from_pdf(self, pdf_path: Path) -> Dict[str, Optional[str]]:
        """Extrait métadonnées du PDF.

        Ordre de priorité:
        1. Métadonnées XMP/Dublin Core intégrées
        2. Analyse LLM des premières pages (si LLM disponible)
        3. Nom de fichier nettoyé

        Args:
            pdf_path: Chemin vers le fichier PDF

        Returns:
            {"title": str|None, "author": str|None}
        """
        result = {"title": None, "author": None}
        pdf_path = Path(pdf_path)

        try:
            reader = PdfReader(str(pdf_path))
            meta = reader.metadata

            if meta:
                # Essayer différentes clés de métadonnées
                result["title"] = (
                    meta.get("/Title") or
                    meta.get("title") or
                    meta.get("/dc:title")
                )
                result["author"] = (
                    meta.get("/Author") or
                    meta.get("author") or
                    meta.get("/dc:creator")
                )

                # Nettoyer les valeurs
                if result["title"]:
                    result["title"] = self._clean_metadata_value(result["title"])
                if result["author"]:
                    result["author"] = self._clean_metadata_value(result["author"])

                logger.debug(f"Métadonnées PDF: title={result['title']}, author={result['author']}")

            # Si pas de titre, essayer LLM
            if not result["title"] and self.llm:
                logger.info(f"Extraction LLM pour {pdf_path.name}...")
                llm_result = self._extract_via_llm(reader)
                if llm_result["title"]:
                    result["title"] = llm_result["title"]
                if llm_result["author"] and not result["author"]:
                    result["author"] = llm_result["author"]

        except Exception as e:
            logger.warning(f"Échec extraction métadonnées {pdf_path}: {e}")

        # Fallback final: nom de fichier nettoyé
        if not result["title"]:
            result["title"] = self._clean_filename(pdf_path.stem)
            logger.debug(f"Fallback nom fichier: {result['title']}")

        return result

    def extract_from_epub(self, epub_path: Path) -> Dict[str, Optional[str]]:
        """Extrait métadonnées d'un EPUB.

        Args:
            epub_path: Chemin vers le fichier EPUB

        Returns:
            {"title": str|None, "author": str|None}
        """
        result = {"title": None, "author": None}

        try:
            import ebooklib
            from ebooklib import epub

            book = epub.read_epub(str(epub_path))

            # Titre
            title_meta = book.get_metadata('DC', 'title')
            if title_meta:
                result["title"] = title_meta[0][0]

            # Auteur
            creator_meta = book.get_metadata('DC', 'creator')
            if creator_meta:
                result["author"] = creator_meta[0][0]

        except ImportError:
            logger.warning("ebooklib non disponible pour extraction EPUB")
        except Exception as e:
            logger.warning(f"Échec extraction EPUB {epub_path}: {e}")

        # Fallback
        if not result["title"]:
            result["title"] = self._clean_filename(epub_path.stem)

        return result

    def extract(self, file_path: Path) -> Dict[str, Optional[str]]:
        """Extrait métadonnées selon le type de fichier.

        Args:
            file_path: Chemin vers le fichier

        Returns:
            {"title": str|None, "author": str|None}
        """
        file_path = Path(file_path)
        ext = file_path.suffix.lower()

        if ext == ".pdf":
            return self.extract_from_pdf(file_path)
        elif ext == ".epub":
            return self.extract_from_epub(file_path)
        else:
            # Autres formats: utiliser nom de fichier
            return {
                "title": self._clean_filename(file_path.stem),
                "author": None
            }

    def _extract_via_llm(self, reader: PdfReader) -> Dict[str, Optional[str]]:
        """Utilise LLM pour extraire titre/auteur des premières pages.

        Args:
            reader: PdfReader du document

        Returns:
            {"title": str|None, "author": str|None}
        """
        # Extraire texte des premières pages
        first_pages = ""
        for i in range(min(3, len(reader.pages))):
            try:
                page_text = reader.pages[i].extract_text()
                if page_text:
                    first_pages += page_text[:2000] + "\n\n"
            except Exception:
                continue

        if not first_pages.strip():
            return {"title": None, "author": None}

        prompt = f"""Extrais le titre et l'auteur de ce document.

TEXTE DES PREMIÈRES PAGES:
{first_pages[:4000]}

Réponds UNIQUEMENT au format JSON valide (sans markdown, sans ```):
{{"title": "Le titre exact du livre", "author": "Prénom Nom de l'auteur"}}

Si tu ne trouves pas l'information, utilise null.
"""

        try:
            response = self.llm.generate(prompt, temperature=0.1, max_tokens=200)

            # Nettoyer la réponse (retirer markdown si présent)
            response = response.strip()
            if response.startswith("```"):
                response = re.sub(r'^```json?\s*', '', response)
                response = re.sub(r'\s*```$', '', response)

            data = json.loads(response)
            return {
                "title": data.get("title"),
                "author": data.get("author")
            }
        except json.JSONDecodeError as e:
            logger.warning(f"Réponse LLM non-JSON: {e}")
            return {"title": None, "author": None}
        except Exception as e:
            logger.warning(f"Erreur extraction LLM: {e}")
            return {"title": None, "author": None}

    def _clean_metadata_value(self, value: str) -> str:
        """Nettoie une valeur de métadonnée.

        Args:
            value: Valeur brute

        Returns:
            Valeur nettoyée
        """
        if not value:
            return ""

        # Retirer espaces superflus
        value = " ".join(value.split())

        # Retirer caractères non imprimables
        value = "".join(c for c in value if c.isprintable())

        return value.strip()

    def _clean_filename(self, stem: str) -> str:
        """Nettoie un nom de fichier pour en faire un titre.

        Args:
            stem: Nom de fichier sans extension

        Returns:
            Titre nettoyé
        """
        clean = stem

        # Retirer suffixes courants (Z-Library, etc.)
        suffixes_to_remove = [
            " (Z-Library)",
            "... (Z-Library)",
            " Z-Library",
            "_Z-Library",
            "...",
            " - libgen",
            "_libgen"
        ]
        for suffix in suffixes_to_remove:
            clean = clean.replace(suffix, "")

        # Remplacer underscores et tirets multiples par espaces
        clean = re.sub(r'[_-]+', ' ', clean)

        # Nettoyer espaces multiples
        clean = " ".join(clean.split())

        # Tronquer si trop long
        if len(clean) > 80:
            clean = clean[:77] + "..."

        return clean.strip()


# ============================================================================
# Test Module
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)

    print("=== Test MetadataExtractor ===\n")

    extractor = MetadataExtractor()

    # Test nettoyage nom fichier
    test_names = [
        "L' astrologie karmique - Sylvie Chermet-Carroy",
        "LAstrologie pour les Nuls, poche, 2e... (Z-Library)",
        "Linda Goodmans Sun Signs How To Reall... (Z-Library)",
        "some_book_with_underscores"
    ]

    print("Test nettoyage noms de fichiers:")
    for name in test_names:
        cleaned = extractor._clean_filename(name)
        print(f"  '{name[:40]}...' -> '{cleaned}'")

    print("\n=== Test terminé ===")
