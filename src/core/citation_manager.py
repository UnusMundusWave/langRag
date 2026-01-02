"""
Gestionnaire de Citations des Sources RAG.

Fournit:
- Chargement JSON avec cache
- Résolution source_path → citation formatée
- Granularité au niveau des chapitres
- Fallback vers nom de fichier si pas de mapping

Usage:
    from src.core.citation_manager import resolve_citation, enrich_metadata_with_citation

    # Fonction simple
    citation = resolve_citation("path/to/document.pdf", page=45)
    # Retourne: "L'Astrologie Karmique, Ch. 3 - Les Noeuds Lunaires"

    # Enrichir metadata
    meta = {"source": "path/to/book.pdf", "page": 55}
    enriched = enrich_metadata_with_citation(meta)
    # enriched["display_name"] = "L'Astrologie Karmique, Ch. 3 - Les Noeuds Lunaires"
"""

from pathlib import Path
from typing import Optional, Dict, List, Any
from dataclasses import dataclass, field
import json
import logging

logger = logging.getLogger(__name__)


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class Chapter:
    """Définition d'un chapitre avec bornes page/chunk."""
    number: int
    title: str
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    chunk_index_start: Optional[int] = None
    chunk_index_end: Optional[int] = None

    def contains_page(self, page: int) -> bool:
        """Vérifie si la page est dans ce chapitre."""
        if self.page_start is None or self.page_end is None:
            return False
        return self.page_start <= page <= self.page_end

    def contains_chunk(self, chunk_index: int) -> bool:
        """Vérifie si le chunk est dans ce chapitre."""
        if self.chunk_index_start is None or self.chunk_index_end is None:
            return False
        return self.chunk_index_start <= chunk_index <= self.chunk_index_end


@dataclass
class SourceCitation:
    """Informations de citation d'un document source."""
    title: str
    author: Optional[str] = None
    short_title: Optional[str] = None
    default_citation: Optional[str] = None
    year: Optional[int] = None  # Année de publication
    publisher: Optional[str] = None  # Éditeur
    isbn: Optional[str] = None  # ISBN
    chapters: List[Chapter] = field(default_factory=list)

    def __post_init__(self):
        # Convertir les dict en objets Chapter
        self.chapters = [
            Chapter(**ch) if isinstance(ch, dict) else ch
            for ch in self.chapters
        ]
        # Générer citation par défaut si absente
        if not self.default_citation:
            self.default_citation = self._generate_default_citation()

    def _generate_default_citation(self) -> str:
        """Génère le format de citation par défaut."""
        if self.author:
            return f"{self.title} ({self.author})"
        return self.title

    def get_chapter_by_page(self, page: int) -> Optional[Chapter]:
        """Trouve le chapitre contenant la page donnée."""
        for chapter in self.chapters:
            if chapter.contains_page(page):
                return chapter
        return None

    def get_chapter_by_chunk(self, chunk_index: int) -> Optional[Chapter]:
        """Trouve le chapitre contenant le chunk donné."""
        for chapter in self.chapters:
            if chapter.contains_chunk(chunk_index):
                return chapter
        return None

    def format_citation(
        self,
        page: Optional[int] = None,
        chunk_index: Optional[int] = None,
        include_author: bool = False
    ) -> str:
        """Formate la citation avec info chapitre optionnelle.

        Args:
            page: Numéro de page (pour lookup chapitre)
            chunk_index: Index de chunk (pour lookup chapitre)
            include_author: Inclure l'auteur dans la citation

        Returns:
            Citation formatée
            Exemple: "L'Astrologie Karmique, Ch. 3 - Les Noeuds Lunaires"
        """
        # Chercher le chapitre
        chapter = None
        if page is not None:
            chapter = self.get_chapter_by_page(page)
        elif chunk_index is not None:
            chapter = self.get_chapter_by_chunk(chunk_index)

        # Construire la citation
        base_title = self.short_title or self.title

        if chapter:
            citation = f"{base_title}, Ch. {chapter.number} - {chapter.title}"
        else:
            citation = base_title

        if include_author and self.author:
            citation = f"{citation} ({self.author})"

        return citation


# ============================================================================
# Citation Manager (Singleton)
# ============================================================================

class CitationManager:
    """Gestionnaire des mappings de citations sources.

    Pattern Singleton avec chargement lazy et cache.
    """

    _instance: Optional['CitationManager'] = None
    _initialized: bool = False

    def __new__(cls, config_path: Optional[Path] = None):
        """Pattern Singleton."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, config_path: Optional[Path] = None):
        """Initialise le gestionnaire de citations.

        Args:
            config_path: Chemin vers source_citations.json
                        Par défaut: config/source_citations.json
        """
        if self._initialized:
            return

        if config_path is None:
            # Détecter le chemin du projet
            current_file = Path(__file__).resolve()
            project_root = current_file.parent.parent.parent
            config_path = project_root / "config" / "source_citations.json"

        self._config_path = Path(config_path)
        self._sources: Dict[str, SourceCitation] = {}
        self._version: str = "1.0"
        self._load_config()
        self._initialized = True

        logger.info(f"CitationManager initialisé avec {len(self._sources)} sources")

    def _load_config(self) -> None:
        """Charge les mappings de citations depuis le fichier JSON."""
        if not self._config_path.exists():
            logger.warning(f"Config citations non trouvée: {self._config_path}")
            logger.info("Création d'une config vide...")
            self._save_empty_config()
            return

        try:
            with open(self._config_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            self._version = data.get('version', '1.0')
            sources_data = data.get('sources', {})

            # Champs valides pour SourceCitation
            valid_fields = {'title', 'author', 'short_title', 'default_citation',
                           'year', 'publisher', 'isbn', 'chapters'}

            for stem, source_data in sources_data.items():
                # Filtrer les champs inconnus pour éviter les erreurs
                filtered_data = {k: v for k, v in source_data.items() if k in valid_fields}
                self._sources[stem] = SourceCitation(**filtered_data)

            logger.info(f"Chargé {len(self._sources)} mappings de citations (v{self._version})")

        except json.JSONDecodeError as e:
            logger.error(f"JSON invalide dans config citations: {e}")
            self._sources = {}
        except Exception as e:
            logger.error(f"Échec chargement config citations: {e}")
            self._sources = {}

    def _save_empty_config(self) -> None:
        """Crée un fichier de configuration vide."""
        self._config_path.parent.mkdir(parents=True, exist_ok=True)

        empty_config = {
            "version": "1.0",
            "sources": {}
        }

        with open(self._config_path, 'w', encoding='utf-8') as f:
            json.dump(empty_config, f, indent=2, ensure_ascii=False)

        logger.info(f"Config citations vide créée: {self._config_path}")

    def reload(self) -> None:
        """Force le rechargement depuis le disque."""
        self._sources = {}
        self._load_config()

    def get_source(self, file_stem: str) -> Optional[SourceCitation]:
        """Récupère une citation source par file stem.

        Args:
            file_stem: Nom de fichier sans extension (Path.stem)

        Returns:
            SourceCitation ou None si non trouvé
        """
        return self._sources.get(file_stem)

    def get_citation(
        self,
        source_path: str,
        page: Optional[int] = None,
        chunk_index: Optional[int] = None,
        include_author: bool = False
    ) -> str:
        """Résout un chemin source vers une citation formatée.

        Args:
            source_path: Chemin complet ou nom de fichier
            page: Numéro de page pour résolution chapitre
            chunk_index: Index de chunk pour résolution chapitre
            include_author: Inclure l'auteur

        Returns:
            Citation formatée ou fallback vers nom de fichier

        Example:
            >>> manager.get_citation("data/raw/astro/L' astrologie karmique.pdf", page=55)
            "L'Astrologie Karmique, Ch. 3 - Les Noeuds Lunaires"
        """
        # Extraire le stem du chemin
        path = Path(source_path)
        file_stem = path.stem

        # Chercher dans les mappings
        source = self._sources.get(file_stem)

        if source:
            return source.format_citation(
                page=page,
                chunk_index=chunk_index,
                include_author=include_author
            )

        # Fallback: nettoyer le nom de fichier
        return self._format_fallback(file_stem)

    def _format_fallback(self, file_stem: str) -> str:
        """Formate une citation fallback depuis le nom de fichier.

        Nettoie le nom de fichier pour l'affichage:
        - Retire les suffixes Z-Library
        - Remplace les underscores par des espaces
        """
        clean = file_stem

        # Retirer suffixes courants
        for suffix in [" (Z-Library)", "... (Z-Library)", "_Z-Library", "..."]:
            clean = clean.replace(suffix, "")

        # Remplacer underscores
        clean = clean.replace("_", " ")

        # Tronquer les noms longs
        if len(clean) > 60:
            clean = clean[:57] + "..."

        return clean.strip()

    def add_source(self, file_stem: str, citation: SourceCitation) -> None:
        """Ajoute ou met à jour un mapping de citation.

        Args:
            file_stem: Nom de fichier sans extension
            citation: Objet SourceCitation
        """
        self._sources[file_stem] = citation
        logger.info(f"Ajouté mapping citation: {file_stem} -> {citation.title}")

    def auto_register_source(
        self,
        file_stem: str,
        title: str,
        author: Optional[str] = None,
        save: bool = True
    ) -> SourceCitation:
        """Enregistre automatiquement une nouvelle source.

        Appelé lors de l'ingestion pour créer automatiquement
        une entrée dans source_citations.json si la source est inconnue.

        Args:
            file_stem: Nom de fichier sans extension
            title: Titre du document
            author: Auteur optionnel
            save: Sauvegarder immédiatement dans le fichier JSON

        Returns:
            SourceCitation créé ou existant

        Example:
            >>> manager.auto_register_source(
            ...     "L' astrologie karmique - Sylvie Chermet-Carroy",
            ...     title="L'Astrologie Karmique",
            ...     author="Sylvie Chermet-Carroy"
            ... )
        """
        # Si déjà enregistré, retourner l'existant
        if file_stem in self._sources:
            logger.debug(f"Source déjà enregistrée: {file_stem}")
            return self._sources[file_stem]

        # Créer short_title (max 30 chars)
        short_title = title[:30] if len(title) > 30 else title

        # Créer nouvelle citation
        citation = SourceCitation(
            title=title,
            author=author,
            short_title=short_title,
            chapters=[]  # À remplir manuellement plus tard
        )

        # Enregistrer
        self._sources[file_stem] = citation
        logger.info(f"Auto-registered source: {file_stem} -> {title}")

        # Sauvegarder si demandé
        if save:
            self.save()

        return citation

    def save(self) -> None:
        """Sauvegarde les mappings actuels dans le fichier JSON."""
        data = {
            "version": self._version,
            "sources": {
                stem: {
                    "title": src.title,
                    "author": src.author,
                    "short_title": src.short_title,
                    "default_citation": src.default_citation,
                    "year": src.year,
                    "publisher": src.publisher,
                    "isbn": src.isbn,
                    "chapters": [
                        {
                            "number": ch.number,
                            "title": ch.title,
                            "page_start": ch.page_start,
                            "page_end": ch.page_end,
                            "chunk_index_start": ch.chunk_index_start,
                            "chunk_index_end": ch.chunk_index_end
                        }
                        for ch in src.chapters
                    ]
                }
                for stem, src in self._sources.items()
            }
        }

        with open(self._config_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info(f"Sauvegardé {len(self._sources)} mappings de citations")

    def list_sources(self) -> List[str]:
        """Liste tous les stems de sources configurés."""
        return list(self._sources.keys())


# ============================================================================
# Fonctions Utilitaires (API Module-level)
# ============================================================================

_manager: Optional[CitationManager] = None


def get_citation_manager() -> CitationManager:
    """Récupère l'instance singleton du CitationManager."""
    global _manager
    if _manager is None:
        _manager = CitationManager()
    return _manager


def resolve_citation(
    source_path: str,
    page: Optional[int] = None,
    chunk_index: Optional[int] = None,
    include_author: bool = False
) -> str:
    """Résout un chemin source vers une citation formatée.

    Fonction de commodité pour l'API simple.

    Args:
        source_path: Chemin complet ou nom de fichier
        page: Numéro de page pour résolution chapitre
        chunk_index: Index de chunk pour résolution chapitre
        include_author: Inclure l'auteur dans la citation

    Returns:
        Citation formatée

    Example:
        >>> resolve_citation("data/raw/astro/book.pdf", page=55)
        "L'Astrologie Karmique, Ch. 3 - Les Noeuds Lunaires"
    """
    return get_citation_manager().get_citation(
        source_path=source_path,
        page=page,
        chunk_index=chunk_index,
        include_author=include_author
    )


def enrich_metadata_with_citation(metadata: dict) -> dict:
    """Enrichit les metadata d'un document avec display_name.

    Ajoute la clé 'display_name' aux metadata basée sur le chemin source.
    Préserve les metadata originales, ajoute seulement le nouveau champ.

    Args:
        metadata: Dict metadata avec clé 'source'

    Returns:
        Dict metadata avec clé 'display_name' ajoutée

    Example:
        >>> meta = {"source": "path/to/book.pdf", "page": 55}
        >>> enriched = enrich_metadata_with_citation(meta)
        >>> enriched["display_name"]
        "L'Astrologie Karmique, Ch. 3 - Les Noeuds Lunaires"
    """
    enriched = metadata.copy()

    source = metadata.get('source', '')
    page = metadata.get('page')
    chunk_index = metadata.get('chunk_index')

    enriched['display_name'] = resolve_citation(
        source_path=source,
        page=page,
        chunk_index=chunk_index
    )

    return enriched


# ============================================================================
# Test Module
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=== Test CitationManager ===\n")

    # Test singleton
    manager1 = CitationManager()
    manager2 = CitationManager()
    print(f"Test singleton: {manager1 is manager2}")

    # Test liste sources
    sources = manager1.list_sources()
    print(f"Sources configurées: {sources}")

    # Test resolve_citation
    test_cases = [
        ("L' astrologie karmique - Sylvie Chermet-Carroy.epub", None, None),
        ("L' astrologie karmique - Sylvie Chermet-Carroy.epub", 55, None),
        ("L' astrologie karmique - Sylvie Chermet-Carroy.pdf", 30, None),
        ("fichier_inconnu.pdf", None, None),
    ]

    print("\nTest résolutions:")
    for source, page, chunk in test_cases:
        citation = resolve_citation(source, page=page, chunk_index=chunk)
        print(f"  {source[:40]}... page={page} -> {citation}")

    # Test enrichissement metadata
    print("\nTest enrichissement metadata:")
    meta = {"source": "L' astrologie karmique - Sylvie Chermet-Carroy.pdf", "page": 55, "profile": "astrology"}
    enriched = enrich_metadata_with_citation(meta)
    print(f"  Original: {meta.get('source', '')[:40]}...")
    print(f"  Display:  {enriched.get('display_name', '')}")

    print("\n=== Test terminé ===")
