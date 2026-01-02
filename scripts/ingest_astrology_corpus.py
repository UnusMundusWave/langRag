"""Ingestion corpus astrologique (EPUBs + PDFs)

Script spécialisé pour ingérer livres astrologiques dans ChromaDB.
Supporte: PDF, EPUB, TXT, MD

Usage:
  python scripts/ingest_astrology_corpus.py --input "d:\Resultats\astro" --reset
  python scripts/ingest_astrology_corpus.py --input "d:\Resultats\astro"
"""
import argparse
import logging
from pathlib import Path
import sys
from datetime import datetime

# Ajout chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager
from src.ingestion.document_loader import DocumentLoader
from src.ingestion.text_splitter import TextSplitterManager
from src.ingestion.indexer import IngestionPipeline

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Point d'entrée CLI ingestion corpus astrologique"""

    parser = argparse.ArgumentParser(
        description="Ingestion corpus astrologique dans ChromaDB",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples:
  # Ingestion complète avec reset
  python scripts/ingest_astrology_corpus.py --input "d:\\Resultats\\astro" --reset

  # Ajout nouveaux livres (sans reset)
  python scripts/ingest_astrology_corpus.py --input "d:\\Resultats\\astro"

Formats supportés:
  - PDF (.pdf)
  - EPUB (.epub)
  - Texte (.txt)
  - Markdown (.md)
        """
    )

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Chemin répertoire corpus astrologique (ex: d:\\Resultats\\astro)"
    )

    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset collection ChromaDB avant ingestion (ATTENTION: supprime données existantes!)"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.EMBEDDING_BATCH_SIZE,
        help=f"Taille batch pour embeddings (défaut: {config.EMBEDDING_BATCH_SIZE})"
    )

    args = parser.parse_args()

    input_path = Path(args.input)

    # Validation chemin
    if not input_path.exists():
        logger.error(f"[ERROR] Répertoire introuvable: {input_path}")
        return 1

    # Affichage config
    print("=" * 70)
    print("  INGESTION CORPUS ASTROLOGIQUE")
    print("=" * 70)
    print(f"Input:        {input_path}")
    print(f"Profile:      astrology")
    print(f"Reset:        {'OUI (WARNING)' if args.reset else 'Non'}")
    print(f"Batch size:   {args.batch_size}")
    print(f"Formats:      .pdf, .epub, .txt, .md")
    print("=" * 70)
    print()

    if args.reset:
        confirmation = input("WARNING: Reset va SUPPRIMER toutes les donnees astrologiques existantes. Continuer? (oui/non): ")
        if confirmation.lower() != "oui":
            print("Annulé.")
            return 0

    # Initialisation composants
    print("[1/4] Initialisation composants...")

    try:
        embedding_manager = EmbeddingManager()
        vectorstore = create_vectorstore_manager(embedding_manager)
        document_loader = DocumentLoader()
        text_splitter = TextSplitterManager()
        pipeline = IngestionPipeline(vectorstore, document_loader, text_splitter)

        print("[OK] Composants initialisés\n")

    except Exception as e:
        logger.error(f"Erreur initialisation: {e}", exc_info=True)
        print(f"\n[ERROR] Erreur: {e}")
        return 1

    # Reset si demandé
    if args.reset:
        print("[2/4] Reset collection ChromaDB (profil astrology)...")
        try:
            # Supprimer uniquement documents du profil astrology
            collection = vectorstore.collection

            # Récupérer IDs des documents astrology
            results = collection.get(
                where={"profile": "astrology"},
                include=["metadatas"]
            )

            if results["ids"]:
                collection.delete(ids=results["ids"])
                print(f"[OK] {len(results['ids'])} documents astrologiques supprimés\n")
            else:
                print("[OK] Aucun document astrologique existant\n")

        except Exception as e:
            logger.error(f"Erreur reset: {e}", exc_info=True)
            print(f"[ERROR] Erreur reset: {e}")
            return 1
    else:
        print("[2/4] Pas de reset (ajout incrémental)\n")

    # Scan corpus
    print("[3/4] Scan corpus astrologique...")
    try:
        # Compter fichiers par format
        formats_supported = document_loader.get_supported_formats()
        files_by_format = {}

        for fmt in formats_supported:
            files = list(input_path.glob(f"**/*{fmt}"))
            if files:
                files_by_format[fmt] = len(files)
                print(f"  {fmt:6s}: {len(files):3d} fichier(s)")

        total_files = sum(files_by_format.values())

        if total_files == 0:
            print(f"\n[ERROR] Aucun fichier supporté trouvé dans {input_path}")
            print(f"   Formats supportés: {', '.join(formats_supported)}")
            return 1

        print(f"\n  Total: {total_files} fichier(s) à ingérer")
        print()

    except Exception as e:
        logger.error(f"Erreur scan: {e}", exc_info=True)
        print(f"[ERROR] Erreur scan: {e}")
        return 1

    # Ingestion
    print("[4/4] Ingestion corpus...")
    start_time = datetime.now()

    try:
        stats = pipeline.ingest_directory(
            directory=input_path,
            profile="astrology",
            batch_size=args.batch_size
        )

        duration = (datetime.now() - start_time).total_seconds()

        print("\n" + "=" * 70)
        print("  INGESTION TERMINÉE")
        print("=" * 70)
        print(f"Documents chargés:      {stats['documents_loaded']}")
        print(f"Chunks créés:           {stats['chunks_created']}")
        print(f"Chunks indexés:         {stats['chunks_created']}")
        print(f"Durée:                  {duration:.1f}s")
        print(f"Vitesse:                {stats['chunks_created'] / duration:.1f} chunks/s")
        print("=" * 70)
        print()
        print("Prochaine étape: Analyser un thème astral")
        print("  python scripts/analyze_astrology_chart.py --chart data/example_chart.json")
        print()

        return 0

    except Exception as e:
        logger.error(f"Erreur ingestion: {e}", exc_info=True)
        print(f"\n[ERROR] Erreur ingestion: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
