"""CLI query RAG interactif"""
import argparse
import logging
from pathlib import Path
import sys

# Ajout chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from colorama import Fore, Style, init
from config.config import config
from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager
from src.core.docstore_manager import DocStoreManager
from src.core.retriever_manager import SovereignRetriever, RetrievalMode
from src.core.llm_client import LMStudioClient
from src.graphs.simple_rag_graph import SimpleRagGraph
from src.graphs.profiles.astrology_graph import AstrologyGraph

# Setup
init(autoreset=True)  # Colorama pour Windows
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_header():
    """Afficher header CLI"""
    print(f"{Fore.CYAN}{'=' * 70}")
    print(f"{Fore.YELLOW}  LangRag - Query RAG Interactif")
    print(f"{Fore.CYAN}{'=' * 70}{Style.RESET_ALL}")


def print_result(result: dict):
    """Afficher résultat formaté

    Args:
        result: Dict avec question, documents, answer, metadata
    """
    print(f"\n{Fore.CYAN}{'=' * 70}")
    print(f"{Fore.YELLOW}QUESTION")
    print(f"{Fore.CYAN}{'=' * 70}")
    print(f"{Fore.WHITE}{result.get('question', 'Question inconnue')}")

    # Documents récupérés
    docs = result.get("documents", [])
    print(f"\n{Fore.GREEN}DOCUMENTS RECUPERES ({len(docs)})")
    print(f"{Fore.CYAN}{'-' * 70}")

    if not docs:
        print(f"{Fore.RED}Aucun document pertinent trouvé.")
    else:
        # Afficher seulement les 5 premiers pour ne pas saturer la console
        for i, doc in enumerate(docs[:5], 1):
            if hasattr(doc, 'metadata'):
                # Format LangChain Document
                source = doc.metadata.get('source', 'unknown')
                score = doc.metadata.get('distance', 0.0)
                content = doc.page_content
            else:
                # Format dict (utilisé par quick_query)
                source = doc.get('metadata', {}).get('source', 'unknown')
                score = doc.get('score', 0.0)
                content = doc.get('text', '')

            print(f"\n{Fore.MAGENTA}[{i}] Source: {source} | Score/Dist: {score:.3f}")
            preview = content[:200].replace('\n', ' ')
            print(f"{Style.DIM}{preview}...{Style.RESET_ALL}")
        
        if len(docs) > 5:
            print(f"\n{Style.DIM}... et {len(docs) - 5} autres documents.{Style.RESET_ALL}")

    # Réponse
    print(f"\n{Fore.GREEN}REPONSE")
    print(f"{Fore.CYAN}{'-' * 70}")
    print(f"{Fore.WHITE}{result.get('answer', 'Aucune réponse générée.')}")

    print(f"\n{Fore.CYAN}{'=' * 70}{Style.RESET_ALL}\n")


def main():
    """Point d'entrée CLI query"""

    # === Arguments CLI ===
    parser = argparse.ArgumentParser(
        description="Query RAG interactif pour système RAG local",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples d'usage:
  # Query interactif générique
  python scripts/query_rag.py --profile generic

  # Query profil avocat
  python scripts/query_rag.py --profile lawyer

  # Query une seule question
  python scripts/query_rag.py --profile generic --question "Qu'est-ce que l'IA ?"
        """
    )

    parser.add_argument(
        "--profile",
        type=str,
        default="generic",
        choices=["generic", "lawyer", "psychologist", "engineer", "journalist", "astrologer", "shamanic_healing"],
        help="Profil métier (défaut: generic)"
    )

    parser.add_argument(
        "--question",
        type=str,
        help="Question unique (mode non-interactif)"
    )

    parser.add_argument(
        "--deep",
        action="store_true",
        help="Mode analyse profonde (génère un rapport complet de 10 sections)"
    )

    args = parser.parse_args()

    # === Header ===
    print_header()
    print(f"\n{Fore.GREEN}Profil: {args.profile.upper()}")
    print(f"{Fore.CYAN}{'-' * 70}{Style.RESET_ALL}\n")

    # === Initialisation composants ===
    print(f"{Fore.GREEN}Initialisation composants...{Style.RESET_ALL}")

    try:
        embedding_manager = EmbeddingManager()
        vectorstore = create_vectorstore_manager(embedding_manager)
        docstore = DocStoreManager(config.DATA_DIR / "vectorstore" / "docstore")
        llm_client = LMStudioClient(verbose=True)

        # Créer SovereignRetriever (mode CHILD_ONLY pour éviter context overflow)
        # Note: Parents trop gros (1:1704 ratio) = 616k tokens > 131k context limit
        retriever = SovereignRetriever(
            vectorstore=vectorstore,
            docstore=docstore,
            mode=RetrievalMode.CHILD_ONLY  # Utilise children (petits chunks)
        )

        # Utiliser AstrologyGraph pour profil astrologer, SimpleRagGraph pour les autres
        if args.profile == "astrologer":
            graph = AstrologyGraph(
                retriever=retriever,
                llm_client=llm_client
            )
        else:
            # SimpleRagGraph pour autres profils (pas encore modifié pour hiérarchique)
            graph = SimpleRagGraph(vectorstore, llm_client, profile=args.profile)

    except Exception as e:
        logger.error(f"Erreur initialisation: {e}", exc_info=True)
        print(f"\n{Fore.RED}Erreur initialisation composants: {e}{Style.RESET_ALL}")
        print(f"\n{Fore.YELLOW}Verifiez:")
        print("  1. Environnement virtuel active (venv_rag)")
        print("  2. Dependances installees (setup/install_dependencies.bat)")
        return 1

    # === Test LM Studio ===
    print(f"{Fore.GREEN}Test connexion LM Studio...{Style.RESET_ALL}")

    if not llm_client.test_connection():
        print(f"\n{Fore.RED}❌ LM Studio inaccessible (http://localhost:1234){Style.RESET_ALL}")
        print(f"\n{Fore.YELLOW}Actions requises:")
        print("  1. Lancer LM Studio")
        print("  2. Charger un modèle (ex: llama-3.1-8b-instruct)")
        print("  3. Activer serveur local (onglet 'Local Server' → Start Server)")
        print(f"  4. Vérifier port 1234 disponible{Style.RESET_ALL}")
        return 1

    # === Vérification collection ===
    collection_stats = vectorstore.get_collection_stats()

    # Support hierarchical et legacy modes
    if "total_chunks" in collection_stats:
        # Mode hiérarchique
        doc_count = collection_stats["total_chunks"]
        parent_count = collection_stats.get("parent_count", 0)
        child_count = collection_stats.get("child_count", 0)
        print(f"\n{Fore.GREEN}Tous systemes operationnels{Style.RESET_ALL}")
        print(f"{Fore.CYAN}Collection ChromaDB (hierarchical):")
        print(f"  Parents: {parent_count}, Children: {child_count}, Total: {doc_count} chunks{Style.RESET_ALL}")
    else:
        # Mode legacy
        doc_count = collection_stats.get("document_count", 0)
        print(f"\n{Fore.GREEN}Tous systemes operationnels{Style.RESET_ALL}")
        print(f"{Fore.CYAN}Collection ChromaDB: {doc_count} chunks{Style.RESET_ALL}")

    if doc_count == 0:
        print(f"\n{Fore.RED}Collection vide !{Style.RESET_ALL}")
        print(f"\n{Fore.YELLOW}Ingerez d'abord des documents:")
        print(f"  python scripts/ingest_documents.py --input data/raw/demo --profile {args.profile}{Style.RESET_ALL}")
        return 1

    print()

    # === Mode question unique ===
    if args.question:
        print(f"{Fore.CYAN}Mode question unique{Style.RESET_ALL}\n")

        try:
            if args.profile == "astrologer" and not args.deep:
                result = graph.quick_query(args.question)
            else:
                result = graph.query(args.question)
            print_result(result)
        except Exception as e:
            logger.error(f"Erreur query: {e}", exc_info=True)
            print(f"\n{Fore.RED}❌ Erreur query: {e}{Style.RESET_ALL}")
            return 1

        return 0

    # === Mode interactif ===
    print(f"{Fore.CYAN}Mode interactif - Entrez vos questions (ou 'quit' pour quitter){Style.RESET_ALL}\n")

    while True:
        try:
            # Input question
            question = input(f"{Fore.YELLOW}Question: {Style.RESET_ALL}").strip()

            if question.lower() in ['quit', 'exit', 'q', '']:
                print(f"\n{Fore.GREEN}Au revoir!{Style.RESET_ALL}")
                break

            # Exécuter RAG
            if args.profile == "astrologer" and not args.deep:
                result = graph.quick_query(question)
            else:
                result = graph.query(question)
            print_result(result)

        except KeyboardInterrupt:
            print(f"\n\n{Fore.GREEN}Au revoir!{Style.RESET_ALL}")
            break

        except Exception as e:
            logger.error(f"Erreur query: {e}", exc_info=True)
            print(f"\n{Fore.RED}❌ Erreur: {e}{Style.RESET_ALL}\n")

    return 0


if __name__ == "__main__":
    exit(main())
