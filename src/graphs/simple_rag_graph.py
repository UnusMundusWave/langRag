"""Graphe LangGraph simple: Retrieve → Generate

Supporte DynamicLLMPool pour parallélisme Crash-Test Proof.
"""
from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END
from langchain.schema import Document
import logging
import sys
from pathlib import Path

# Ajout du chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.config import config
from src.core.citation_manager import resolve_citation

# Import conditionnel du pool LLM
try:
    from src.core.llm_pool import DynamicLLMPool
except ImportError:
    DynamicLLMPool = None

logger = logging.getLogger(__name__)


class RagState(TypedDict):
    """State partagé entre nodes du graphe

    Attributes:
        question: Question utilisateur
        documents: Documents récupérés (LangChain Document)
        answer: Réponse générée
        metadata: Métadonnées diverses (retrieval_count, generation_time, etc.)
    """
    question: str
    documents: List[Document]
    answer: str
    metadata: Dict[str, Any]


class SimpleRagGraph:
    """Graphe RAG basique pour démo

    Architecture:
        Entry → retrieve (node) → generate (node) → END

    Nodes:
        - retrieve: Recherche similarité ChromaDB top-k
        - generate: Génération réponse avec contexte documents

    Évolution future (profils spécialisés):
        - Avocat: retrieve → validate_legal → generate → cite_articles
        - Psy: retrieve → empathy_check → generate → suggest_followup
        - Ingénieur: retrieve → extract_specs → generate → validate_technical

    Référence: https://docs.langchain.com/oss/python/langgraph/agentic-rag
    """

    def __init__(
        self,
        vectorstore_manager,
        llm_client=None,
        profile: str = "generic",
        llm_pool: Optional['DynamicLLMPool'] = None
    ):
        """Initialiser graphe RAG

        Args:
            vectorstore_manager: Instance VectorStoreManager
            llm_client: Instance LMStudioClient (optionnel si llm_pool fourni)
            profile: Profil métier (generic, lawyer, psy, etc.)
            llm_pool: Instance DynamicLLMPool pour parallélisme Crash-Test Proof
        """
        self.vectorstore = vectorstore_manager
        self.llm = llm_client
        self.llm_pool = llm_pool
        self.profile = profile

        # Si ni client ni pool fourni, créer un client par défaut
        if not llm_client and not llm_pool:
            from src.core.llm_client import LMStudioClient
            self.llm = LMStudioClient()

        pool_status = "avec pool" if llm_pool else "sans pool"
        logger.info(f"Construction SimpleRagGraph (profil: {profile}, {pool_status})...")

        # Construire graphe
        self.graph = self._build_graph()

        logger.info("✓ SimpleRagGraph construit")

    def _retrieve(self, state: RagState) -> RagState:
        """Node: Retrieval documents similaires

        Args:
            state: State actuel du graphe

        Returns:
            State mis à jour avec documents récupérés
        """
        question = state["question"]
        logger.info(f"[RETRIEVE] Question: '{question[:60]}...'")

        # Filtre métadonnées pour profil spécifique (si non-generic)
        filter_dict = None
        if self.profile != "generic":
            filter_dict = {"profile": self.profile}

        # Search ChromaDB
        results = self.vectorstore.similarity_search(
            question,
            k=config.TOP_K_RETRIEVAL,
            filter_dict=filter_dict
        )

        # Convertir en LangChain Documents
        documents = []
        for doc_text, metadata, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            documents.append(Document(
                page_content=doc_text,
                metadata={**metadata, "distance": float(distance)}
            ))

        # Mettre à jour state
        state["documents"] = documents
        state["metadata"]["retrieval_count"] = len(documents)

        logger.info(f"✓ [RETRIEVE] {len(documents)} documents récupérés")

        return state

    def _generate(self, state: RagState) -> RagState:
        """Node: Génération réponse avec contexte

        Args:
            state: State actuel du graphe

        Returns:
            State mis à jour avec réponse générée
        """
        question = state["question"]
        docs = state["documents"]

        logger.info(f"[GENERATE] Génération réponse...")

        if not docs:
            state["answer"] = (
                "Je n'ai trouvé aucun document pertinent pour répondre à votre question. "
                "Veuillez reformuler ou vérifier que des documents sont bien indexés."
            )
            logger.warning("[GENERATE] Aucun document récupéré")
            return state

        # === Construire prompt RAG ===

        # Contexte documentaire avec citations formatées
        context_blocks = []
        for i, doc in enumerate(docs, 1):
            # Utiliser display_name si présent, sinon résoudre la citation
            display_name = doc.metadata.get('display_name')
            if not display_name:
                source = doc.metadata.get('source', 'unknown')
                page = doc.metadata.get('page')
                chunk_index = doc.metadata.get('chunk_index')
                display_name = resolve_citation(source, page=page, chunk_index=chunk_index)

            distance = doc.metadata.get('distance', 'N/A')
            context_blocks.append(
                f"[Document {i} - Source: {display_name} - Pertinence: {distance:.3f}]\n"
                f"{doc.page_content}"
            )

        context = "\n\n".join(context_blocks)

        # Prompt utilisateur
        user_prompt = f"""Réponds à la question suivante en te basant UNIQUEMENT sur le contexte documentaire fourni.

Si le contexte ne contient pas l'information nécessaire pour répondre, indique-le clairement.
Cite toujours tes sources en mentionnant le numéro du document [Document X].

CONTEXTE DOCUMENTAIRE:
{context}

QUESTION: {question}

RÉPONSE:"""

        # System prompt selon profil
        system_prompts = {
            "generic": (
                "Tu es un assistant RAG (Retrieval-Augmented Generation) intelligent et précis.\n"
                "Tu réponds aux questions en te basant strictement sur le contexte fourni.\n"
                "Tu cites toujours tes sources (numéro de document).\n"
                "Tu admets quand tu ne sais pas."
            ),
            "lawyer": (
                "Tu es un assistant juridique expert.\n"
                "Tu réponds avec rigueur en citant précisément les articles et jurisprudence.\n"
                "Tu structures tes réponses selon IRAC (Issue, Rule, Analysis, Conclusion)."
            ),
            "psychologist": (
                "Tu es un assistant psychologue empathique.\n"
                "Tu analyses les sentiments et crées des liens avec le contexte fourni.\n"
                "Tu es bienveillant et respectueux de la confidentialité."
            ),
            "engineer": (
                "Tu es un assistant ingénieur technique.\n"
                "Tu es précis, concis et te concentres sur les spécifications techniques.\n"
                "Tu cites les sections de code ou specs pertinentes."
            ),
            "journalist": (
                "Tu es un assistant journaliste d'investigation.\n"
                "Tu synthétises les sources et identifies les incohérences.\n"
                "Tu mentionnes toujours les divergences entre sources."
            ),
            "astrologer": (
                "Tu es un assistant astrologue professionnel.\n"
                "Tu interprètes les positions planétaires avec sagesse.\n"
                "Tu relies calculs techniques et significations symboliques."
            ),
            "shamanic_healing": (
                "Tu es un praticien chamanique et guide spirituel expert.\n"
                "Tu analyses les récits de voyages chamaniques avec sagesse.\n"
                "Tu identifies les animaux totems, leur symbolique et les types de soins.\n"
                "Tu respectes la tradition tout en étant pédagogique."
            )
        }

        system_prompt = system_prompts.get(self.profile, system_prompts["generic"])

        # === Génération ===
        try:
            if self.llm_pool:
                # Mode Pool: Crash-Test Proof avec auto-scaling
                with self.llm_pool.session() as llm_handle:
                    answer = llm_handle.generate(
                        user_prompt,
                        system_prompt=system_prompt,
                        temperature=config.GENERATION_TEMPERATURE,
                        max_tokens=config.GENERATION_MAX_TOKENS
                    )
            else:
                # Mode Client direct
                answer = self.llm.generate(
                    user_prompt,
                    system_prompt=system_prompt,
                    temperature=config.GENERATION_TEMPERATURE,
                    max_tokens=config.GENERATION_MAX_TOKENS
                )

            state["answer"] = answer
            logger.info(f"✓ [GENERATE] Réponse générée ({len(answer)} caractères)")

        except Exception as e:
            error_msg = f"Erreur génération: {e}"
            state["answer"] = error_msg
            logger.error(f"✗ [GENERATE] {error_msg}")

        return state

    def _build_graph(self) -> StateGraph:
        """Construction graphe LangGraph

        Returns:
            Graphe compilé
        """
        workflow = StateGraph(RagState)

        # Ajouter nodes
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("generate", self._generate)

        # Définir flux (linéaire pour démo)
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)

        return workflow.compile()

    def query(self, question: str) -> Dict:
        """Exécuter graphe RAG

        Args:
            question: Question utilisateur

        Returns:
            State final avec question, documents, answer, metadata
        """
        logger.info(f"=== QUERY RAG (profil: {self.profile}) ===")
        logger.info(f"Question: {question}")

        # State initial
        initial_state: RagState = {
            "question": question,
            "documents": [],
            "answer": "",
            "metadata": {}
        }

        # Exécuter graphe
        result = self.graph.invoke(initial_state)

        logger.info("=== QUERY TERMINÉE ===")

        return result


# Test module
if __name__ == "__main__":
    import sys
    from pathlib import Path

    # Ajout chemin parent
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

    logging.basicConfig(level=logging.INFO)
    from src.core.embedding_manager import EmbeddingManager
    from src.core.vectorstore_factory import create_vectorstore_manager
    from src.core.llm_client import LMStudioClient

    print("=== Test SimpleRagGraph ===\n")

    # Initialiser composants
    emb_manager = EmbeddingManager()
    vs_manager = create_vectorstore_manager(emb_manager)
    llm_client = LMStudioClient()

    # Tester connexion LM Studio
    if not llm_client.test_connection():
        print("\n✗ LM Studio non accessible. Lancez LM Studio et réessayez.")
        exit(1)

    # Créer graphe
    graph = SimpleRagGraph(vs_manager, llm_client, profile="generic")

    # Ajouter documents test si collection vide
    if vs_manager.collection.count() == 0:
        print("\nAjout documents test...")
        vs_manager.add_documents(
            documents=[
                "L'intelligence artificielle est la simulation de l'intelligence humaine.",
                "Le machine learning est une branche de l'IA utilisant des algorithmes."
            ],
            metadatas=[
                {"source": "test_ai.txt", "profile": "generic"},
                {"source": "test_ml.txt", "profile": "generic"}
            ],
            ids=["test_1", "test_2"]
        )

    # Test query
    question = "Qu'est-ce que l'intelligence artificielle ?"
    result = graph.query(question)

    print(f"\n=== RÉSULTAT ===")
    print(f"Question: {result['question']}")
    print(f"\nDocuments récupérés: {len(result['documents'])}")
    for i, doc in enumerate(result['documents'], 1):
        print(f"  [{i}] {doc.metadata.get('source', 'unknown')} (distance: {doc.metadata.get('distance', 'N/A')})")

    print(f"\nRéponse:\n{result['answer']}")

    print("\n=== Test réussi ===")
