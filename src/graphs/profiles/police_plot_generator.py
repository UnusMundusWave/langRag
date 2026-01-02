"""PolicePlotGenerator - LangGraph for Detective Novel Analysis & Plot Generation

Generates complex, twisted plot scenarios inspired by detective novel corpus.
Designed for 130k context window exploitation with multi-level RAG.

Architecture (8 nodes):
    INTENT_ROUTER → HYBRID_RETRIEVE → RERANK → PLOT_DRAFT
                                                    ↓
    LATEX_OUTPUT ← CONSISTENCY_CHECK ← TWIST_REFINER (loop 3x)

Features:
- Intent decomposition for targeted retrieval
- Hybrid BM25 + dense search
- Iterative twist refinement loop (max 3 iterations)
- Consistency checking with loopback
- LaTeX/PDF output with source citations

Supporte DynamicLLMPool pour parallélisme Crash-Test Proof.

Usage:
    from src.graphs.profiles.police_plot_generator import PolicePlotGenerator

    graph = PolicePlotGenerator(
        hybrid_retriever=retriever,
        llm_client=llm
    )

    result = graph.query(
        "Génère un scénario policier style Agatha Christie avec 3 twists"
    )
    print(result["refined_plot"])
"""
import json
import logging
import re
from typing import TypedDict, List, Dict, Any, Optional
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from langgraph.graph import StateGraph, END
from langchain_core.documents import Document

from config.config import config

# Import des prompts centralisés
from src.graphs.profiles.police_prompts import (
    SCENARIO_FRAMEWORK,
    SYSTEM_PROMPT_PLOT_DRAFT,
    SYSTEM_PROMPT_TWIST_REFINER,
    SYSTEM_PROMPT_CONSISTENCY_CHECK,
    SYSTEM_PROMPT_INTENT_ROUTER,
    NO_CORPUS_RESPONSE
)

# Import conditionnel du pool LLM
try:
    from src.core.llm_pool import DynamicLLMPool
except ImportError:
    DynamicLLMPool = None

logger = logging.getLogger(__name__)


# =============================================================================
# STATE DEFINITION
# =============================================================================

class PlotState(TypedDict):
    """State for PolicePlotGenerator graph

    Tracks the complete flow from query to final plot output.
    """
    # Input
    question: str                       # User query/request

    # Intent decomposition
    intents: List[str]                  # ["meurtre", "alibi_faux", "twist", ...]

    # Retrieval
    documents: List[Document]           # Raw retrieved chunks
    reranked_chunks: List[Document]     # Top-k after reranking

    # Generation
    scenario_draft: str                 # Initial plot draft (~20k tokens)
    refined_plot: str                   # Final refined plot (80k+ tokens)
    twist_iterations: int               # Current twist refinement iteration
    max_iterations: int                 # Max twist iterations (default 3)

    # Quality control
    consistency_issues: List[str]       # Detected inconsistencies
    quality_score: float                # Plot quality score (0-1)

    # Sources & output
    sources_map: Dict[str, str]         # chunk_id → "Author - Title"
    final_output: str                   # Markdown/LaTeX output
    output_path: Optional[str]          # Path to generated PDF

    # Metadata
    profile: str                        # "roman_policier"
    metadata: Dict[str, Any]            # Misc metadata


# =============================================================================
# PROMPTS - Importés depuis police_prompts.py
# =============================================================================
# Les prompts sont maintenant centralisés dans:
# src/graphs/profiles/police_prompts.py
#
# Imports:
# - SCENARIO_FRAMEWORK: Cadre structurel (5 actes, personnages, mécanismes)
# - SYSTEM_PROMPT_PLOT_DRAFT: Génération initiale avec corpus
# - SYSTEM_PROMPT_TWIST_REFINER: Enrichissement itératif avec corpus
# - SYSTEM_PROMPT_CONSISTENCY_CHECK: Validation cohérence + framework
# - SYSTEM_PROMPT_INTENT_ROUTER: Classification requête
# - NO_CORPUS_RESPONSE: Message si corpus vide


# =============================================================================
# POLICE PLOT GENERATOR GRAPH
# =============================================================================

class PolicePlotGenerator:
    """LangGraph for detective novel plot generation

    8-node workflow with iterative refinement loop:
    1. Intent Router: Decompose query into search intents
    2. Hybrid Retrieve: BM25 + dense search
    3. Rerank: RRF fusion and top-k selection
    4. Plot Draft: Generate initial 20k token scenario
    5. Twist Refiner: Add complexity (loop 3x)
    6. Consistency Check: Verify logic, route to fix or output
    7. LaTeX Output: Generate PDF with citations
    """

    def __init__(
        self,
        hybrid_retriever,
        llm_client=None,
        max_iterations: int = 3,
        min_quality_score: float = 0.85,
        llm_pool: Optional['DynamicLLMPool'] = None
    ):
        """Initialize PolicePlotGenerator

        Args:
            hybrid_retriever: HybridRetriever instance (BM25 + Qdrant)
            llm_client: LMStudioClient for generation (optionnel si pool fourni)
            max_iterations: Max twist refinement iterations
            min_quality_score: Minimum quality score to pass consistency check
            llm_pool: DynamicLLMPool pour parallélisme Crash-Test Proof
        """
        self.retriever = hybrid_retriever
        self.llm = llm_client
        self.llm_pool = llm_pool
        self.max_iterations = max_iterations
        self.min_quality_score = min_quality_score

        # Si ni client ni pool fourni, créer un client par défaut
        if not llm_client and not llm_pool:
            from src.core.llm_client import LMStudioClient
            self.llm = LMStudioClient()

        # Build the graph
        self.graph = self._build_graph()

        pool_status = "avec pool Crash-Test" if llm_pool else "sans pool"
        logger.info(f"PolicePlotGenerator initialized (max_iter={max_iterations}, {pool_status})")

    @contextmanager
    def _llm_session(self):
        """Context manager pour obtenir un handle LLM.

        Avec pool: acquire/release automatique
        Sans pool: retourne le client direct
        """
        if self.llm_pool:
            with self.llm_pool.session() as handle:
                yield handle
        else:
            yield self.llm

    # =========================================================================
    # NODE FUNCTIONS
    # =========================================================================

    def _route_intents(self, state: PlotState) -> PlotState:
        """Node 1: Decompose query into search intents

        Uses LLM to extract atomic intents from user query.
        """
        logger.info("→ Node 1: INTENT_ROUTER")

        question = state["question"]

        prompt = SYSTEM_PROMPT_INTENT_ROUTER.format(question=question)

        try:
            with self._llm_session() as llm:
                response = llm.generate(
                    prompt=prompt,
                    temperature=0.2,
                    max_tokens=500
                )

            # Parse JSON response
            response = response.strip()
            if response.startswith("```"):
                response = re.sub(r'^```json?\s*', '', response)
                response = re.sub(r'\s*```$', '', response)

            # Find JSON
            json_match = re.search(r'\{[^}]+\}', response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                intents = data.get("intents", [])
            else:
                intents = ["meurtre", "twist_revelation", "denouement"]  # Default

            state["intents"] = intents
            logger.info(f"  Extracted {len(intents)} intents: {intents}")

        except Exception as e:
            logger.warning(f"  Intent extraction failed: {e}")
            state["intents"] = ["meurtre", "alibi_faux", "twist_revelation"]

        return state

    def _hybrid_retrieve(self, state: PlotState) -> PlotState:
        """Node 2: Hybrid BM25 + dense retrieval

        Searches corpus using all extracted intents.
        """
        logger.info("→ Node 2: HYBRID_RETRIEVE")

        intents = state["intents"]
        profile = state.get("profile", "roman_policier")

        # Build query from intents
        query = f"{state['question']} {' '.join(intents)}"

        try:
            # Search with hybrid retriever
            results = self.retriever.search(
                query=query,
                k=100,  # Get many for reranking
                profile=profile
            )

            # Convert to Document objects
            documents = []
            sources_map = {}

            for i, result in enumerate(results):
                doc = Document(
                    page_content=result.get("content", ""),
                    metadata=result.get("metadata", {})
                )
                documents.append(doc)

                # Track sources
                doc_id = result.get("id", f"doc_{i}")
                source = result.get("metadata", {}).get("source", "Unknown")
                sources_map[doc_id] = source

            state["documents"] = documents
            state["sources_map"] = sources_map
            state["metadata"]["retrieval_count"] = len(documents)

            logger.info(f"  Retrieved {len(documents)} documents")

            # Check if we have corpus
            if not documents:
                state["metadata"]["no_corpus"] = True
                logger.warning("  No documents found - corpus may be empty")

        except Exception as e:
            logger.error(f"  Retrieval failed: {e}")
            state["documents"] = []
            state["sources_map"] = {}
            state["metadata"]["no_corpus"] = True

        return state

    def _rerank(self, state: PlotState) -> PlotState:
        """Node 3: Rerank and select top-k chunks

        Uses RRF scores and filters to top 50 most relevant.
        """
        logger.info("→ Node 3: RERANK")

        documents = state["documents"]

        if not documents:
            state["reranked_chunks"] = []
            return state

        # For now, use retriever's built-in reranking
        # (scores are already from RRF if BM25 was used)
        # Take top 50 for context
        top_k = min(50, len(documents))
        reranked = documents[:top_k]

        state["reranked_chunks"] = reranked
        logger.info(f"  Reranked to {len(reranked)} chunks")

        return state

    def _plot_draft(self, state: PlotState) -> PlotState:
        """Node 4: Generate initial plot draft

        Creates structured 5-act scenario using SCENARIO_FRAMEWORK.
        Injects corpus as "vivier" of intrigue techniques.
        """
        logger.info("→ Node 4: PLOT_DRAFT (avec framework + corpus)")

        # Check for corpus
        if state.get("metadata", {}).get("no_corpus"):
            state["scenario_draft"] = NO_CORPUS_RESPONSE
            state["refined_plot"] = NO_CORPUS_RESPONSE
            return state

        chunks = state["reranked_chunks"]
        if not chunks:
            state["scenario_draft"] = NO_CORPUS_RESPONSE
            state["refined_plot"] = NO_CORPUS_RESPONSE
            return state

        # Build corpus context (techniques d'intrigue)
        corpus_context = self._build_corpus_context(chunks[:40])

        # Utiliser le prompt centralisé avec framework
        prompt = SYSTEM_PROMPT_PLOT_DRAFT.format(
            framework=SCENARIO_FRAMEWORK,
            corpus_context=corpus_context,
            question=state["question"]
        )

        try:
            # Generate with high token limit
            with self._llm_session() as llm:
                response = llm.generate(
                    prompt=prompt,
                    temperature=0.7,
                    max_tokens=8000  # Large output
                )

            state["scenario_draft"] = response
            state["twist_iterations"] = 0
            state["metadata"]["draft_length"] = len(response)
            state["metadata"]["corpus_chunks_used"] = len(chunks[:40])

            logger.info(f"  Generated draft: {len(response)} chars (framework + {len(chunks[:40])} chunks)")

        except Exception as e:
            logger.error(f"  Plot draft generation failed: {e}")
            state["scenario_draft"] = f"Erreur de génération: {e}"

        return state

    def _build_corpus_context(self, chunks: List[Document]) -> str:
        """Construit le contexte corpus pour injection dans les prompts.

        Args:
            chunks: Liste de documents récupérés

        Returns:
            Contexte formaté avec sources
        """
        context_parts = []
        for i, doc in enumerate(chunks):
            source = doc.metadata.get("source", "Unknown")
            text = doc.page_content[:2000]  # Limit each chunk
            context_parts.append(f"[Source {i+1}: {source}]\n{text}\n")

        return "\n---\n".join(context_parts)

    def _twist_refiner(self, state: PlotState) -> PlotState:
        """Node 5: Add twists and complexity

        Iteratively refines the plot with CORPUS REINJECTION.
        Uses rotating corpus chunks for fresh techniques each iteration.
        """
        iteration = state.get("twist_iterations", 0) + 1
        logger.info(f"→ Node 5: TWIST_REFINER (iteration {iteration}/{self.max_iterations}) + corpus")

        if state.get("metadata", {}).get("no_corpus"):
            return state

        current_draft = state.get("refined_plot") or state.get("scenario_draft", "")

        if not current_draft or current_draft == NO_CORPUS_RESPONSE:
            return state

        # NOUVEAU: Extraire techniques du corpus avec rotation
        chunks = state.get("reranked_chunks", [])
        # Rotation: chunks différents à chaque itération (10 chunks par itération)
        start_idx = (iteration - 1) * 10
        end_idx = start_idx + 10
        technique_chunks = chunks[start_idx:end_idx] if chunks else []
        corpus_techniques = self._extract_techniques(technique_chunks)

        # Utiliser le prompt centralisé avec corpus
        prompt = SYSTEM_PROMPT_TWIST_REFINER.format(
            iteration=iteration,
            max_iterations=self.max_iterations,
            corpus_techniques=corpus_techniques,
            current_draft=current_draft[:30000]  # Limit input
        )

        try:
            with self._llm_session() as llm:
                response = llm.generate(
                    prompt=prompt,
                    temperature=0.6,
                    max_tokens=16000  # Augmenté pour scenario complet
                )

            # Le LLM doit retourner le scenario COMPLET enrichi (pas juste les ajouts)
            state["refined_plot"] = response
            state["twist_iterations"] = iteration
            state["metadata"][f"refine_iter_{iteration}_length"] = len(response)
            state["metadata"][f"refine_iter_{iteration}_techniques"] = len(technique_chunks)

            logger.info(f"  Refined plot: {len(response)} chars (+{len(technique_chunks)} techniques)")

        except Exception as e:
            logger.error(f"  Twist refinement failed: {e}")
            # Keep current draft
            if not state.get("refined_plot"):
                state["refined_plot"] = state.get("scenario_draft", "")

        return state

    def _extract_techniques(self, chunks: List[Document]) -> str:
        """Extrait les techniques d'intrigue des chunks corpus.

        Args:
            chunks: Liste de documents à analyser

        Returns:
            Techniques formatées pour injection dans le prompt
        """
        if not chunks:
            return "(Pas de techniques supplémentaires disponibles)"

        techniques = []
        for i, chunk in enumerate(chunks):
            source = chunk.metadata.get("source", "Unknown")
            content = chunk.page_content[:1000]  # Limite par chunk
            techniques.append(f"[Technique {i+1} - {source}]\n{content}\n")

        return "\n---\n".join(techniques)

    def _consistency_check(self, state: PlotState) -> PlotState:
        """Node 6: Check for logical inconsistencies + framework validation

        Analyzes plot for issues and validates framework elements.
        """
        logger.info("→ Node 6: CONSISTENCY_CHECK + Framework Validation")

        if state.get("metadata", {}).get("no_corpus"):
            state["consistency_issues"] = []
            state["quality_score"] = 0.0
            return state

        plot = state.get("refined_plot") or state.get("scenario_draft", "")

        if not plot or plot == NO_CORPUS_RESPONSE:
            state["consistency_issues"] = []
            state["quality_score"] = 0.0
            return state

        # Utiliser le prompt centralisé
        prompt = SYSTEM_PROMPT_CONSISTENCY_CHECK.format(scenario=plot[:20000])

        try:
            with self._llm_session() as llm:
                response = llm.generate(
                    prompt=prompt,
                    temperature=0.1,
                    max_tokens=1000
                )

            # Parse JSON (plus robuste)
            response = response.strip()
            # Chercher JSON potentiellement multi-lignes
            json_match = re.search(r'\{.*?\}', response, re.DOTALL)

            if json_match:
                data = json.loads(json_match.group())
                issues = data.get("issues", [])
                score = float(data.get("quality_score", 0.8))
                missing_elements = data.get("missing_elements", [])
            else:
                issues = []
                score = 0.8
                missing_elements = []

            # NOUVEAU: Vérifier présence éléments framework
            framework_missing = self._check_framework_elements(plot)
            all_missing = list(set(missing_elements + framework_missing))

            # Ajuster le score si éléments manquants
            if all_missing:
                penalty = len(all_missing) * 0.05  # -5% par élément manquant
                score = max(0.0, score - penalty)
                issues.extend([f"Framework: {m}" for m in framework_missing])

            state["consistency_issues"] = issues
            state["quality_score"] = score
            state["metadata"]["missing_elements"] = all_missing

            logger.info(f"  Quality score: {score:.2f}, Issues: {len(issues)}, Missing: {len(all_missing)}")

        except Exception as e:
            logger.warning(f"  Consistency check failed: {e}")
            state["consistency_issues"] = []
            state["quality_score"] = 0.8

        return state

    def _check_framework_elements(self, text: str) -> List[str]:
        """Vérifie la présence des éléments obligatoires du framework.

        Args:
            text: Texte du scénario à vérifier

        Returns:
            Liste des éléments manquants
        """
        missing = []
        text_lower = text.lower()

        required_elements = [
            ("acte i", "ACTE I manquant"),
            ("acte ii", "ACTE II manquant"),
            ("acte iii", "ACTE III manquant"),
            ("acte iv", "ACTE IV manquant"),
            ("acte v", "ACTE V manquant"),
            ("twist", "Aucun TWIST détecté"),
            ("mobile", "MOBILE non explicité"),
            ("alibi", "Pas d'ALIBI mentionné"),
        ]

        for pattern, msg in required_elements:
            if pattern not in text_lower:
                missing.append(msg)

        return missing

    def _latex_output(self, state: PlotState) -> PlotState:
        """Node 7: Generate final output (Markdown/LaTeX)

        Creates formatted output with source citations.
        """
        logger.info("→ Node 7: OUTPUT")

        plot = state.get("refined_plot") or state.get("scenario_draft", "")

        if not plot or plot == NO_CORPUS_RESPONSE:
            state["final_output"] = NO_CORPUS_RESPONSE
            return state

        # Build markdown output with metadata
        output_parts = [
            "# Scénario Policier Généré",
            "",
            f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            f"**Qualité**: {state.get('quality_score', 0):.0%}",
            f"**Itérations**: {state.get('twist_iterations', 0)}",
            f"**Sources**: {len(state.get('sources_map', {}))} extraits",
            "",
            "---",
            "",
            plot,
            "",
            "---",
            "",
            "## Sources Utilisées",
            ""
        ]

        # Add sources
        for doc_id, source in state.get("sources_map", {}).items():
            output_parts.append(f"- [{doc_id}] {source}")

        state["final_output"] = "\n".join(output_parts)
        state["metadata"]["output_length"] = len(state["final_output"])

        logger.info(f"  Final output: {len(state['final_output'])} chars")

        return state

    # =========================================================================
    # ROUTING FUNCTIONS
    # =========================================================================

    def _should_continue_refining(self, state: PlotState) -> str:
        """Determine if more refinement iterations are needed

        Called AFTER twist_refiner runs, so iterations has been incremented.

        Returns:
            "continue" to do another refinement pass
            "done" to proceed to consistency check
        """
        iterations = state.get("twist_iterations", 0)

        if iterations < self.max_iterations:
            logger.info(f"  Refinement {iterations}/{self.max_iterations} - continuing")
            return "continue"

        logger.info(f"  Refinement complete ({iterations} iterations) - proceeding to check")
        return "done"

    def _should_fix_or_output(self, state: PlotState) -> str:
        """Determine if issues need fixing

        Returns:
            "fix" to go back to twist_refiner
            "output" to proceed to latex_output
        """
        issues = state.get("consistency_issues", [])
        score = state.get("quality_score", 0.8)
        iterations = state.get("twist_iterations", 0)

        # If quality is good enough or max iterations reached
        if score >= self.min_quality_score or iterations >= self.max_iterations:
            return "output"

        # If issues exist and we haven't hit max iterations
        if issues and iterations < self.max_iterations:
            return "fix"

        return "output"

    # =========================================================================
    # GRAPH CONSTRUCTION
    # =========================================================================

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow

        Returns:
            Compiled StateGraph
        """
        workflow = StateGraph(PlotState)

        # Add nodes
        workflow.add_node("intent_router", self._route_intents)
        workflow.add_node("hybrid_retrieve", self._hybrid_retrieve)
        workflow.add_node("rerank", self._rerank)
        workflow.add_node("plot_draft", self._plot_draft)
        workflow.add_node("twist_refiner", self._twist_refiner)
        workflow.add_node("consistency_check", self._consistency_check)
        workflow.add_node("output", self._latex_output)

        # Define flow
        workflow.set_entry_point("intent_router")

        # Linear flow: intent → retrieve → rerank → draft → first refinement
        workflow.add_edge("intent_router", "hybrid_retrieve")
        workflow.add_edge("hybrid_retrieve", "rerank")
        workflow.add_edge("rerank", "plot_draft")
        workflow.add_edge("plot_draft", "twist_refiner")

        # Conditional: refiner → loop or check
        # (twist_refiner loops on itself until max_iterations reached)
        workflow.add_conditional_edges(
            "twist_refiner",
            self._should_continue_refining,
            {
                "continue": "twist_refiner",
                "done": "consistency_check"
            }
        )

        # Conditional: check → fix or output
        workflow.add_conditional_edges(
            "consistency_check",
            self._should_fix_or_output,
            {
                "fix": "twist_refiner",
                "output": "output"
            }
        )

        # Terminal
        workflow.add_edge("output", END)

        return workflow.compile()

    # =========================================================================
    # PUBLIC INTERFACE
    # =========================================================================

    def query(
        self,
        question: str,
        profile: str = "roman_policier",
        **kwargs
    ) -> Dict[str, Any]:
        """Generate a detective plot scenario

        Args:
            question: User request/query
            profile: Corpus profile to search

        Returns:
            Dict with keys:
                - answer: Final plot text
                - refined_plot: Full refined scenario
                - quality_score: Plot quality (0-1)
                - sources_map: Source citations
                - metadata: Generation metadata
        """
        logger.info("=" * 60)
        logger.info("POLICE PLOT GENERATOR - START")
        logger.info("=" * 60)
        logger.info(f"Query: {question[:100]}...")

        # Initialize state
        initial_state: PlotState = {
            "question": question,
            "intents": [],
            "documents": [],
            "reranked_chunks": [],
            "scenario_draft": "",
            "refined_plot": "",
            "twist_iterations": 0,
            "max_iterations": self.max_iterations,
            "consistency_issues": [],
            "quality_score": 0.0,
            "sources_map": {},
            "final_output": "",
            "output_path": None,
            "profile": profile,
            "metadata": {}
        }

        # Run graph
        try:
            result = self.graph.invoke(initial_state)

            logger.info("=" * 60)
            logger.info("POLICE PLOT GENERATOR - COMPLETE")
            logger.info(f"Quality: {result.get('quality_score', 0):.0%}")
            logger.info(f"Iterations: {result.get('twist_iterations', 0)}")
            logger.info("=" * 60)

            return {
                "answer": result.get("final_output", ""),
                "refined_plot": result.get("refined_plot", ""),
                "scenario_draft": result.get("scenario_draft", ""),
                "quality_score": result.get("quality_score", 0),
                "consistency_issues": result.get("consistency_issues", []),
                "sources_map": result.get("sources_map", {}),
                "num_documents": len(result.get("documents", [])),
                "metadata": result.get("metadata", {})
            }

        except Exception as e:
            logger.error(f"Graph execution failed: {e}")
            return {
                "answer": f"Erreur lors de la génération: {e}",
                "refined_plot": "",
                "quality_score": 0,
                "sources_map": {},
                "metadata": {"error": str(e)}
            }

    def quick_query(
        self,
        question: str,
        profile: str = "roman_policier",
        **kwargs
    ) -> Dict[str, Any]:
        """Quick RAG mode - Simple retrieval + answer (no scenario generation)

        For simple questions about writing techniques, not full scenario generation.

        Args:
            question: User question
            profile: Corpus profile

        Returns:
            Dict with answer and retrieved chunks
        """
        logger.info("=" * 60)
        logger.info("POLICE PLOT GENERATOR - QUICK MODE")
        logger.info(f"Query: {question[:80]}...")
        logger.info("=" * 60)

        try:
            # 1. Hybrid retrieval (BM25 + dense)
            if self.retriever and hasattr(self.retriever, 'bm25_index') and self.retriever.bm25_index:
                results = self.retriever.search(
                    query=question,
                    k=20,
                    profile=profile
                )
                chunks = results[:10]
                logger.info(f"Hybrid retrieval: {len(chunks)} chunks")
            elif self.retriever and hasattr(self.retriever, 'vectorstore'):
                # Fallback to dense search via retriever's vectorstore
                search_results = self.retriever.vectorstore.search_children(
                    query=question,
                    k=20,
                    filter_dict={"profile": profile} if profile != "generic" else None
                )
                chunks = [
                    {"content": doc, "metadata": meta}
                    for doc, meta in zip(
                        search_results['documents'][0],
                        search_results['metadatas'][0]
                    )
                ][:10]
                logger.info(f"Dense retrieval: {len(chunks)} chunks")
            else:
                logger.warning("No retriever available")
                chunks = []

            if not chunks:
                return {
                    "answer": "Aucun document trouvé dans le corpus roman_policier.",
                    "retrieved_chunks": [],
                    "sources_map": {}
                }

            # 2. Build context from chunks
            context_parts = []
            sources = {}
            for i, chunk in enumerate(chunks):
                content = chunk.get("content", "")
                meta = chunk.get("metadata", {})
                source = meta.get("source", "Unknown")
                sources[f"[{i+1}]"] = source
                context_parts.append(f"[{i+1}] {content[:1500]}")

            corpus_context = "\n\n---\n\n".join(context_parts)

            # 3. Generate answer with simple prompt
            prompt = f"""Tu es un EXPERT EN LITTÉRATURE POLICIÈRE.

## QUESTION
{question}

## CORPUS DE RÉFÉRENCE
Utilise ces extraits pour répondre:

{corpus_context}

## INSTRUCTIONS
- Réponds directement à la question
- Cite les sources [1], [2], etc.
- Sois concis et précis
- Style: Expert en techniques narratives policières
"""

            with self._llm_session() as llm:
                answer = llm.generate(
                    prompt=prompt,
                    temperature=0.3,
                    max_tokens=2000
                )

            logger.info(f"Quick mode answer: {len(answer)} chars")

            return {
                "answer": answer,
                "retrieved_chunks": chunks,
                "sources_map": sources,
                "num_documents": len(chunks)
            }

        except Exception as e:
            logger.error(f"Quick query failed: {e}")
            return {
                "answer": f"Erreur: {e}",
                "retrieved_chunks": [],
                "sources_map": {}
            }

    def generate_scenario(
        self,
        question: str,
        profile: str = "roman_policier",
        **kwargs
    ) -> Dict[str, Any]:
        """Full scenario generation (Deep mode)

        Runs complete pipeline: intent → retrieve → draft → refine → validate.
        Use this for generating full police scenarios.

        Args:
            question: Scenario request
            profile: Corpus profile

        Returns:
            Dict with scenario and metadata
        """
        return self.query(question, profile, **kwargs)


# =============================================================================
# FACTORY FUNCTION
# =============================================================================

def create_police_plot_generator(
    vectorstore,
    llm_client,
    docstore=None,
    alpha: float = 0.5
) -> PolicePlotGenerator:
    """Create a PolicePlotGenerator with hybrid retriever

    Args:
        vectorstore: Qdrant vectorstore
        llm_client: LMStudioClient
        docstore: Optional DocStoreManager
        alpha: Dense/BM25 balance for hybrid search

    Returns:
        Configured PolicePlotGenerator
    """
    from src.core.hybrid_retriever import HybridRetriever

    # Create hybrid retriever
    hybrid_retriever = HybridRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        alpha=alpha
    )

    # Build BM25 index for roman_policier
    hybrid_retriever.build_bm25_index(profile="roman_policier")

    # Create generator
    generator = PolicePlotGenerator(
        hybrid_retriever=hybrid_retriever,
        llm_client=llm_client
    )

    return generator
