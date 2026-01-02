"""Epic Biography Rewriter - Transforme biographie en epopee 50k tokens.

Graphe LangGraph 10 nodes pour reecriture epique style Bible/Iliade.
Preserve 70% bio + 30% mythes coherents.

Supporte DynamicLLMPool pour parallélisme Crash-Test Proof.
"""

from typing import TypedDict, List, Dict, Any, Optional
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime
import json
import logging

from langchain.schema import Document
from langgraph.graph import StateGraph, END

from config.config import config
from src.core.llm_client import LMStudioClient

# Import conditionnel du pool LLM
try:
    from src.core.llm_pool import DynamicLLMPool
except ImportError:
    DynamicLLMPool = None
from src.core.retriever_manager import SovereignRetriever
from src.graphs.profiles.epic_prompts import (
    SYSTEM_EPIC_MASTER,
    PROMPT_BIO_PARSER,
    PROMPT_STYLE_EXTRACTOR,
    PROMPT_STRUCTURE_MAPPER,
    PROMPT_EPIC_DRAFT_ACT,
    PROMPT_COHERENCE_VALIDATOR,
    PROMPT_MYTHO_ENRICHER,
    PROMPT_POETIC_FORMATTER,
    PROMPT_CONSISTENCY_CHECK,
    PROMPT_INVOCATION,
    PROMPT_COLOPHON,
    EPIC_STRUCTURE
)

logger = logging.getLogger(__name__)


# =============================================================================
# STATE DEFINITION
# =============================================================================

class EpicState(TypedDict):
    """Etat du graphe Epic Biography Rewriter."""

    # === INPUTS ===
    bio_raw: str                    # Biographie brute
    epic_name: str                  # Nom du heros

    # === CORPUS RAG ===
    epic_chunks: List[Document]     # Chunks Bible/Iliade/etc.

    # === EXTRACTIONS ===
    bio_facts: Dict[str, Any]       # Faits bio structures
    style_analysis: Dict[str, Any]  # 10+ styles epiques analyses
    structure_map: Dict[str, Any]   # 7 actes mappes

    # === GENERATION ===
    epic_draft: str                 # Draft courant
    coherent_inventions: List[str]  # Inventions validees
    mytho_enriched: str             # Avec propheties/oracles
    poetic_formatted: str           # Versets/prose biblique
    final_epic: str                 # Epopee finale 50k tokens

    # === METADONNEES ===
    sources_map: Dict[str, str]     # chunk_id -> citation
    draft_iteration: int            # Compteur boucle (max 4)
    coherence_passed: bool          # Routage conditionnel
    profile: str                    # "epic_biography"
    metadata: Dict[str, Any]        # Stats, timings, erreurs


# =============================================================================
# EPIC BIOGRAPHY GRAPH CLASS
# =============================================================================

class EpicBiographyGraph:
    """Graphe LangGraph pour reecriture epique de biographies.

    Architecture 10 nodes:
    1. EPIC_INGEST: Retrieve chunks epiques
    2. BIO_PARSER: Extraire faits bio
    3. STYLE_EXTRACTOR: Analyser styles epiques
    4. STRUCTURE_MAPPER: Mapper bio -> 7 actes
    5. EPIC_DRAFT: Generer draft 15k tokens
    6. COHERENCE_VALIDATOR: Verifier coherence (boucle conditionnelle)
    7. MYTHO_ENRICHER: Ajouter propheties/oracles
    8. POETIC_FORMATTER: Formater en prose epique
    9. CONSISTENCY_CHECK: Verification finale
    10. LATEX_EPIC: Generer PDF
    """

    TARGET_WORDS = 4900  # ~16k tokens (700 mots x 7 actes)
    MAX_DRAFT_ITERATIONS = 4
    WORDS_PER_ACT = 700  # ~7 actes

    def __init__(
        self,
        retriever: SovereignRetriever,
        llm_client: LMStudioClient = None,
        vectorstore_manager=None,
        llm_pool: Optional['DynamicLLMPool'] = None
    ):
        """Initialise le graphe Epic Biography.

        Args:
            retriever: SovereignRetriever pour RAG
            llm_client: LMStudioClient pour generation (optionnel si pool fourni)
            vectorstore_manager: Optionnel, pour acces direct Qdrant
            llm_pool: DynamicLLMPool pour parallélisme Crash-Test Proof
        """
        self.retriever = retriever
        self.llm_client = llm_client
        self.llm_pool = llm_pool
        self.vectorstore_manager = vectorstore_manager

        # Si ni client ni pool fourni, créer un client par défaut
        if not llm_client and not llm_pool:
            self.llm_client = LMStudioClient()

        self.graph = self._build_graph()

        pool_status = "avec pool Crash-Test" if llm_pool else "sans pool"
        logger.info(f"EpicBiographyGraph initialise ({pool_status})")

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
            yield self.llm_client

    def _build_graph(self) -> StateGraph:
        """Construit le graphe LangGraph avec 10 nodes."""
        workflow = StateGraph(EpicState)

        # === NODES (prefixe 'node_' pour eviter conflit avec state keys) ===
        workflow.add_node("node_ingest", self._epic_ingest)
        workflow.add_node("node_bio_parser", self._bio_parser)
        workflow.add_node("node_style_extractor", self._style_extractor)
        workflow.add_node("node_structure_mapper", self._structure_mapper)
        workflow.add_node("node_draft", self._epic_draft)
        workflow.add_node("node_coherence", self._coherence_validator)
        workflow.add_node("node_mytho", self._mytho_enricher)
        workflow.add_node("node_poetic", self._poetic_formatter)
        workflow.add_node("node_consistency", self._consistency_check)
        workflow.add_node("node_latex", self._latex_epic)

        # === EDGES LINEAIRES ===
        workflow.set_entry_point("node_ingest")
        workflow.add_edge("node_ingest", "node_bio_parser")
        workflow.add_edge("node_bio_parser", "node_style_extractor")
        workflow.add_edge("node_style_extractor", "node_structure_mapper")
        workflow.add_edge("node_structure_mapper", "node_draft")
        workflow.add_edge("node_draft", "node_coherence")

        # === EDGE CONDITIONNEL: Coherence loop ===
        workflow.add_conditional_edges(
            "node_coherence",
            self._route_after_coherence,
            {
                "retry": "node_draft",
                "continue": "node_mytho"
            }
        )

        # === SUITE LINEAIRE ===
        workflow.add_edge("node_mytho", "node_poetic")
        workflow.add_edge("node_poetic", "node_consistency")
        workflow.add_edge("node_consistency", "node_latex")
        workflow.add_edge("node_latex", END)

        return workflow.compile()

    def _route_after_coherence(self, state: EpicState) -> str:
        """Routage conditionnel apres validation coherence.

        Returns:
            "retry" si echec et iterations < 4, sinon "continue"
        """
        if not state.get("coherence_passed", False):
            if state.get("draft_iteration", 0) < self.MAX_DRAFT_ITERATIONS:
                logger.warning(
                    f"Coherence echouee, iteration {state['draft_iteration']}"
                )
                return "retry"
            logger.warning("Max iterations atteint, continuation forcee")

        return "continue"

    # =========================================================================
    # NODE 1: EPIC_INGEST
    # =========================================================================

    def _epic_ingest(self, state: EpicState) -> EpicState:
        """Retrieve chunks epiques depuis le corpus."""
        logger.info("Node 1: EPIC_INGEST")

        try:
            # Utiliser la biographie comme query semantique
            query = f"epopee style biblique homerique pour: {state['bio_raw'][:500]}"

            # Retrieve avec profil epic_biography
            results = self.retriever.retrieve(
                query=query,
                k=100,  # Large context pour 130k tokens
                profile="epic_biography"
            )

            # Convertir en Documents si necessaire
            epic_chunks = []
            sources_map = {}

            for item in results:
                # Gerer les deux formats: Document ou dict
                if isinstance(item, dict):
                    # C'est un dict, convertir en Document
                    content = item.get("page_content", item.get("content", ""))
                    metadata = item.get("metadata", {})
                    doc = Document(page_content=content, metadata=metadata)
                else:
                    # C'est deja un Document
                    doc = item
                    metadata = doc.metadata if hasattr(doc, 'metadata') else {}

                epic_chunks.append(doc)

                # Extraire citation pour sources_map
                chunk_id = metadata.get("chunk_id", f"chunk_{len(sources_map)}")
                citation = metadata.get("citation", metadata.get("source", "unknown"))
                sources_map[chunk_id] = citation

            state["epic_chunks"] = epic_chunks
            state["sources_map"] = sources_map

            logger.info(f"EPIC_INGEST: {len(epic_chunks)} chunks recuperes")

        except Exception as e:
            logger.error(f"EPIC_INGEST erreur: {e}")
            state["epic_chunks"] = []
            state["sources_map"] = {}
            if "metadata" not in state:
                state["metadata"] = {}
            if "errors" not in state["metadata"]:
                state["metadata"]["errors"] = []
            state["metadata"]["errors"].append(f"EPIC_INGEST: {e}")

        return state

    # =========================================================================
    # NODE 2: BIO_PARSER
    # =========================================================================

    def _bio_parser(self, state: EpicState) -> EpicState:
        """Extraire faits structures de la biographie."""
        logger.info("Node 2: BIO_PARSER")

        prompt = PROMPT_BIO_PARSER.format(bio_raw=state["bio_raw"])

        try:
            with self._llm_session() as llm:
                response = llm.generate(
                    prompt=prompt,
                    system_prompt=SYSTEM_EPIC_MASTER,
                    temperature=0.3,
                    max_tokens=2000
                )

            # Parser JSON
            bio_facts = self._parse_json_response(response)
            state["bio_facts"] = bio_facts

            logger.info(f"BIO_PARSER: {len(bio_facts.get('epreuves', []))} epreuves extraites")

        except Exception as e:
            logger.error(f"BIO_PARSER erreur: {e}")
            state["bio_facts"] = {"error": str(e)}

        return state

    # =========================================================================
    # NODE 3: STYLE_EXTRACTOR
    # =========================================================================

    def _style_extractor(self, state: EpicState) -> EpicState:
        """Analyser styles epiques depuis le corpus."""
        logger.info("Node 3: STYLE_EXTRACTOR")

        # Preparer contexte epique (premiers chunks)
        epic_context = "\n\n---\n\n".join([
            doc.page_content[:2000]
            for doc in state.get("epic_chunks", [])[:10]
        ])

        prompt = PROMPT_STYLE_EXTRACTOR.format(epic_chunks=epic_context)

        try:
            with self._llm_session() as llm:
                response = llm.generate(
                    prompt=prompt,
                    system_prompt=SYSTEM_EPIC_MASTER,
                    temperature=0.3,
                    max_tokens=3000
                )

            style_analysis = self._parse_json_response(response)
            state["style_analysis"] = style_analysis

            logger.info(
                f"STYLE_EXTRACTOR: {len(style_analysis.get('patterns', []))} patterns"
            )

        except Exception as e:
            logger.error(f"STYLE_EXTRACTOR erreur: {e}")
            state["style_analysis"] = {"patterns": [], "error": str(e)}

        return state

    # =========================================================================
    # NODE 4: STRUCTURE_MAPPER
    # =========================================================================

    def _structure_mapper(self, state: EpicState) -> EpicState:
        """Mapper biographie vers structure epique 7 actes."""
        logger.info("Node 4: STRUCTURE_MAPPER")

        prompt = PROMPT_STRUCTURE_MAPPER.format(
            bio_facts=json.dumps(state.get("bio_facts", {}), indent=2, ensure_ascii=False),
            epic_name=state.get("epic_name", "Heros")
        )

        try:
            with self._llm_session() as llm:
                response = llm.generate(
                    prompt=prompt,
                    system_prompt=SYSTEM_EPIC_MASTER,
                    temperature=0.5,
                    max_tokens=4000
                )

            structure_map = self._parse_json_response(response)
            state["structure_map"] = structure_map

            logger.info(
                f"STRUCTURE_MAPPER: {len(structure_map.get('acts', []))} actes mappes"
            )

        except Exception as e:
            logger.error(f"STRUCTURE_MAPPER erreur: {e}")
            # Fallback: structure par defaut
            state["structure_map"] = {
                "acts": [
                    {"act_num": i, "title": EPIC_STRUCTURE[i]["title"]}
                    for i in range(1, 8)
                ]
            }

        return state

    # =========================================================================
    # NODE 5: EPIC_DRAFT
    # =========================================================================

    def _epic_draft(self, state: EpicState) -> EpicState:
        """Generer draft epique ~15k tokens (7 actes x 2k mots)."""
        logger.info(f"Node 5: EPIC_DRAFT (iteration {state.get('draft_iteration', 0) + 1})")

        # Incrementer compteur
        state["draft_iteration"] = state.get("draft_iteration", 0) + 1

        acts = state.get("structure_map", {}).get("acts", [])
        if not acts:
            acts = [
                {"act_num": i, "title": EPIC_STRUCTURE[i]["title"]}
                for i in range(1, 8)
            ]

        # Preparer contexte epique
        epic_context = "\n\n".join([
            doc.page_content[:1500]
            for doc in state.get("epic_chunks", [])[:15]
        ])

        # Style patterns
        style_patterns = json.dumps(
            state.get("style_analysis", {}).get("patterns", [])[:5],
            indent=2,
            ensure_ascii=False
        )

        # Generer chaque acte
        full_draft = []
        full_draft.append(PROMPT_INVOCATION.format(epic_name=state.get("epic_name", "Heros")))
        full_draft.append("\n\n---\n\n")

        for act in acts:
            act_num = act.get("act_num", 1)
            act_title = act.get("title", f"Acte {act_num}")

            # Extraire info de l'acte
            bio_fact = act.get("bio_fact_source", "fait biographique")
            invention = act.get("mythological_enrichment", "enrichissement mythologique")
            prophecy = act.get("prophecy", "")

            prompt = PROMPT_EPIC_DRAFT_ACT.format(
                act_num=act_num,
                act_title=act_title,
                epic_name=state.get("epic_name", "Heros"),
                bio_fact=bio_fact,
                invention=invention,
                prophecy=prophecy,
                style_patterns=style_patterns,
                epic_context=epic_context[:5000]
            )

            try:
                with self._llm_session() as llm:
                    act_text = llm.generate(
                        prompt=prompt,
                        system_prompt=SYSTEM_EPIC_MASTER,
                        temperature=0.7,
                        max_tokens=2800  # ~700 mots
                    )

                full_draft.append(f"\n\n# ACTE {act_num}: {act_title.upper()}\n\n")
                full_draft.append(act_text)

                logger.info(f"Acte {act_num} genere: {len(act_text)} chars")

            except Exception as e:
                logger.error(f"Erreur generation Acte {act_num}: {e}")
                full_draft.append(f"\n\n# ACTE {act_num}: {act_title.upper()}\n\n")
                full_draft.append(f"[Erreur generation: {e}]")

        # Colophon
        full_draft.append("\n\n---\n\n")
        full_draft.append(PROMPT_COLOPHON.format(epic_name=state.get("epic_name", "Heros")))

        state["epic_draft"] = "".join(full_draft)

        logger.info(f"EPIC_DRAFT: {len(state['epic_draft'])} chars generes")

        return state

    # =========================================================================
    # NODE 6: COHERENCE_VALIDATOR
    # =========================================================================

    def _coherence_validator(self, state: EpicState) -> EpicState:
        """Verifier coherence bio + inventions."""
        logger.info("Node 6: COHERENCE_VALIDATOR")

        prompt = PROMPT_COHERENCE_VALIDATOR.format(
            bio_facts=json.dumps(state.get("bio_facts", {}), indent=2, ensure_ascii=False),
            epic_draft=state.get("epic_draft", "")[:20000]  # Limite pour context
        )

        try:
            with self._llm_session() as llm:
                response = llm.generate(
                    prompt=prompt,
                    system_prompt=SYSTEM_EPIC_MASTER,
                    temperature=0.2,
                    max_tokens=2000
                )

            validation = self._parse_json_response(response)

            state["coherence_passed"] = validation.get("coherence_passed", False)
            state["coherent_inventions"] = validation.get("validated_inventions", [])

            fidelity = validation.get("fidelity_score", 0.5)
            logger.info(
                f"COHERENCE_VALIDATOR: passed={state['coherence_passed']}, "
                f"fidelity={fidelity:.2f}"
            )

        except Exception as e:
            logger.error(f"COHERENCE_VALIDATOR erreur: {e}")
            # Passer par defaut si erreur
            state["coherence_passed"] = True
            state["coherent_inventions"] = []

        return state

    # =========================================================================
    # NODE 7: MYTHO_ENRICHER
    # =========================================================================

    def _mytho_enricher(self, state: EpicState) -> EpicState:
        """Ajouter propheties, oracles, signes divins."""
        logger.info("Node 7: MYTHO_ENRICHER")

        # Contexte epique pour inspiration
        epic_context = "\n\n".join([
            doc.page_content[:1000]
            for doc in state.get("epic_chunks", [])[:10]
        ])

        prompt = PROMPT_MYTHO_ENRICHER.format(
            epic_draft=state.get("epic_draft", ""),
            epic_name=state.get("epic_name", "Heros"),
            epic_context=epic_context
        )

        try:
            with self._llm_session() as llm:
                response = llm.generate(
                    prompt=prompt,
                    system_prompt=SYSTEM_EPIC_MASTER,
                    temperature=0.7,
                    max_tokens=30000
                )

            state["mytho_enriched"] = response

            logger.info(f"MYTHO_ENRICHER: {len(response)} chars")

        except Exception as e:
            logger.error(f"MYTHO_ENRICHER erreur: {e}")
            state["mytho_enriched"] = state.get("epic_draft", "")

        return state

    # =========================================================================
    # NODE 8: POETIC_FORMATTER
    # =========================================================================

    def _poetic_formatter(self, state: EpicState) -> EpicState:
        """Formater en prose epique/biblique avec versets."""
        logger.info("Node 8: POETIC_FORMATTER")

        prompt = PROMPT_POETIC_FORMATTER.format(
            text=state.get("mytho_enriched", state.get("epic_draft", ""))
        )

        try:
            with self._llm_session() as llm:
                response = llm.generate(
                    prompt=prompt,
                    system_prompt=SYSTEM_EPIC_MASTER,
                    temperature=0.5,
                    max_tokens=40000
                )

            state["poetic_formatted"] = response

            logger.info(f"POETIC_FORMATTER: {len(response)} chars")

        except Exception as e:
            logger.error(f"POETIC_FORMATTER erreur: {e}")
            state["poetic_formatted"] = state.get("mytho_enriched", "")

        return state

    # =========================================================================
    # NODE 9: CONSISTENCY_CHECK
    # =========================================================================

    def _consistency_check(self, state: EpicState) -> EpicState:
        """Verification finale coherence et fidelite."""
        logger.info("Node 9: CONSISTENCY_CHECK")

        prompt = PROMPT_CONSISTENCY_CHECK.format(
            bio_raw=state.get("bio_raw", ""),
            final_epic=state.get("poetic_formatted", "")[:30000]
        )

        try:
            with self._llm_session() as llm:
                response = llm.generate(
                    prompt=prompt,
                    system_prompt=SYSTEM_EPIC_MASTER,
                    temperature=0.2,
                    max_tokens=2000
                )

            check_result = self._parse_json_response(response)

            # Appliquer corrections si necessaire
            if check_result.get("corrections_needed"):
                corrections = check_result["corrections_needed"]
                logger.info(f"CONSISTENCY_CHECK: {len(corrections)} corrections")
                # Note: corrections automatiques futures

            # Sanitize le texte final pour enlever artefacts LLM
            final_text = state.get("poetic_formatted", "")
            final_text = self._sanitize_llm_output(final_text)
            state["final_epic"] = final_text

            quality = check_result.get("quality_assessment", {})
            logger.info(
                f"CONSISTENCY_CHECK: style={quality.get('style_uniformity', 'N/A')}/10, "
                f"epic={quality.get('epic_atmosphere', 'N/A')}/10"
            )

        except Exception as e:
            logger.error(f"CONSISTENCY_CHECK erreur: {e}")
            state["final_epic"] = state.get("poetic_formatted", "")

        return state

    # =========================================================================
    # NODE 10: LATEX_EPIC
    # =========================================================================

    def _latex_epic(self, state: EpicState) -> EpicState:
        """Generer PDF via LaTeX."""
        logger.info("Node 10: LATEX_EPIC")

        try:
            from src.export.latex_generator import LaTeXGenerator
            from src.export.pdf_exporter import PDFExporter

            # Preparer actes pour LaTeX
            epic_text = state.get("final_epic", "")
            acts = self._split_into_acts(epic_text)

            # Ajouter propheties depuis structure_map si disponible
            structure_map = state.get("structure_map", {})
            for i, act in enumerate(acts):
                act_info = next(
                    (a for a in structure_map.get("acts", [])
                     if a.get("act_num") == i + 1),
                    {}
                )
                if act_info.get("prophecy"):
                    act["prophecy"] = act_info["prophecy"]

            generator = LaTeXGenerator()

            # Generer LaTeX avec methode epic
            invocation = PROMPT_INVOCATION.format(
                epic_name=state.get("epic_name", "Heros")
            )
            colophon = PROMPT_COLOPHON.format(
                epic_name=state.get("epic_name", "Heros")
            )

            latex_content = generator.generate_epic(
                epic_name=state.get("epic_name", "Heros"),
                acts=acts,
                invocation=invocation,
                colophon=colophon,
                original_biography=state.get("bio_raw", ""),
                sources=state.get("sources_map", {}),
                generation_date=datetime.now().strftime("%d/%m/%Y")
            )

            # Compiler PDF
            exporter = PDFExporter()
            output_dir = Path(config.PDF_OUTPUT_DIR)
            output_dir.mkdir(parents=True, exist_ok=True)

            # Nom de fichier safe
            safe_name = "".join(
                c if c.isalnum() or c in "-_" else "_"
                for c in state.get("epic_name", "heros")
            )
            output_path = output_dir / f"epopee_{safe_name}_{datetime.now():%Y%m%d_%H%M}.pdf"

            pdf_path = exporter.export(latex_content, output_path)

            state["metadata"]["pdf_path"] = str(pdf_path)
            state["metadata"]["latex_content"] = latex_content[:1000]  # Debug
            logger.info(f"LATEX_EPIC: PDF genere {pdf_path}")

        except ImportError as e:
            logger.warning(f"LATEX_EPIC: Module non disponible: {e}")
            state["metadata"]["pdf_path"] = None

        except Exception as e:
            logger.error(f"LATEX_EPIC erreur: {e}")
            state["metadata"]["pdf_path"] = None
            state["metadata"]["latex_error"] = str(e)

        return state

    # =========================================================================
    # HELPERS
    # =========================================================================

    def _sanitize_llm_output(self, text: str) -> str:
        """Nettoie les artefacts LLM du texte.

        Supprime les balises de raisonnement interne comme:
        - <|channel|>analysis<|message|>...
        - <|im_start|>...<|im_end|>
        - <|assistant|>...<|user|>
        - Texte de raisonnement avant le contenu epique

        Args:
            text: Texte potentiellement contamine par artefacts LLM

        Returns:
            Texte nettoye
        """
        import re

        if not text:
            return ""

        # Pattern pour balises LM Studio / LLM
        patterns = [
            r'<\|channel\|>[^<]*<\|message\|>',  # <|channel|>analysis<|message|>
            r'<\|im_start\|>.*?<\|im_end\|>',     # Balises IM
            r'<\|assistant\|>',                    # Marqueur assistant
            r'<\|user\|>',                         # Marqueur user
            r'<\|system\|>',                       # Marqueur system
            r'<\|endoftext\|>',                    # End of text
            r'<\|[a-z_]+\|>',                      # Autres balises generiques
        ]

        for pattern in patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE | re.DOTALL)

        # Chercher le debut du contenu epique reel
        # Patterns typiques de debut d'epopee
        epic_starts = [
            r'(Chante,?\s+[oô]\s+Muse)',           # Invocation Muse
            r'(En\s+ce\s+temps[‑-]l[àa])',         # "En ce temps-là"
            r'(\*{0,2}Acte\s+[IVX\d]+)',           # Acte I, Acte 1
            r'(#\s*ACTE\s+\d+)',                   # # ACTE 1
            r'(Il\s+advint\s+qu)',                 # "Il advint que"
            r'(Ainsi\s+parla)',                    # "Ainsi parla"
            r'(Voici\s+l\')',                      # "Voici l'"
            r'(\d+\.\s+\*)',                       # 1. *prophecy*
        ]

        for pattern in epic_starts:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                # Trouver le debut de la ligne contenant ce pattern
                line_start = text.rfind('\n', 0, match.start())
                if line_start == -1:
                    line_start = 0
                else:
                    line_start += 1  # Apres le newline
                text = text[line_start:]
                break

        # Supprimer les lignes de raisonnement LLM (commentaires en anglais)
        reasoning_patterns = [
            r".*That'?s \d+ lines?.*",               # "That's 2 lines."
            r".*We need to.*",                       # "We need to..."
            r".*Let'?s (plan|write|break|adjust|restructure|count).*",
            r".*This is \d+ line.*",                 # "This is 1 line"
            r"^Break(:| into).*$",                   # "Break: two lines"
            r"^But we have too many.*$",             # "But we have..."
            r"^Good\.$",                             # "Good."
            r"^\d+[a-z]\.\s+[A-Z]",                  # "6a. Né le..." numbered sub-items
            r"^Also .*$",                            # "Also incorporate..."
            r".*The (requirement|user) (is|wants).*",
            r"^We (should|could|can|must|already).*$",
            r"^Now we need.*$",                      # "Now we need..."
            r"^Each verse.*$",                       # "Each verse must be..."
            r"^Verse \d+:.*$",                       # "Verse 1: ..."
            r"^need \d+.*lines.*$",                  # "need 2-4 lines"
            r"^[0-9]+[a-z]?\.$",                     # Just "6a." alone
        ]

        lines = text.split('\n')
        clean_lines = []
        for line in lines:
            is_reasoning = False
            stripped = line.strip()
            for pattern in reasoning_patterns:
                if re.match(pattern, stripped, re.IGNORECASE):
                    is_reasoning = True
                    break
            if not is_reasoning:
                clean_lines.append(line)

        text = '\n'.join(clean_lines)

        # Nettoyer les lignes vides multiples au debut
        text = text.lstrip('\n ')

        # Si le texte commence par des caracteres non-alphabetiques,
        # chercher le premier caractere alphabetique
        if text and not text[0].isalpha():
            # Chercher le premier caractere alphabetique (majuscule ou minuscule)
            match = re.search(r'[A-Za-zÀ-ÿ*#]', text)
            if match:
                text = text[match.start():]

        # Nettoyer les lignes vides multiples
        text = re.sub(r'\n{3,}', '\n\n', text)

        return text.strip()

    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        """Parse reponse JSON du LLM."""
        # Nettoyer artefacts LLM d'abord
        response = self._sanitize_llm_output(response)

        # Nettoyer markdown
        response = response.strip()
        if response.startswith("```json"):
            response = response[7:]
        if response.startswith("```"):
            response = response[3:]
        if response.endswith("```"):
            response = response[:-3]

        try:
            return json.loads(response.strip())
        except json.JSONDecodeError:
            # Essayer de trouver JSON dans la reponse
            import re
            match = re.search(r'\{[\s\S]*\}', response)
            if match:
                try:
                    return json.loads(match.group())
                except:
                    pass
            return {"raw_response": response}

    def _split_into_acts(self, text: str) -> List[Dict[str, Any]]:
        """Decouper texte en actes pour LaTeX."""
        import re

        # Sanitize le texte d'abord
        text = self._sanitize_llm_output(text)

        acts = []
        # Patterns multiples pour detecter les actes (ordre de priorite)
        patterns = [
            r'#{1,3}\s*ACTE\s*(\d+)\s*[:\-–—]\s*([^\n]+)',  # # ACTE 1: Titre
            r'\*{0,2}ACTE\s*(\d+)\s*[:\-–—]\s*([^\n*]+)\*{0,2}',  # ACTE 1: ou **ACTE 1:**
            r'ACTE\s+([IVXLC]+)\s*[:\-–—]\s*([^\n]+)',  # ACTE I: (chiffres romains)
            r'(?:^|\n)\s*(\d+)\.\s*ACTE\s*[:\-–—]?\s*([^\n]+)',  # 1. ACTE: Titre
            r'(?:^|\n)={3,}\s*ACTE\s*(\d+)\s*[:\-–—]?\s*([^\n]+)\s*={3,}',  # === ACTE 1 ===
        ]

        matches = []
        for pattern in patterns:
            matches = list(re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE))
            if matches:
                logger.debug(f"Pattern trouve: {pattern[:30]}... ({len(matches)} matches)")
                break

        # Si pas de matches, essayer de detecter par "Verse" ou sections numerotees
        if not matches:
            # Fallback: chercher pattern "Verse X:" ou "Section X:"
            alt_patterns = [
                r'(?:^|\n)\s*Verse\s*(\d+)\s*[:\-–—]?\s*([^\n]*)',
                r'(?:^|\n)\s*Chant\s*(\d+)\s*[:\-–—]?\s*([^\n]*)',
                r'(?:^|\n)\s*Livre\s*(\d+)\s*[:\-–—]?\s*([^\n]*)',
            ]
            for pattern in alt_patterns:
                alt_matches = list(re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE))
                if alt_matches:
                    logger.info(f"Fallback pattern: {pattern[:30]}... ({len(alt_matches)} matches)")
                    # Regrouper par "Acte" tous les 3-4 verses
                    verses_per_act = max(1, len(alt_matches) // 7)
                    for act_idx in range(7):
                        start_verse = act_idx * verses_per_act
                        end_verse = min((act_idx + 1) * verses_per_act, len(alt_matches))
                        if start_verse >= len(alt_matches):
                            break

                        # Collecter le contenu de ces verses
                        start_pos = alt_matches[start_verse].start()
                        end_pos = alt_matches[end_verse - 1].end() if end_verse > 0 else len(text)
                        if end_verse < len(alt_matches):
                            end_pos = alt_matches[end_verse].start()
                        elif act_idx == 6:  # Dernier acte
                            end_pos = len(text)

                        content = text[start_pos:end_pos].strip()
                        if content:
                            acts.append({
                                "title": f"Acte {act_idx + 1}: Chant {start_verse + 1} a {end_verse}",
                                "content": content,
                                "citations": []
                            })
                    if acts:
                        return acts
                    break

        for i, match in enumerate(matches):
            act_num = match.group(1)
            title = match.group(2).strip()

            # Trouver contenu jusqu'au prochain acte ou fin
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            content = text[start:end].strip()

            # Sanitize le contenu de l'acte
            content = self._sanitize_llm_output(content)

            # S'assurer que le contenu commence par une lettre pour lettrine
            if content and not content[0].isalpha():
                # Prefixer avec un debut narratif si necessaire
                content = "En ce temps-la, " + content.lstrip('0123456789.-*#: \n\t')

            acts.append({
                "title": f"Acte {act_num}: {title}",
                "content": content,
                "citations": []  # A remplir si necessaire
            })

        # Si pas d'actes trouves, tout en un seul
        if not acts:
            content = self._sanitize_llm_output(text)
            if content and not content[0].isalpha():
                content = "En ce temps-la, " + content.lstrip('0123456789.-*#: \n\t')
            acts = [{
                "title": "L'Epopee",
                "content": content,
                "citations": []
            }]

        return acts

    # =========================================================================
    # API PUBLIQUE
    # =========================================================================

    def query(self, bio_raw: str, epic_name: str) -> Dict[str, Any]:
        """Point d'entree principal.

        Args:
            bio_raw: Biographie brute (CV, texte libre)
            epic_name: Nom du heros pour l'epopee

        Returns:
            Dict avec epic, sources, bio_facts, pdf_path
        """
        logger.info(f"=== EPIC BIOGRAPHY: {epic_name} ===")

        initial_state: EpicState = {
            "bio_raw": bio_raw,
            "epic_name": epic_name,
            "epic_chunks": [],
            "bio_facts": {},
            "style_analysis": {},
            "structure_map": {},
            "epic_draft": "",
            "coherent_inventions": [],
            "mytho_enriched": "",
            "poetic_formatted": "",
            "final_epic": "",
            "sources_map": {},
            "draft_iteration": 0,
            "coherence_passed": False,
            "profile": "epic_biography",
            "metadata": {
                "start_time": datetime.now().isoformat(),
                "errors": []
            }
        }

        # Executer le graphe
        final_state = self.graph.invoke(initial_state)

        # Calculer stats
        final_state["metadata"]["end_time"] = datetime.now().isoformat()
        final_state["metadata"]["total_words"] = len(
            final_state.get("final_epic", "").split()
        )

        logger.info(
            f"=== EPIC COMPLETE: {final_state['metadata']['total_words']} mots ==="
        )

        return {
            "epic": final_state.get("final_epic", ""),
            "sources": final_state.get("sources_map", {}),
            "bio_facts": final_state.get("bio_facts", {}),
            "pdf_path": final_state.get("metadata", {}).get("pdf_path"),
            "stats": {
                "words": final_state["metadata"]["total_words"],
                "iterations": final_state.get("draft_iteration", 0),
                "coherence_passed": final_state.get("coherence_passed", False)
            }
        }


# =============================================================================
# FACTORY FUNCTION
# =============================================================================

def create_epic_biography_graph(
    retriever: Optional[SovereignRetriever] = None,
    llm_client: Optional[LMStudioClient] = None
) -> EpicBiographyGraph:
    """Factory pour creer un EpicBiographyGraph.

    Args:
        retriever: SovereignRetriever (cree si None)
        llm_client: LMStudioClient (cree si None)

    Returns:
        EpicBiographyGraph pret a l'emploi
    """
    if llm_client is None:
        llm_client = LMStudioClient()

    if retriever is None:
        from src.core.embedding_manager import EmbeddingManager
        from src.core.vectorstore_manager_qdrant import QdrantVectorStoreManager

        embedding_manager = EmbeddingManager()
        vectorstore = QdrantVectorStoreManager(embedding_manager)
        retriever = SovereignRetriever(vectorstore, llm_client=llm_client)

    return EpicBiographyGraph(retriever, llm_client)


# =============================================================================
# TEST MODULE
# =============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=== Test EpicBiographyGraph ===\n")

    # Test biographie simple
    test_bio = """
    Jean Dupont, ne le 15 mars 1970 a Lyon.
    Enfance difficile, perte de son pere a 10 ans.
    Etudes brillantes malgre les obstacles, diplome ingenieur en 1992.
    Fonde sa startup en 2000, echec initial puis succes en 2005.
    Mentor pour de nombreux jeunes entrepreneurs.
    Reconnu comme leader dans son domaine en 2015.
    """

    print("Biographie test:")
    print(test_bio)
    print("\nPour tester, executez:")
    print("  graph = create_epic_biography_graph()")
    print("  result = graph.query(bio_raw=test_bio, epic_name='Jean Dupont')")
    print("  print(result['epic'][:2000])")
