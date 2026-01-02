"""Gradio Web Interface for LangRag System

5-Tab Interface:
1. Chat & Interactive (Quick/Deep modes)
2. Production Reports (streaming 12-section astrology reports)
3. Knowledge Base Ingestion (hierarchical splitting)
4. Admin & Stats (CPU/GPU monitoring, database stats)
5. Document Management (profile & document operations)

Features:
- Permanent system monitoring (CPU%, GPU%, GPU Memory)
- 32 CPU threads configuration
- Streaming status updates
- Profile-based retrieval
- Profile management (create, delete, migrate documents)
- Document browser & deletion
"""
import gradio as gr
import logging
import sys
from pathlib import Path
import json
from typing import Dict, List, Generator
from datetime import datetime
import psutil
import os
import threading
import uuid

# Configure 32 CPU threads for all operations
os.environ["OMP_NUM_THREADS"] = "32"
os.environ["MKL_NUM_THREADS"] = "32"
os.environ["OPENBLAS_NUM_THREADS"] = "32"
os.environ["VECLIB_MAXIMUM_THREADS"] = "32"
os.environ["NUMEXPR_NUM_THREADS"] = "32"

# Enable experimental ROCm features for AMD GPU
os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"

from concurrent.futures import ThreadPoolExecutor, as_completed

# Add parent path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config.config import config
from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager
from src.core.docstore_manager import DocStoreManager
from src.core.retriever_manager import SovereignRetriever, RetrievalMode
from src.core.llm_client import LMStudioClient
from src.graphs.profiles.astrology_graph import AstrologyGraph
from src.graphs.profiles.shamanic_healing_graph import ShamanicHealingGraph
from src.graphs.profiles.epic_biography_graph import create_epic_biography_graph
from src.ingestion.document_loader import DocumentLoader
from src.ingestion.adaptive_splitter import AdaptiveTextSplitter
from src.ingestion.chunk_config import ChunkConfigManager
from src.ingestion.document_preprocessor import DocumentPreprocessor
from src.ingestion.semantic_chunking_sota import SemanticChunkerSOTA
from src.core.citation_manager import resolve_citation

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# Suppress noisy warnings from third-party libraries
logging.getLogger('unstructured').setLevel(logging.ERROR)
logging.getLogger('PIL.PngImagePlugin').setLevel(logging.ERROR)

# ============================================================================
# Global Components (Initialized on Startup)
# ============================================================================

EMBEDDING_MANAGER = None
VECTORSTORE = None
DOCSTORE = None
RETRIEVER = None
LLM_CLIENT = None
ASTROLOGY_GRAPH = None
SHAMANIC_GRAPH = None  # Graph spécialisé Soins Chamaniques (MODE STRICT)
POLICE_PLOT_GRAPH = None  # Graph générateur de scénarios policiers alambiqués

# OptimizedRAG Components
INTENT_ROUTER = None
MULTI_QUERY_GEN = None
HYBRID_RETRIEVER = None
CROSS_ENCODER_RERANKER = None
OPTIMIZED_RAG = None  # Pipeline complet

# Analytics Components
CHUNK_ANALYZER = None
USAGE_TRACKER = None
VECTORSPACE_ANALYZER = None


def initialize_components():
    """Initialize all system components"""
    global EMBEDDING_MANAGER, VECTORSTORE, DOCSTORE, RETRIEVER, LLM_CLIENT, ASTROLOGY_GRAPH, SHAMANIC_GRAPH, POLICE_PLOT_GRAPH
    global CHUNK_ANALYZER, USAGE_TRACKER, VECTORSPACE_ANALYZER
    global INTENT_ROUTER, MULTI_QUERY_GEN, HYBRID_RETRIEVER, CROSS_ENCODER_RERANKER, OPTIMIZED_RAG

    try:
        logger.info("Initializing LangRag components...")

        # Embedding Manager
        EMBEDDING_MANAGER = EmbeddingManager()
        logger.info("✓ Embedding Manager initialized")

        # VectorStore (hierarchical mode) - via factory (Qdrant backend)
        VECTORSTORE = create_vectorstore_manager(
            EMBEDDING_MANAGER,
            collection_mode="hierarchical"
        )
        logger.info(f"✓ VectorStore initialized ({config.VECTORSTORE_BACKEND}, hierarchical mode)")

        # DocStore
        DOCSTORE = DocStoreManager(config.DOCSTORE_DIR)
        logger.info("✓ DocStore initialized")

        # Retriever Mode (configurable via config.SOVEREIGN_RETRIEVAL_MODE)
        retrieval_mode_map = {
            "CHILD_ONLY": RetrievalMode.CHILD_ONLY,
            "PARENT_CONTEXT": RetrievalMode.PARENT_CONTEXT,
            "FULL_DOCUMENT": RetrievalMode.FULL_DOCUMENT
        }
        # LLM Client (Initialize FIRST for context window detection)
        LLM_CLIENT = LMStudioClient(verbose=True)
        logger.info("✓ LLM Client initialized")

        retrieval_mode = retrieval_mode_map.get(
            config.SOVEREIGN_RETRIEVAL_MODE,
            RetrievalMode.PARENT_CONTEXT  # Default to PARENT_CONTEXT
        )

        RETRIEVER = SovereignRetriever(
            vectorstore=VECTORSTORE,
            docstore=DOCSTORE,
            mode=retrieval_mode,
            llm_client=LLM_CLIENT  # Pass LLM client for context window detection
        )
        logger.info(f"✓ SovereignRetriever initialized ({config.SOVEREIGN_RETRIEVAL_MODE} mode)")

        # === OPTIMIZED RAG PIPELINE ===
        if config.USE_OPTIMIZED_RAG:
            logger.info("Initializing OptimizedRAG pipeline...")

            from src.retrieval import (
                IntentRouter,
                MultiQueryGenerator,
                HybridRetriever,
                CrossEncoderReranker,
                OptimizedRAGPipeline
            )

            INTENT_ROUTER = IntentRouter(llm_client=LLM_CLIENT)
            logger.info("✓ IntentRouter initialized")

            MULTI_QUERY_GEN = MultiQueryGenerator(llm_client=LLM_CLIENT)
            logger.info("✓ MultiQueryGenerator initialized")

            HYBRID_RETRIEVER = HybridRetriever(
                vectorstore_manager=VECTORSTORE,
                sovereign_retriever=RETRIEVER,
                alpha=config.HYBRID_ALPHA
            )
            logger.info(f"✓ HybridRetriever initialized (alpha={config.HYBRID_ALPHA})")

            CROSS_ENCODER_RERANKER = CrossEncoderReranker(
                model_name=config.RERANKER_MODEL
            )
            logger.info(f"✓ CrossEncoderReranker initialized (model={config.RERANKER_MODEL})")

            OPTIMIZED_RAG = OptimizedRAGPipeline(
                intent_router=INTENT_ROUTER,
                multi_query_gen=MULTI_QUERY_GEN,
                hybrid_retriever=HYBRID_RETRIEVER,
                sovereign_retriever=RETRIEVER,
                reranker=CROSS_ENCODER_RERANKER,
                vectorstore=VECTORSTORE
            )
            logger.info("✓ OptimizedRAGPipeline initialized")

            # Use OptimizedRAG for AstrologyGraph
            ASTROLOGY_GRAPH = AstrologyGraph(retriever=OPTIMIZED_RAG, llm_client=LLM_CLIENT)
            logger.info("✓ AstrologyGraph initialized with OptimizedRAG")

            # ShamanicHealingGraph (MODE STRICT - uniquement corpus chamanique)
            SHAMANIC_GRAPH = ShamanicHealingGraph(retriever=OPTIMIZED_RAG, llm_client=LLM_CLIENT)
            logger.info("✓ ShamanicHealingGraph initialized (MODE STRICT)")

            # PolicePlotGenerator (génération scénarios policiers alambiqués)
            try:
                from src.graphs.profiles.police_plot_generator import create_police_plot_generator
                POLICE_PLOT_GRAPH = create_police_plot_generator(
                    vectorstore=VECTORSTORE,
                    llm_client=LLM_CLIENT,
                    docstore=DOCSTORE
                )
                logger.info("✓ PolicePlotGenerator initialized (hybrid BM25+dense)")
            except Exception as e:
                logger.warning(f"⚠ PolicePlotGenerator not initialized: {e}")
                POLICE_PLOT_GRAPH = None

        else:
            # Use standard SovereignRetriever (backward compatibility)
            ASTROLOGY_GRAPH = AstrologyGraph(retriever=RETRIEVER, llm_client=LLM_CLIENT)
            logger.info("✓ AstrologyGraph initialized with SovereignRetriever")

            # ShamanicHealingGraph (MODE STRICT - uniquement corpus chamanique)
            SHAMANIC_GRAPH = ShamanicHealingGraph(retriever=RETRIEVER, llm_client=LLM_CLIENT)
            logger.info("✓ ShamanicHealingGraph initialized (MODE STRICT)")

            # PolicePlotGenerator (génération scénarios policiers alambiqués)
            try:
                from src.graphs.profiles.police_plot_generator import create_police_plot_generator
                POLICE_PLOT_GRAPH = create_police_plot_generator(
                    vectorstore=VECTORSTORE,
                    llm_client=LLM_CLIENT,
                    docstore=DOCSTORE
                )
                logger.info("✓ PolicePlotGenerator initialized (hybrid BM25+dense)")
            except Exception as e:
                logger.warning(f"⚠ PolicePlotGenerator not initialized: {e}")
                POLICE_PLOT_GRAPH = None

        # Analytics Components
        from src.analytics.rag_analytics import (
            ChunkDistributionAnalyzer,
            UsageTracker,
            VectorspaceAnalyzer
        )

        CHUNK_ANALYZER = ChunkDistributionAnalyzer()
        logger.info("✓ ChunkDistributionAnalyzer initialized")

        analytics_db_path = config.PROJECT_ROOT / "data" / "analytics" / "usage_metrics.db"
        USAGE_TRACKER = UsageTracker(db_path=analytics_db_path)
        logger.info(f"✓ UsageTracker initialized (DB: {analytics_db_path})")

        VECTORSPACE_ANALYZER = VectorspaceAnalyzer()
        logger.info("✓ VectorspaceAnalyzer initialized")

        logger.info("=== All components initialized successfully ===")

    except Exception as e:
        logger.error(f"Failed to initialize components: {e}", exc_info=True)
        raise


# ============================================================================
# System Monitoring Utilities
# ============================================================================

def get_system_stats() -> Dict:
    """Get current CPU/GPU/Memory statistics

    Supports both AMD (ROCm) and NVIDIA (CUDA) GPUs via PyTorch.

    Returns:
        Dict with cpu_percent, gpu_percent, gpu_memory_used, gpu_memory_total, gpu_name
    """
    stats = {
        "cpu_percent": 0.0,
        "gpu_percent": 0.0,
        "gpu_memory_used": 0,
        "gpu_memory_total": 0,
        "gpu_available": False,
        "gpu_name": "N/A",
        "timestamp": datetime.now().strftime("%H:%M:%S")
    }

    # CPU stats (32 threads)
    try:
        stats["cpu_percent"] = psutil.cpu_percent(interval=0.1)
    except Exception as e:
        logger.debug(f"CPU stats error: {e}")

    # GPU stats via PyTorch (works for AMD ROCm and NVIDIA CUDA)
    try:
        import torch
        if torch.cuda.is_available():
            stats["gpu_available"] = True

            # GPU name
            stats["gpu_name"] = torch.cuda.get_device_name(0)

            # GPU memory (PyTorch tracking)
            stats["gpu_memory_used"] = torch.cuda.memory_allocated(0) // (1024**2)  # MB
            stats["gpu_memory_total"] = torch.cuda.get_device_properties(0).total_memory // (1024**2)  # MB

            # GPU utilization (compute usage, not memory)
            # Try pynvml for NVIDIA (provides real GPU compute %)
            try:
                import pynvml
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                stats["gpu_percent"] = util.gpu  # Real compute utilization
                pynvml.nvmlShutdown()
            except:
                # AMD ROCm: PyTorch doesn't provide compute utilization
                # Set to None to indicate it's not available (not 0)
                stats["gpu_percent"] = None
    except Exception as e:
        logger.debug(f"GPU stats error: {e}")
        stats["gpu_available"] = False

    return stats


def get_thread_config() -> Dict:
    """Get CPU thread configuration

    Returns:
        Dict with num_threads and configured status
    """
    return {
        "num_threads": 32,
        "configured": True,
        "omp_threads": os.environ.get("OMP_NUM_THREADS", "not set"),
        "mkl_threads": os.environ.get("MKL_NUM_THREADS", "not set")
    }


def format_system_monitor() -> str:
    """Format system stats for display (minimalist style)

    Returns:
        HTML string with CPU/GPU/Memory stats
    """
    stats = get_system_stats()

    if stats["gpu_available"]:
        # Shorten GPU name for display
        gpu_name_short = stats["gpu_name"].replace("AMD Radeon(TM)", "AMD").replace("Graphics", "").strip()
        if len(gpu_name_short) > 20:
            gpu_name_short = gpu_name_short[:20] + "..."

        # GPU compute utilization (% like CPU %)
        if stats["gpu_percent"] is not None:
            gpu_util_str = f"{stats['gpu_percent']:.0f}%"
        else:
            gpu_util_str = "N/A"  # AMD ROCm doesn't provide compute %

        # VRAM memory usage (separate from compute %)
        vram_str = f"{stats['gpu_memory_used']} MB"

        return f"""
        <div style="font-family: monospace; font-size: 12px; color: #888; padding: 5px; background: #1a1a1a; border-radius: 3px;">
            CPU: {stats['cpu_percent']:.1f}% | GPU ({gpu_name_short}): {gpu_util_str} | VRAM: {vram_str} | {stats['timestamp']}
        </div>
        """
    else:
        return f"""
        <div style="font-family: monospace; font-size: 12px; color: #888; padding: 5px; background: #1a1a1a; border-radius: 3px;">
            CPU: {stats['cpu_percent']:.1f}% | GPU: N/A | VRAM: 0 MB | {stats['timestamp']}
        </div>
        """


# ============================================================================
# Tab 1: Chat & Interactive
# ============================================================================

def handle_chat(message: str, history: List, profile: str, mode: str) -> str:
    """Handle chat messages with Quick/Quick+Intent/Deep modes

    Args:
        message: User question
        history: Conversation history (list of dictionaries)
        profile: Profile filter (astrology, generic, shamanic_healing, etc.)
        mode: "Quick", "Quick+Intent", or "Deep"
            - Quick: Direct quick_query (fastest)
            - Quick+Intent: IntentRouter classification + quick_query (smart routing)
            - Deep: Full graph execution (comprehensive)

    Returns:
        Response string
    """
    try:
        if not message or message.strip() == "":
            return "Veuillez entrer une question."

        # Ensure components initialized
        if ASTROLOGY_GRAPH is None or POLICE_PLOT_GRAPH is None:
            logger.info("Re-initializing components (ASTROLOGY_GRAPH=%s, POLICE_PLOT_GRAPH=%s)",
                       ASTROLOGY_GRAPH is not None, POLICE_PLOT_GRAPH is not None)
            initialize_components()

        # Sélectionner le bon graph selon le profil
        if profile == "shamanic_healing":
            # Graph spécialisé Soins Chamaniques (MODE STRICT)
            selected_graph = SHAMANIC_GRAPH
            logger.info(f"Using ShamanicHealingGraph (MODE STRICT)")
        elif profile == "roman_policier":
            # Graph générateur de scénarios policiers alambiqués
            if POLICE_PLOT_GRAPH is not None:
                selected_graph = POLICE_PLOT_GRAPH
                logger.info(f"Using PolicePlotGenerator (hybrid BM25+dense)")
            else:
                # Fallback to astrology graph if not initialized
                selected_graph = ASTROLOGY_GRAPH
                logger.warning(f"PolicePlotGenerator not available, using AstrologyGraph")
        else:
            # Graph astrologique par défaut
            selected_graph = ASTROLOGY_GRAPH
            logger.info(f"Using AstrologyGraph (profile={profile})")

        # Handle based on mode
        if mode == "Quick":
            # Quick mode: Use quick_query (faster, lighter)
            logger.info(f"Quick mode query: {message[:50]}... (profile={profile})")
            result = selected_graph.quick_query(
                question=message,
                profile=profile
            )

            # Analytics tracking: log query with retrieved chunks if available
            if USAGE_TRACKER and result.get("retrieved_chunks"):
                try:
                    USAGE_TRACKER.log_retrieval(
                        query=message,
                        results=result["retrieved_chunks"],
                        profile=profile,
                        mode="quick"
                    )
                except Exception as e:
                    logger.debug(f"Analytics tracking error: {e}")

            return result.get("answer", "Erreur de génération")

        elif mode == "Quick+Intent":
            # Quick+Intent mode: IntentRouter classification + quick_query
            logger.info(f"Quick+Intent mode query: {message[:50]}... (profile={profile})")

            # 1. Classify intent if IntentRouter available
            intent_info = ""
            strategy = "vector"
            subqueries = [message]

            if INTENT_ROUTER is not None:
                try:
                    analysis = INTENT_ROUTER.classify(message)
                    strategy = analysis.strategy
                    subqueries = analysis.subqueries
                    # Afficher intents détectés
                    intents_display = ", ".join(f"`{sq}`" for sq in subqueries)
                    intent_info = f"\n\n---\n📊 **Intent Analysis**: {analysis.n_intents} intent(s) → stratégie `{strategy}`"
                    intent_info += f"\n🎯 **Intents détectés**: {intents_display}"
                    logger.info(f"IntentRouter: n_intents={analysis.n_intents}, strategy={strategy}, intents={subqueries}")
                except Exception as e:
                    logger.warning(f"IntentRouter error: {e}, falling back to vector")
                    intent_info = f"\n\n---\n⚠️ IntentRouter fallback (erreur: {e})"
            else:
                intent_info = "\n\n---\n⚠️ IntentRouter non initialisé"

            # 2. For decompose strategy, aggregate results from subqueries
            if strategy == "decompose" and len(subqueries) > 1:
                # Multi-query: aggregate answers
                answers = []
                for sq in subqueries[:3]:  # Limit to 3 subqueries for speed
                    sub_result = selected_graph.quick_query(question=sq, profile=profile)
                    answers.append(f"**{sq}**:\n{sub_result.get('answer', 'N/A')[:500]}")
                combined_answer = "\n\n".join(answers)
                return combined_answer + intent_info
            else:
                # Single query (vector/hybrid)
                result = selected_graph.quick_query(
                    question=message,
                    profile=profile
                )

                # Analytics tracking
                if USAGE_TRACKER and result.get("retrieved_chunks"):
                    try:
                        USAGE_TRACKER.log_retrieval(
                            query=message,
                            results=result["retrieved_chunks"],
                            profile=profile,
                            mode="quick+intent"
                        )
                    except Exception as e:
                        logger.debug(f"Analytics tracking error: {e}")

                return result.get("answer", "Erreur de génération") + intent_info

        else:  # Deep mode
            # Deep mode: Use full graph (comprehensive)
            logger.info(f"Deep mode query: {message[:50]}... (profile={profile})")
            result = selected_graph.query(
                question=message,
                profile=profile
            )

            # Analytics tracking: log query with retrieved chunks if available
            if USAGE_TRACKER and result.get("retrieved_chunks"):
                try:
                    USAGE_TRACKER.log_retrieval(
                        query=message,
                        results=result["retrieved_chunks"],
                        profile=profile,
                        mode="deep"
                    )
                except Exception as e:
                    logger.debug(f"Analytics tracking error: {e}")

            return result.get("answer", "Erreur de génération")

    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        return f"Erreur: {str(e)}"


# ============================================================================
# Tab 2: Production Reports
# ============================================================================

def generate_report(profile: str, birth_data_json: str, question: str) -> Generator[str, None, None]:
    """Generate streaming astrology report (12 sections)

    Args:
        profile: Profile (astrology, etc.)
        birth_data_json: JSON with date, time, location
        question: Analysis question

    Yields:
        Status strings for streaming display
    """
    try:
        yield "🚀 Démarrage génération rapport..."

        # Parse birth data
        try:
            birth_data = json.loads(birth_data_json) if birth_data_json else {}
        except json.JSONDecodeError:
            yield "❌ Erreur: Données naissance invalides (JSON malformé)"
            return

        yield f"📅 Données naissance: {birth_data.get('date', 'N/A')}"

        # Ensure components initialized
        if ASTROLOGY_GRAPH is None:
            initialize_components()

        yield "🔍 Recherche corpus astrologique..."

        # Generate report via graph
        # Note: This would need to be adapted to stream section-by-section
        # For now, simulate streaming
        sections = [
            "Section 1: Vue d'ensemble",
            "Section 2: Configurations majeures",
            "Section 3: Planètes personnelles",
            "Section 4: Planètes transpersonnelles",
            "Section 5: Dynamiques relationnelles",
            "Section 6: Secteurs de vie",
            "Section 7: Chemin karmique",
            "Section 8: Synthèse",
            "Section 9a: Dates passées (1/2)",
            "Section 9b: Dates passées (2/2)",
            "Section 10a: Dates futures (1/2)",
            "Section 10b: Dates futures (2/2)"
        ]

        for i, section in enumerate(sections):
            yield f"⏳ Génération {section}... ({i+1}/12)"
            # In real implementation, this would call graph nodes
            # For now, just simulate progress

        yield "✅ Génération sections terminée, assemblage final..."

        # Generate actual report using query method
        result = ASTROLOGY_GRAPH.query(
            question=question,
            birth_data=birth_data,
            chart_elements={}
        )

        yield f"\n\n=== RAPPORT COMPLET ===\n\n{result.get('answer', 'Erreur généré')}"

    except Exception as e:
        logger.error(f"Report generation error: {e}", exc_info=True)
        yield f"❌ Erreur: {str(e)}"


# ============================================================================
# Tab 3: Knowledge Base Ingestion
# ============================================================================

def run_ingestion(directory_path: str, profile: str, reset_db: bool, skip_duplicates: bool = True) -> Generator[str, None, None]:
    """Run hierarchical ingestion on directory

    Args:
        directory_path: Path to documents directory
        profile: Profile for metadata
        reset_db: Whether to reset collections first
        skip_duplicates: Whether to skip documents that already exist

    Yields:
        Status strings for streaming display
    """
    import time
    start_time = time.time()

    # IMMEDIATE first yield for user feedback
    yield f"🚀 GO pour ingestion!"
    yield f"📋 Paramètres:"
    yield f"  - Répertoire: {directory_path}"
    yield f"  - Profil: {profile}"
    yield f"  - Reset DB: {'Oui' if reset_db else 'Non'}"
    yield f"  - Skip Duplicates: {'Oui' if skip_duplicates else 'Non'}"
    yield ""

    # DEBUG: Log received parameters
    logger.info(f"=== INGESTION PARAMETERS ===")
    logger.info(f"  Directory: {directory_path}")
    logger.info(f"  Profile: {profile}")
    logger.info(f"  Reset DB: {reset_db}")
    logger.info(f"  Skip Duplicates: {skip_duplicates}")
    logger.info(f"=============================")

    def format_time(seconds):
        """Format seconds to human-readable string"""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            mins = seconds / 60
            return f"{mins:.1f}min"
        else:
            hours = seconds / 3600
            return f"{hours:.1f}h"

    def get_elapsed():
        """Get elapsed time string"""
        elapsed = time.time() - start_time
        return format_time(elapsed)

    try:
        yield "📂 Démarrage ingestion hiérarchique..."

        # Validate directory
        dir_path = Path(directory_path)
        if not dir_path.exists():
            yield f"❌ Erreur: Répertoire introuvable: {directory_path}"
            return

        yield f"📁 Répertoire: {directory_path}"

        # Reset if requested
        if reset_db:
            yield "⚠️  RESET: Suppression collections parent_chunks et child_chunks..."
            VECTORSTORE.reset_collections()
            DOCSTORE.reset_store()
            yield "✅ Collections réinitialisées"

        # PHASE 1: Pre-processing (Convert all formats to Markdown)
        preprocessing_start = time.time()
        yield f"🔄 PHASE 1: Pré-traitement - Normalisation en Markdown... [{get_elapsed()}]"

        # Find all supported files in directory
        supported_exts = {'.pdf', '.epub', '.docx', '.txt', '.md'}
        all_files = list(dir_path.rglob('*'))
        supported_files = [f for f in all_files if f.suffix.lower() in supported_exts and f.is_file()]

        yield f"📋 {len(supported_files)} fichiers supportés trouvés | [{get_elapsed()}]"

        # PRE-SCAN for duplicates BEFORE conversion (skip_duplicates enabled)
        non_md_files = [f for f in supported_files if f.suffix.lower() != '.md']
        md_files = [f for f in supported_files if f.suffix.lower() == '.md']

        if skip_duplicates and non_md_files:
            yield f"🔍 Pré-scan des doublons AVANT conversion (tous profils)... | [{get_elapsed()}]"
            prescan_result = prescan_files_for_duplicates(non_md_files, profile)

            if prescan_result["duplicate_count"] > 0:
                # Count duplicates by profile
                dup_profiles = prescan_result.get("duplicate_profiles", {})
                profile_counts = {}
                for dup_file, dup_profile in dup_profiles.items():
                    profile_counts[dup_profile] = profile_counts.get(dup_profile, 0) + 1

                yield f"⚠️  {prescan_result['duplicate_count']} fichiers déjà ingérés détectés (skip conversion) | [{get_elapsed()}]"
                yield f"   ✅ Nouveaux fichiers : {len(prescan_result['new_files'])}"
                yield f"   ⏭️  Doublons ignorés : {prescan_result['duplicate_count']}"

                # Show profile breakdown if duplicates span multiple profiles
                if len(profile_counts) > 1 or (len(profile_counts) == 1 and list(profile_counts.keys())[0] != profile):
                    yield f"   📊 Profils existants : {', '.join([f'{p} ({c})' for p, c in profile_counts.items()])}"

                # Update non_md_files to only include new files
                non_md_files = prescan_result["new_files"]
            else:
                yield f"✅ Aucun doublon détecté - tous les fichiers sont nouveaux | [{get_elapsed()}]"

        # Create preprocessor
        preprocessor = DocumentPreprocessor(output_dir=dir_path / "converted_md")
        (dir_path / "converted_md").mkdir(exist_ok=True)

        # Pre-process non-MD files (only new files after prescan)
        if non_md_files:
            yield f"⚡ Conversion de {len(non_md_files)} fichiers (PDF/EPUB/DOCX/TXT) → Markdown en parallèle (32 threads)... | [{get_elapsed()}]"

            converted_count = 0
            failed_count = 0

            with ThreadPoolExecutor(max_workers=32) as executor:
                futures = {executor.submit(preprocessor.preprocess_to_md, str(file_path)): file_path for file_path in non_md_files}
                
                for future in as_completed(futures):
                    file_path = futures[future]
                    try:
                        md_path = future.result()
                        converted_count += 1

                        if converted_count % 5 == 0 or converted_count == len(non_md_files):
                            yield f"   ⏳ Converti {converted_count}/{len(non_md_files)} fichiers... | [{get_elapsed()}]"

                    except Exception as e:
                        failed_count += 1
                        logger.warning(f"Failed to convert {file_path.name}: {e}")

            preprocessing_time = time.time() - preprocessing_start
            yield (f"✅ Pré-traitement terminé: {converted_count} convertis, {failed_count} échecs | "
                   f"Temps: {format_time(preprocessing_time)} | [{get_elapsed()}]")

            # Update file list to include converted MD files
            converted_dir = dir_path / "converted_md"
            if converted_dir.exists():
                md_files.extend(list(converted_dir.glob('*.md')))
        else:
            yield f"✅ Tous les fichiers sont déjà en Markdown, pré-traitement ignoré | [{get_elapsed()}]"

        # PHASE 2: Load documents (now all in Markdown format)
        yield f"\n📖 PHASE 2: Chargement documents Markdown... [{get_elapsed()}]"
        loader = DocumentLoader()

        # Load from original directory + converted directory
        documents = []
        yield f"⚡ Chargement en parallèle de {len(md_files)} fichiers Markdown (32 threads)... | [{get_elapsed()}]"
        
        with ThreadPoolExecutor(max_workers=32) as executor:
            futures = {executor.submit(loader.load_document, md_file): md_file for md_file in md_files}
            
            for future in as_completed(futures):
                md_file = futures[future]
                try:
                    docs = future.result()
                    documents.extend(docs)
                except Exception as e:
                    logger.warning(f"Failed to load {md_file.name}: {e}")

        if not documents:
            yield f"❌ Aucun document chargé ! | [{get_elapsed()}]"
            return

        # Calculate total size
        total_chars = sum(len(doc.page_content) for doc in documents)
        total_mb = total_chars / (1024 * 1024)
        avg_chars_per_doc = total_chars / len(documents) if documents else 0

        yield f"✅ {len(documents)} documents chargés | Taille totale: {total_mb:.2f} MB | Moyenne: {avg_chars_per_doc:.0f} chars/doc | [{get_elapsed()}]"

        # Set unique doc_id for each document (critical for parent_id uniqueness)
        import hashlib
        for doc in documents:
            if "doc_id" not in doc.metadata:
                # Generate DETERMINISTIC ID using content hash + source
                # This ensures same file always gets same doc_id (prevents duplicates)
                source = doc.metadata.get("source", "unknown")
                page = doc.metadata.get("page", 0)

                # Create stable hash from content + source path
                content_hash = hashlib.sha256(
                    (doc.page_content + source).encode('utf-8')
                ).hexdigest()[:16]

                # Deterministic doc_id: same content = same ID
                unique_id = f"doc_{hash(source)}_{page}_{content_hash}"
                doc.metadata["doc_id"] = unique_id

            # CRITICAL: Set profile metadata for all documents
            doc.metadata["profile"] = profile

        yield f"✅ doc_id déterministes et profil '{profile}' assignés | [{get_elapsed()}]"

        # Check for duplicates if skip_duplicates is enabled
        if skip_duplicates:
            duplicate_check = check_for_duplicates(documents, profile)

            if duplicate_check["duplicate_count"] > 0:
                yield f"\n⚠️  Doublons détectés: {duplicate_check['duplicate_count']} documents existent déjà"
                yield f"   - Nouveaux documents: {len(duplicate_check['new_doc_ids'])}"
                yield f"   - Doublons ignorés: {duplicate_check['duplicate_count']}"

                # Filter out duplicates
                documents = [doc for doc in documents
                            if doc.metadata.get("doc_id") in duplicate_check["new_doc_ids"]]

                yield f"✅ {len(documents)} documents à ingérer (après filtrage doublons) | [{get_elapsed()}]"

                if len(documents) == 0:
                    yield "\n⚠️  Aucun nouveau document à ingérer (tous sont des doublons)"
                    yield "💡 Conseil: Désactivez 'Skip Duplicates' pour forcer la ré-ingestion"
                    return
            else:
                yield f"✅ Aucun doublon détecté - tous les {len(documents)} documents sont nouveaux | [{get_elapsed()}]"

        # PHASE 3: LLM-based chunk configuration (optional calibration)
        llm_start = time.time()
        yield f"\n🤖 PHASE 3: Analyse LLM (calibration optionnelle) avec {LLM_CLIENT.model}... [{get_elapsed()}]"
        yield f"ℹ️  Note: Le chunking sémantique utilisera des breakpoints dynamiques basés sur la distance sémantique"

        from src.ingestion.llm_analyzer import LLMDocumentAnalyzer

        # Create analyzer with LLM analysis DISABLED (unreliable JSON generation)
        # Uses profile-based fallback only for reliable chunking config
        analyzer = LLMDocumentAnalyzer(
            llm_client=LLM_CLIENT,
            timeout=30,
            enable_llm_analysis=False  # DISABLED - Nemotron can't generate JSON reliably
        )

        # Analyze first document (representative of corpus)
        first_doc_path = Path(documents[0].metadata.get("source", ""))

        try:
            chunk_config = analyzer.analyze_document(
                document_path=first_doc_path,
                profile=profile,
                excerpt_length=2000
            )

            llm_time = time.time() - llm_start
            yield (f"✅ Analyse terminée: {chunk_config.chunk_size_tokens} tokens, "
                   f"type={chunk_config.chunk_type}, structure={chunk_config.structure} | "
                   f"Temps LLM: {format_time(llm_time)} | [{get_elapsed()}]")
            yield f"📝 Rationale: {chunk_config.rationale[:200]}..."

        except Exception as e:
            logger.warning(f"LLM analysis failed: {e}, using profile defaults")
            yield f"⚠️  Analyse LLM échouée, utilisation paramètres par défaut | [{get_elapsed()}]"
            from src.ingestion.chunk_config import ChunkConfigManager
            config_manager = ChunkConfigManager()
            chunk_config = config_manager.get_config_for_profile(profile)

        # PHASE 4: Hierarchical splitting with SOTA Semantic Chunking
        split_start = time.time()
        yield f"\n✂️  PHASE 4: Chunking sémantique SOTA (format-aware)... | [{get_elapsed()}]"

        # Use SemanticChunkerSOTA for format-aware chunking
        semantic_chunker = SemanticChunkerSOTA(
            embedding_manager=EMBEDDING_MANAGER,
            llm_client=None  # No contextual enrichment for now
        )

        parent_chunks, child_chunks = semantic_chunker.chunk_with_format_detection(
            documents=documents,
            profile=profile
        )

        split_time = time.time() - split_start
        parent_child_ratio = len(child_chunks) / len(parent_chunks) if parent_chunks else 0
        yield (f"✅ Parents: {len(parent_chunks)} | Children: {len(child_chunks)} | "
               f"Ratio: 1:{parent_child_ratio:.1f} | Temps splitting: {format_time(split_time)} | [{get_elapsed()}]")

        # Index parent chunks
        parent_index_start = time.time()
        parent_texts = [p.page_content for p in parent_chunks]
        parent_metas = [p.metadata for p in parent_chunks]
        parent_ids = [p.metadata["parent_id"] for p in parent_chunks]
        parent_mb = sum(len(t) for t in parent_texts) / (1024 * 1024)
        yield f"🔍 Indexation {len(parent_chunks)} parent chunks ({parent_mb:.2f} MB)... | [{get_elapsed()}]"

        VECTORSTORE.add_parent_chunks(parent_texts, parent_metas, parent_ids)
        parent_index_time = time.time() - parent_index_start
        yield f"✅ {len(parent_chunks)} parents indexés | Temps: {format_time(parent_index_time)} | [{get_elapsed()}]"

        # Index child chunks
        child_index_start = time.time()
        child_texts = [c.page_content for c in child_chunks]
        child_metas = [c.metadata for c in child_chunks]
        child_mb = sum(len(t) for t in child_texts) / (1024 * 1024)
        # Generate guaranteed-unique child IDs using UUID
        child_ids = [f"child_{uuid.uuid4().hex}" for _ in child_chunks]

        yield f"🔍 Indexation {len(child_chunks)} child chunks ({child_mb:.2f} MB)... | [{get_elapsed()}]"
        VECTORSTORE.add_child_chunks(child_texts, child_metas, child_ids)
        child_index_time = time.time() - child_index_start
        yield f"✅ {len(child_chunks)} children indexés | Temps: {format_time(child_index_time)} | [{get_elapsed()}]"

        # Add to DocStore
        docstore_start = time.time()
        yield f"💾 Ajout {len(documents)} documents au DocStore... | [{get_elapsed()}]"
        for doc in documents:
            doc_id = doc.metadata.get("doc_id", f"doc_{hash(doc.page_content)}")
            DOCSTORE.add_document(doc_id, doc.page_content, doc.metadata)

        docstore_time = time.time() - docstore_start
        yield f"✅ {len(documents)} documents ajoutés au DocStore | Temps: {format_time(docstore_time)} | [{get_elapsed()}]"

        # Final summary
        total_time = time.time() - start_time
        yield "\n" + "="*80
        yield "🎉 INGESTION TERMINÉE AVEC SUCCÈS!"
        yield "="*80
        yield f"📊 Documents traités: {len(documents)} ({total_mb:.2f} MB)"
        yield f"📦 Parent chunks: {len(parent_chunks)} | Child chunks: {len(child_chunks)} | Ratio: 1:{parent_child_ratio:.1f}"
        yield f"⏱️  Temps total: {format_time(total_time)}"
        yield f"   - LLM Analysis: {format_time(llm_time) if 'llm_time' in locals() else 'N/A'}"
        yield f"   - Splitting: {format_time(split_time)}"
        yield f"   - Index parents: {format_time(parent_index_time)}"
        yield f"   - Index children: {format_time(child_index_time)}"
        yield f"   - DocStore: {format_time(docstore_time)}"
        yield f"🚀 Throughput: {len(documents) / total_time:.1f} docs/sec | {total_mb / (total_time / 60):.2f} MB/min"
        yield "="*80

    except Exception as e:
        logger.error(f"Ingestion error: {e}", exc_info=True)
        yield f"❌ Erreur: {str(e)}"


# ============================================================================
# Tab 4: Admin & Stats
# ============================================================================

def get_db_stats() -> Dict:
    """Get database statistics

    Returns:
        Dict with parent_count, child_count, docstore_count, etc.
    """
    try:
        # VectorStore stats
        vs_stats = VECTORSTORE.get_collection_stats()

        # DocStore stats
        ds_stats = DOCSTORE.get_stats()

        # Combined
        combined = {
            **vs_stats,
            "docstore_count": ds_stats.get("document_count", 0),
            "docstore_size_mb": ds_stats.get("total_size_bytes", 0) / (1024**2),
            "retrieval_mode": RETRIEVER.mode.value if RETRIEVER else "unknown"
        }

        return combined

    except Exception as e:
        logger.error(f"Stats error: {e}", exc_info=True)
        return {"error": str(e)}


def format_db_stats() -> str:
    """Format database stats for display

    Returns:
        Formatted string
    """
    stats = get_db_stats()

    if "error" in stats:
        return f"Erreur: {stats['error']}"

    return f"""
📊 **STATISTIQUES BASE DE DONNÉES**

**Collections Qdrant:**
- Parent Chunks: {stats.get('parent_count', 0):,}
- Child Chunks: {stats.get('child_count', 0):,}
- Total Chunks: {stats.get('total_chunks', 0):,}

**DocStore:**
- Documents: {stats.get('docstore_count', 0):,}
- Taille: {stats.get('docstore_size_mb', 0):.2f} MB

**Retrieval:**
- Mode: {stats.get('retrieval_mode', 'unknown')}
- Distance Metric: {stats.get('distance_metric', 'unknown')}

**Configuration:**
- CPU Threads: 32
- Embedding Model: multilingual-e5-large
- Dimension: 1024
"""


# ============================================================================
# Helper Functions
# ============================================================================

def get_available_profiles() -> List[str]:
    """Get list of available profiles from config"""
    return config.AVAILABLE_PROFILES


def get_supported_file_types() -> List[str]:
    """Get supported file extensions"""
    return [".pdf", ".epub", ".txt", ".md", ".docx"]


# ============================================================================
# Document Management Functions
# ============================================================================

def prescan_files_for_duplicates(files: List[Path], profile: str) -> Dict:
    """Pre-scan files BEFORE conversion to detect duplicates based on file hash

    Args:
        files: List of file paths to check
        profile: Profile name (used for info only, detects across ALL profiles)

    Returns:
        Dict with:
        - new_files: List of files that need conversion (not in DB)
        - duplicate_files: List of files already ingested (skip conversion)
        - duplicate_count: Number of duplicates found
        - duplicate_profiles: Dict mapping duplicate files to their existing profiles
    """
    global DOCSTORE

    if not DOCSTORE:
        return {"new_files": files, "duplicate_files": [], "duplicate_count": 0, "duplicate_profiles": {}}

    # Build map of existing source files in DocStore (ALL profiles)
    # Key = filename WITHOUT extension (normalized)
    existing_sources = {}  # filename_stem -> profile
    json_files = list(DOCSTORE.storage_dir.glob("*.json"))

    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                doc_data = json.load(f)
            metadata = doc_data.get('metadata', {})
            source = metadata.get('source', '')
            if source:
                # Extract filename stem (without extension)
                # "Astrology_Book.md" -> "Astrology_Book"
                source_stem = Path(source).stem
                existing_profile = metadata.get('profile', 'unknown')
                existing_sources[source_stem] = existing_profile
        except Exception as e:
            continue

    # Filter files based on stem comparison (ignores extension)
    new_files = []
    duplicate_files = []
    duplicate_profiles = {}

    for file_path in files:
        # Compare stems: "Astrology_Book.pdf" stem = "Astrology_Book"
        file_stem = file_path.stem
        if file_stem in existing_sources:
            duplicate_files.append(file_path)
            duplicate_profiles[file_path.name] = existing_sources[file_stem]
        else:
            new_files.append(file_path)

    return {
        "new_files": new_files,
        "duplicate_files": duplicate_files,
        "duplicate_count": len(duplicate_files),
        "duplicate_profiles": duplicate_profiles
    }


def check_for_duplicates(documents: List, profile: str) -> Dict:
    """Check if documents already exist in DocStore

    Args:
        documents: List of LangChain Document objects
        profile: Profile name

    Returns:
        Dict with:
        - existing_doc_ids: List of doc_ids that already exist
        - new_doc_ids: List of doc_ids that are new
        - duplicate_count: Number of duplicates found
    """
    global DOCSTORE

    if not DOCSTORE:
        return {"existing_doc_ids": [], "new_doc_ids": [], "duplicate_count": 0}

    existing_doc_ids = []
    new_doc_ids = []

    # Get all existing documents from DocStore
    json_files = list(DOCSTORE.storage_dir.glob("*.json"))
    existing_docs_map = {}

    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                doc_data = json.load(f)
            doc_id = doc_data.get('doc_id')
            if doc_id:
                existing_docs_map[doc_id] = doc_data
        except Exception as e:
            logger.warning(f"Error reading {json_file}: {e}")

    # Check each new document
    for doc in documents:
        doc_id = doc.metadata.get("doc_id")
        if doc_id in existing_docs_map:
            existing_doc_ids.append(doc_id)
        else:
            new_doc_ids.append(doc_id)

    return {
        "existing_doc_ids": existing_doc_ids,
        "new_doc_ids": new_doc_ids,
        "duplicate_count": len(existing_doc_ids)
    }


def list_all_documents_by_profile() -> Dict[str, List[Dict]]:
    """List all documents grouped by profile

    Returns:
        Dict mapping profile names to lists of document info dicts
    """
    global VECTORSTORE, DOCSTORE

    if not VECTORSTORE or not DOCSTORE:
        return {}

    try:
        # Get all documents from DocStore
        json_files = list(DOCSTORE.storage_dir.glob("*.json"))

        # Group by profile
        docs_by_profile = {}

        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    doc_data = json.load(f)

                profile = doc_data.get('metadata', {}).get('profile', 'unknown')
                doc_id = doc_data.get('doc_id', 'unknown')
                source = doc_data.get('metadata', {}).get('source', 'unknown')
                content_length = len(doc_data.get('content', ''))

                if profile not in docs_by_profile:
                    docs_by_profile[profile] = []

                docs_by_profile[profile].append({
                    'doc_id': doc_id,
                    'source': source,
                    'content_length': content_length,
                    'profile': profile
                })
            except Exception as e:
                logger.error(f"Error reading {json_file}: {e}")

        return docs_by_profile
    except Exception as e:
        logger.error(f"Error listing documents: {e}")
        return {}


def get_migration_document_choices(profile: str) -> list:
    """Get document choices for migration checkbox group

    Args:
        profile: Profile to get documents from

    Returns:
        List of tuples (label, doc_id) for CheckboxGroup
    """
    docs_by_profile = list_all_documents_by_profile()

    if not profile or profile not in docs_by_profile:
        return []

    choices = []
    docs = docs_by_profile.get(profile, [])

    # Sort by source filename
    docs_sorted = sorted(docs, key=lambda x: x.get('source', '').lower())

    for doc in docs_sorted:
        doc_id = doc.get('doc_id', 'unknown')
        source = doc.get('source', 'unknown')
        # Use citation manager for human-readable display name
        display_name = resolve_citation(source)
        source_display = display_name[:50] + "..." if len(display_name) > 50 else display_name
        content_kb = doc.get('content_length', 0) // 1024

        label = f"📄 {source_display} ({content_kb} KB)"
        choices.append((label, doc_id))

    return choices


def format_documents_table(profile: str = None) -> str:
    """Format documents as HTML table with chunk statistics

    Args:
        profile: Optional profile filter (if None, show all)

    Returns:
        HTML table string
    """
    global VECTORSTORE

    docs_by_profile = list_all_documents_by_profile()

    if not docs_by_profile:
        return "<p>Aucun document trouvé dans la base de données.</p>"

    # Filter by profile if specified
    if profile and profile != "Tous":
        docs_by_profile = {profile: docs_by_profile.get(profile, [])}

    html = "<div style='max-height: 600px; overflow-y: auto;'>"

    for prof, docs in sorted(docs_by_profile.items()):
        if not docs:
            continue

        html += f"<h4>📁 Profil: {prof} ({len(docs)} documents)</h4>"
        html += "<table style='width: 100%; border-collapse: collapse; margin-bottom: 20px; font-size: 12px;'>"
        html += "<tr style='background: #1a1a2e; border-bottom: 2px solid #00d4ff;'>"
        html += "<th style='padding: 8px; text-align: left; color: #00d4ff; font-weight: bold;'>Doc ID</th>"
        html += "<th style='padding: 8px; text-align: left; color: #00d4ff; font-weight: bold;'>Source</th>"
        html += "<th style='padding: 8px; text-align: center; color: #00d4ff; font-weight: bold;'>Profil</th>"
        html += "<th style='padding: 8px; text-align: right; color: #00d4ff; font-weight: bold;'>Taille Doc</th>"
        html += "<th style='padding: 8px; text-align: right; color: #00d4ff; font-weight: bold;'>Parents</th>"
        html += "<th style='padding: 8px; text-align: right; color: #00d4ff; font-weight: bold;'>Enfants</th>"
        html += "<th style='padding: 8px; text-align: right; color: #00d4ff; font-weight: bold;'>Chunk Min-Max</th>"
        html += "</tr>"

        for doc in docs:
            # Color-code profile badge
            profile_color = {
                'astrology': '#9b59b6',
                'generic': '#95a5a6',
                'lawyer': '#e74c3c',
                'medical': '#e67e22',
                'psychologist': '#3498db',
                'engineer': '#2ecc71',
                'journalist': '#f39c12',
                'shamanic_healing': '#16a085',
                'unknown': '#7f8c8d'
            }.get(doc['profile'], '#95a5a6')

            # Get chunk statistics from Qdrant
            parent_count = 0
            child_count = 0
            parent_min = parent_max = child_min = child_max = 0

            if VECTORSTORE:
                try:
                    # Get parent chunks for this doc (Qdrant API)
                    parent_results = VECTORSTORE.get_parents(
                        filter_dict={"doc_id": doc['doc_id']},
                        include=["documents"]
                    )
                    parent_count = len(parent_results['ids'])
                    if parent_results.get('documents'):
                        parent_sizes = [len(d) for d in parent_results['documents']]
                        parent_min = min(parent_sizes)
                        parent_max = max(parent_sizes)

                    # Get child chunks for this doc (Qdrant API)
                    child_results = VECTORSTORE.get_children(
                        filter_dict={"doc_id": doc['doc_id']},
                        include=["documents"]
                    )
                    child_count = len(child_results['ids'])
                    if child_results.get('documents'):
                        child_sizes = [len(d) for d in child_results['documents']]
                        child_min = min(child_sizes)
                        child_max = max(child_sizes)
                except Exception as e:
                    logger.error(f"Error getting chunk stats for {doc['doc_id']}: {e}")

            # Format chunk size range
            chunk_range = ""
            if parent_count > 0 and child_count > 0:
                chunk_range = f"P:{parent_min}-{parent_max} / C:{child_min}-{child_max}"
            elif parent_count > 0:
                chunk_range = f"P:{parent_min}-{parent_max}"
            elif child_count > 0:
                chunk_range = f"C:{child_min}-{child_max}"
            else:
                chunk_range = "N/A"

            # Quality indicator for document size
            doc_size = doc['content_length']
            size_color = '#e74c3c' if doc_size < 1000 else ('#f39c12' if doc_size < 5000 else '#2ecc71')

            html += "<tr style='border-bottom: 1px solid #333;'>"
            html += f"<td style='padding: 4px; font-family: monospace; font-size: 10px;'>{doc['doc_id'][:35]}...</td>"
            html += f"<td style='padding: 4px; font-size: 11px;'>{Path(doc['source']).name[:40]}</td>"
            html += f"<td style='padding: 4px; text-align: center;'><span style='background: {profile_color}; padding: 2px 6px; border-radius: 3px; font-size: 10px;'>{doc['profile']}</span></td>"
            html += f"<td style='padding: 4px; text-align: right; color: {size_color}; font-weight: bold;'>{doc['content_length']:,}</td>"
            html += f"<td style='padding: 4px; text-align: right;'>{parent_count}</td>"
            html += f"<td style='padding: 4px; text-align: right;'>{child_count}</td>"
            html += f"<td style='padding: 4px; text-align: right; font-size: 10px;'>{chunk_range}</td>"
            html += "</tr>"

        html += "</table>"

    html += "</div>"

    return html


def get_profile_statistics() -> str:
    """Get statistics for each profile

    Returns:
        Formatted markdown string with stats
    """
    global VECTORSTORE, DOCSTORE

    if not VECTORSTORE or not DOCSTORE:
        return "Composants non initialisés"

    try:
        docs_by_profile = list_all_documents_by_profile()

        # Get chunk counts from Qdrant
        profile_stats = []

        for profile in sorted(docs_by_profile.keys()):
            # Get child chunks count (Qdrant API)
            child_results = VECTORSTORE.get_children(
                filter_dict={"profile": profile},
                include=[]
            )
            child_count = len(child_results['ids'])

            # Get parent chunks count (Qdrant API)
            parent_results = VECTORSTORE.get_parents(
                filter_dict={"profile": profile},
                include=[]
            )
            parent_count = len(parent_results['ids'])

            doc_count = len(docs_by_profile[profile])

            profile_stats.append({
                'profile': profile,
                'documents': doc_count,
                'parent_chunks': parent_count,
                'child_chunks': child_count,
                'total_chunks': parent_count + child_count
            })

        # Format as markdown table
        md = "### 📊 Statistiques par Profil\n\n"
        md += "| Profil | Documents | Parent Chunks | Child Chunks | Total |\n"
        md += "|--------|-----------|---------------|--------------|-------|\n"

        for stat in profile_stats:
            md += f"| **{stat['profile']}** | {stat['documents']} | {stat['parent_chunks']:,} | {stat['child_chunks']:,} | {stat['total_chunks']:,} |\n"

        return md
    except Exception as e:
        logger.error(f"Error getting profile stats: {e}")
        return f"Erreur: {str(e)}"


# ============================================================================
# Analytics Handler Functions
# ============================================================================

def analyze_chunk_distribution():
    """Analyser distribution tailles chunks avec visualisations

    Returns:
        Tuple (parent_html, child_html, parent_stats_md, child_stats_md)
    """
    global CHUNK_ANALYZER, VECTORSTORE

    if not VECTORSTORE or not CHUNK_ANALYZER:
        empty_msg = "<p>Analytics non initialisé</p>"
        return (empty_msg, empty_msg, "Analytics non disponible", "")

    try:
        logger.info("Démarrage analyse distribution chunks...")

        # Analyse statistique
        data = CHUNK_ANALYZER.analyze_chunk_sizes(VECTORSTORE)

        # Générer visualisations
        from src.analytics.visualizations import plot_chunk_size_histogram

        parent_html = plot_chunk_size_histogram(data, "parent")
        child_html = plot_chunk_size_histogram(data, "child")

        # Formatter stats en markdown
        parent_stats = f"""
### Parent Chunks

- **Total** : {data['parent']['count']:,}
- **Moyenne** : {data['parent']['mean']:.0f} caractères
- **Médiane** : {data['parent']['median']:.0f}
- **Écart-type** : {data['parent']['std']:.0f}
- **Min-Max** : {data['parent']['min']:,} - {data['parent']['max']:,}
- **P25-P75** : {data['parent']['percentiles'][25]:.0f} - {data['parent']['percentiles'][75]:.0f}
- **P95** : {data['parent']['percentiles'][95]:.0f}
- **P99** : {data['parent']['percentiles'][99]:.0f}
- **Outliers** : {len(data['parent']['outliers'])} chunks (> {data['parent']['outlier_threshold']:.0f} chars)
        """

        child_stats = f"""
### Child Chunks

- **Total** : {data['child']['count']:,}
- **Moyenne** : {data['child']['mean']:.0f} caractères
- **Médiane** : {data['child']['median']:.0f}
- **Écart-type** : {data['child']['std']:.0f}
- **Min-Max** : {data['child']['min']:,} - {data['child']['max']:,}
- **P25-P75** : {data['child']['percentiles'][25]:.0f} - {data['child']['percentiles'][75]:.0f}
- **P95** : {data['child']['percentiles'][95]:.0f}
- **P99** : {data['child']['percentiles'][99]:.0f}
        """

        logger.info("Analyse distribution terminée")
        return (parent_html, child_html, parent_stats, child_stats)

    except Exception as e:
        logger.error(f"Erreur analyse distribution: {e}", exc_info=True)
        error_msg = f"<p>Erreur: {str(e)}</p>"
        return (error_msg, error_msg, f"Erreur: {str(e)}", "")


def analyze_usage_patterns():
    """Analyser patterns utilisation chunks

    Returns:
        Tuple (metrics_md, top_chunks_html)
    """
    global USAGE_TRACKER, VECTORSTORE

    if not USAGE_TRACKER:
        return ("Usage tracker non initialisé", "<p>N/A</p>")

    try:
        logger.info("Démarrage analyse utilisation...")

        # Obtenir stats globales
        stats = USAGE_TRACKER.get_usage_stats()

        # Calculer coverage rate
        if VECTORSTORE:
            coverage_rate = USAGE_TRACKER.get_coverage_rate(VECTORSTORE)
            stats['coverage_rate'] = coverage_rate
            stats['never_used_chunks'] = int((1 - coverage_rate) * stats.get('unique_chunks_retrieved', 0))

        # Top chunks
        top_chunks = USAGE_TRACKER.get_top_chunks(k=20)

        # Formatter métriques
        metrics_md = f"""
## 📊 Métriques Utilisation Globales

- **Total requêtes** : {stats['total_queries']:,}
- **Chunks uniques récupérés** : {stats['unique_chunks_retrieved']:,}
- **Taux coverage** : {stats['coverage_rate']*100:.1f}%
- **Moyenne chunks/requête** : {stats['avg_chunks_per_query']:.1f}
- **Total retrievals** : {stats['total_retrievals']:,}
        """

        # Générer table top chunks
        if top_chunks:
            from src.analytics.visualizations import plot_usage_heatmap
            top_chunks_html = plot_usage_heatmap(top_chunks, max_chunks=20)
        else:
            top_chunks_html = "<p>Aucune donnée d'utilisation disponible</p>"

        logger.info("Analyse utilisation terminée")
        return (metrics_md, top_chunks_html)

    except Exception as e:
        logger.error(f"Erreur analyse utilisation: {e}", exc_info=True)
        return (f"Erreur: {str(e)}", f"<p>Erreur: {str(e)}</p>")


def analyze_similarity_distribution():
    """Analyser distribution scores similarité

    Returns:
        Tuple (score_histogram_html, score_stats_md)
    """
    global VECTORSPACE_ANALYZER, VECTORSTORE, EMBEDDING_MANAGER

    if not VECTORSPACE_ANALYZER or not VECTORSTORE or not EMBEDDING_MANAGER:
        return ("<p>Composants non initialisés</p>", "N/A")

    try:
        logger.info("Démarrage analyse similarité (sample_size=100)...")

        # Analyse avec sampling
        sim_data = VECTORSPACE_ANALYZER.analyze_similarity_distribution(
            VECTORSTORE,
            EMBEDDING_MANAGER,
            sample_size=100
        )

        # Générer visualization
        from src.analytics.visualizations import plot_score_distribution
        score_histogram_html = plot_score_distribution(sim_data)

        # Formatter stats
        score_stats_md = f"""
## 📈 Distribution Scores Similarité

- **Sample size** : {sim_data['sample_size']} queries
- **Total scores** : {sim_data['total_scores']:,}
- **Score moyen** : {sim_data['mean_score']:.3f}
- **Score médian** : {sim_data['median_score']:.3f}
- **Écart-type** : {sim_data['std_score']:.3f}
- **Low-quality count** (< 0.5) : {sim_data['low_quality_count']:,} ({sim_data['low_quality_rate']*100:.1f}%)
        """

        logger.info("Analyse similarité terminée")
        return (score_histogram_html, score_stats_md)

    except Exception as e:
        logger.error(f"Erreur analyse similarité: {e}", exc_info=True)
        return (f"<p>Erreur: {str(e)}</p>", f"Erreur: {str(e)}")


def export_analytics_data(export_format: str, data_types: List[str]):
    """Exporter données analytics

    Args:
        export_format: "CSV", "JSON", ou "Excel"
        data_types: Liste types données à exporter

    Returns:
        Path vers fichier exporté ou None si erreur
    """
    global CHUNK_ANALYZER, USAGE_TRACKER, VECTORSTORE

    if not data_types:
        logger.warning("Aucun type de données sélectionné pour export")
        return None

    try:
        import pandas as pd
        from datetime import datetime
        import sqlite3

        logger.info(f"Démarrage export {export_format} : {data_types}")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        export_dir = config.PROJECT_ROOT / "data" / "analytics" / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)

        data_frames = {}

        # Export Chunks Stats
        if "Chunks Stats" in data_types and CHUNK_ANALYZER and VECTORSTORE:
            chunk_data = CHUNK_ANALYZER.analyze_chunk_sizes(VECTORSTORE)

            # Convertir en DataFrame
            parent_df = pd.DataFrame([{
                'type': 'parent',
                'count': chunk_data['parent']['count'],
                'mean': chunk_data['parent']['mean'],
                'median': chunk_data['parent']['median'],
                'std': chunk_data['parent']['std'],
                'min': chunk_data['parent']['min'],
                'max': chunk_data['parent']['max'],
                'p25': chunk_data['parent']['percentiles'][25],
                'p50': chunk_data['parent']['percentiles'][50],
                'p75': chunk_data['parent']['percentiles'][75],
                'p95': chunk_data['parent']['percentiles'][95],
                'outliers_count': len(chunk_data['parent']['outliers'])
            }])

            child_df = pd.DataFrame([{
                'type': 'child',
                'count': chunk_data['child']['count'],
                'mean': chunk_data['child']['mean'],
                'median': chunk_data['child']['median'],
                'std': chunk_data['child']['std'],
                'min': chunk_data['child']['min'],
                'max': chunk_data['child']['max'],
                'p25': chunk_data['child']['percentiles'][25],
                'p50': chunk_data['child']['percentiles'][50],
                'p75': chunk_data['child']['percentiles'][75],
                'p95': chunk_data['child']['percentiles'][95],
                'outliers_count': len(chunk_data['child']['outliers'])
            }])

            data_frames['chunks_stats'] = pd.concat([parent_df, child_df], ignore_index=True)

        # Export Usage Metrics
        if "Usage Metrics" in data_types and USAGE_TRACKER:
            usage_stats = USAGE_TRACKER.get_usage_stats()
            data_frames['usage_metrics'] = pd.DataFrame([usage_stats])

        # Export Retrieval History
        if "Retrieval History" in data_types and USAGE_TRACKER:
            conn = sqlite3.connect(USAGE_TRACKER.db_path)
            data_frames['retrieval_history'] = pd.read_sql("SELECT * FROM retrievals ORDER BY timestamp DESC LIMIT 1000", conn)
            data_frames['chunk_usage'] = pd.read_sql("SELECT * FROM chunk_usage ORDER BY retrieval_count DESC LIMIT 500", conn)
            conn.close()

        if not data_frames:
            logger.warning("Aucune donnée à exporter")
            return None

        # Export selon format
        if export_format == "CSV":
            filepath = export_dir / f"analytics_{timestamp}.csv"
            # Concaténer tous les DataFrames avec séparateurs
            combined = pd.concat(data_frames.values(), keys=data_frames.keys())
            combined.to_csv(filepath, index=True)

        elif export_format == "JSON":
            filepath = export_dir / f"analytics_{timestamp}.json"
            combined = {k: v.to_dict(orient='records') for k, v in data_frames.items()}
            import json
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(combined, f, indent=2, ensure_ascii=False)

        elif export_format == "Excel":
            filepath = export_dir / f"analytics_{timestamp}.xlsx"
            with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
                for sheet_name, df in data_frames.items():
                    df.to_excel(writer, sheet_name=sheet_name, index=False)

        else:
            logger.error(f"Format export inconnu: {export_format}")
            return None

        logger.info(f"Export terminé : {filepath}")
        return str(filepath)

    except Exception as e:
        logger.error(f"Erreur export analytics: {e}", exc_info=True)
        return None


def migrate_documents_to_profile(source_profile: str, target_profile: str, doc_ids: str = "") -> Generator[str, None, None]:
    """Migrate documents from source to target profile

    Args:
        source_profile: Source profile name
        target_profile: Target profile name
        doc_ids: Comma-separated doc_ids (empty = migrate all)

    Yields:
        Status messages
    """
    global VECTORSTORE, DOCSTORE

    if not VECTORSTORE or not DOCSTORE:
        yield "❌ Composants non initialisés"
        return

    try:
        yield f"🔄 Début migration: {source_profile} → {target_profile}"

        # Import migration script functions
        sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
        from migrate_profile import migrate_chunks, migrate_docstore_documents

        # Parse doc_ids filter
        doc_ids_filter = None
        if doc_ids.strip():
            doc_ids_filter = [doc_id.strip() for doc_id in doc_ids.split(',')]
            yield f"📋 Filtrage par {len(doc_ids_filter)} doc_ids"

        # Migrate parent chunks
        yield "⏳ Migration des parent chunks..."
        parent_count = migrate_chunks(
            vectorstore=VECTORSTORE,
            source_profile=source_profile,
            target_profile=target_profile,
            collection_type="parent",
            doc_ids_filter=doc_ids_filter,
            dry_run=False
        )
        yield f"✅ {parent_count:,} parent chunks migrés"

        # Migrate child chunks
        yield "⏳ Migration des child chunks..."
        child_count = migrate_chunks(
            vectorstore=VECTORSTORE,
            source_profile=source_profile,
            target_profile=target_profile,
            collection_type="child",
            doc_ids_filter=doc_ids_filter,
            dry_run=False
        )
        yield f"✅ {child_count:,} child chunks migrés"

        # Migrate DocStore
        yield "⏳ Migration du DocStore..."
        docstore_count = migrate_docstore_documents(
            docstore=DOCSTORE,
            source_profile=source_profile,
            target_profile=target_profile,
            doc_ids_filter=doc_ids_filter,
            dry_run=False
        )
        yield f"✅ {docstore_count} documents DocStore migrés"

        yield f"\n🎉 Migration terminée: {parent_count + child_count:,} chunks + {docstore_count} documents"

    except Exception as e:
        logger.error(f"Migration error: {e}", exc_info=True)
        yield f"❌ Erreur: {str(e)}"


def delete_documents_from_profile(profile: str, doc_ids: str) -> Generator[str, None, None]:
    """Delete specific documents from a profile

    Args:
        profile: Profile name
        doc_ids: Comma-separated doc_ids to delete

    Yields:
        Status messages
    """
    global VECTORSTORE, DOCSTORE

    if not VECTORSTORE or not DOCSTORE:
        yield "❌ Composants non initialisés"
        return

    if not doc_ids.strip():
        yield "❌ Aucun doc_id spécifié"
        return

    try:
        doc_ids_list = [doc_id.strip() for doc_id in doc_ids.split(',')]
        yield f"🗑️ Suppression de {len(doc_ids_list)} documents du profil '{profile}'..."

        deleted_parents = 0
        deleted_children = 0
        deleted_docstore = 0

        # Delete parent chunks (Qdrant API)
        for doc_id in doc_ids_list:
            parent_results = VECTORSTORE.get_parents(
                filter_dict={"profile": profile, "doc_id": doc_id},
                include=[]
            )
            if parent_results['ids']:
                VECTORSTORE.delete_parents(ids=parent_results['ids'])
                deleted_parents += len(parent_results['ids'])

        yield f"✅ {deleted_parents} parent chunks supprimés"

        # Delete child chunks (Qdrant API)
        for doc_id in doc_ids_list:
            child_results = VECTORSTORE.get_children(
                filter_dict={"profile": profile, "doc_id": doc_id},
                include=[]
            )
            if child_results['ids']:
                VECTORSTORE.delete_children(ids=child_results['ids'])
                deleted_children += len(child_results['ids'])

        yield f"✅ {deleted_children} child chunks supprimés"

        # Delete from DocStore
        for doc_id in doc_ids_list:
            try:
                DOCSTORE.delete_document(doc_id)
                deleted_docstore += 1
            except Exception as e:
                logger.warning(f"Could not delete {doc_id} from DocStore: {e}")

        yield f"✅ {deleted_docstore} documents supprimés du DocStore"
        yield f"\n🎉 Suppression terminée: {deleted_parents + deleted_children} chunks + {deleted_docstore} documents"

    except Exception as e:
        logger.error(f"Delete error: {e}", exc_info=True)
        yield f"❌ Erreur: {str(e)}"


def create_new_profile(profile_name: str) -> str:
    """Add a new profile to the configuration

    Args:
        profile_name: Name of new profile

    Returns:
        Status message
    """
    if not profile_name or not profile_name.strip():
        return "❌ Nom de profil vide"

    profile_name = profile_name.strip().lower().replace(" ", "_")

    # Check if already exists
    if profile_name in config.AVAILABLE_PROFILES:
        return f"⚠️ Le profil '{profile_name}' existe déjà"

    # Add to config (in-memory only, not persistent)
    config.AVAILABLE_PROFILES.append(profile_name)

    return f"✅ Profil '{profile_name}' créé (session courante uniquement)"


def delete_profile(profile_name: str) -> str:
    """Remove a profile from configuration

    Args:
        profile_name: Name of profile to delete

    Returns:
        Status message
    """
    if profile_name not in config.AVAILABLE_PROFILES:
        return f"❌ Le profil '{profile_name}' n'existe pas"

    if profile_name == "generic":
        return "❌ Impossible de supprimer le profil 'generic'"

    # Remove from config (in-memory only)
    config.AVAILABLE_PROFILES.remove(profile_name)

    return f"✅ Profil '{profile_name}' supprimé de la configuration (documents conservés)"


# ============================================================================
# Gradio UI Creation
# ============================================================================

def create_app() -> gr.Blocks:
    """Create Gradio Blocks app with 5 tabs

    Tabs:
    1. Chat Interactif - Quick/Deep Q&A
    2. Rapports Production - Astrology reports
    3. Ingestion Corpus - Document ingestion
    4. Admin & Statistiques - System monitoring
    5. Gestion Documentaire - Profile & document management (NEW)

    Returns:
        Gradio Blocks application
    """
    with gr.Blocks(
        title="LangRag - Hierarchical RAG System"
    ) as app:

        # Header with permanent system monitoring
        gr.Markdown("# 🌟 LangRag - Système RAG Hiérarchique")

        # System monitor (auto-refresh every 2 seconds)
        system_monitor = gr.HTML(
            value=format_system_monitor(),
            label="",
            every=2  # Auto-refresh
        )

        # Tabs
        with gr.Tabs():

            # ================================================================
            # TAB 1: Chat & Interactive
            # ================================================================
            with gr.Tab("💬 Chat Interactif"):
                gr.Markdown("### Mode Rapide: Questions ciblées | Mode Profond: Analyses complètes")

                with gr.Row():
                    with gr.Column(scale=3):
                        chat_interface = gr.Chatbot(
                            label="Conversation",
                            height=400
                        )
                        chat_input = gr.Textbox(
                            label="Votre question",
                            placeholder="Ex: Qu'est-ce que le Soleil en Bélier?",
                            lines=2
                        )

                    with gr.Column(scale=1):
                        chat_profile = gr.Dropdown(
                            choices=get_available_profiles(),
                            value="astrology",
                            label="Profil"
                        )
                        chat_mode = gr.Radio(
                            choices=["Quick", "Quick+Intent", "Deep"],
                            value="Quick",
                            label="Mode"
                        )
                        chat_submit = gr.Button("Envoyer", variant="primary")

                # Chat handler
                def chat_wrapper(message, history, profile, mode):
                    if not message or message.strip() == "":
                        return history, ""

                    response = handle_chat(message, history, profile, mode)

                    # Gradio 5+ expects list of dictionaries with 'role' and 'content'
                    if history is None:
                        history = []

                    history.append({"role": "user", "content": message})
                    history.append({"role": "assistant", "content": response})

                    return history, ""

                chat_submit.click(
                    chat_wrapper,
                    inputs=[chat_input, chat_interface, chat_profile, chat_mode],
                    outputs=[chat_interface, chat_input]
                )

                # Also handle Enter key
                chat_input.submit(
                    chat_wrapper,
                    inputs=[chat_input, chat_interface, chat_profile, chat_mode],
                    outputs=[chat_interface, chat_input]
                )

            # ================================================================
            # TAB 2: Production Reports
            # ================================================================
            with gr.Tab("📄 Rapports Production"):
                gr.Markdown("### Génération rapports astrologiques complets (12 sections)")

                with gr.Row():
                    with gr.Column():
                        report_profile = gr.Dropdown(
                            choices=["astrology"],
                            value="astrology",
                            label="Profil"
                        )
                        report_birth_data = gr.Textbox(
                            label="Données Naissance (JSON)",
                            placeholder='{"date": "1990-01-15", "time": "14:30", "location": "Paris"}',
                            lines=3
                        )
                        report_question = gr.Textbox(
                            label="Question d'analyse",
                            placeholder="Analyse thème natal complet",
                            lines=2
                        )
                        report_button = gr.Button("Générer Rapport", variant="primary")

                    with gr.Column():
                        report_output = gr.Textbox(
                            label="Rapport (streaming)",
                            lines=20,
                            max_lines=30
                        )

                # Report handler
                report_button.click(
                    generate_report,
                    inputs=[report_profile, report_birth_data, report_question],
                    outputs=report_output
                )

            # ================================================================
            # TAB 2b: Epic Biography Generator
            # ================================================================
            with gr.Tab("📜 Epic Biography"):
                gr.Markdown("### Générateur d'Épopée Biographique (style Bible/Iliade)")
                gr.Markdown("*Transforme une biographie en épopée 50k tokens avec PDF parchemin*")

                with gr.Row():
                    with gr.Column(scale=1):
                        epic_input_type = gr.Radio(
                            choices=["Coller le texte", "Chemin fichier"],
                            value="Coller le texte",
                            label="Source de la biographie"
                        )
                        epic_bio_text = gr.Textbox(
                            label="Biographie (coller ici)",
                            placeholder="Emmanuel Macron, né le 21 décembre 1977 à Amiens...",
                            lines=10,
                            visible=True
                        )
                        epic_file_path = gr.Textbox(
                            label="Chemin du fichier",
                            placeholder="F:/data/bio_macron.txt",
                            lines=1,
                            visible=False
                        )
                        epic_name_override = gr.Textbox(
                            label="Nom du héros (optionnel, sinon extrait auto)",
                            placeholder="Emmanuel Macron",
                            lines=1
                        )
                        epic_generate_btn = gr.Button("🚀 Générer l'Épopée", variant="primary")

                        # Toggle visibility based on input type
                        def toggle_input_type(choice):
                            if choice == "Coller le texte":
                                return gr.update(visible=True), gr.update(visible=False)
                            else:
                                return gr.update(visible=False), gr.update(visible=True)

                        epic_input_type.change(
                            toggle_input_type,
                            inputs=[epic_input_type],
                            outputs=[epic_bio_text, epic_file_path]
                        )

                    with gr.Column(scale=1):
                        epic_log_output = gr.Textbox(
                            label="Log de génération (streaming)",
                            lines=18,
                            max_lines=25
                        )
                        epic_pdf_link = gr.File(
                            label="PDF Généré",
                            visible=True
                        )

                # Epic biography generation function
                def run_epic_biography(input_type, bio_text, file_path, name_override):
                    """Génère une épopée depuis une biographie."""
                    import time
                    import re
                    from pathlib import Path

                    accumulated = []

                    def log(msg):
                        accumulated.append(msg)
                        return "\n".join(accumulated)

                    yield log("🚀 Démarrage génération épopée..."), None

                    # Lire la biographie
                    if input_type == "Chemin fichier":
                        fp = Path(file_path)
                        if not fp.exists():
                            yield log(f"❌ Fichier non trouvé: {file_path}"), None
                            return
                        try:
                            bio_content = fp.read_text(encoding='utf-8')
                        except:
                            bio_content = fp.read_text(encoding='latin-1')
                        yield log(f"📄 Fichier lu: {len(bio_content)} caractères"), None
                    else:
                        bio_content = bio_text
                        if not bio_content or len(bio_content) < 50:
                            yield log("❌ Biographie trop courte (min 50 caractères)"), None
                            return
                        yield log(f"📝 Texte reçu: {len(bio_content)} caractères"), None

                    # Extraire le nom si non fourni
                    epic_name = name_override.strip() if name_override else None
                    if not epic_name:
                        yield log("🔍 Extraction du nom depuis la biographie..."), None
                        # Regex pour trouver le nom
                        match = re.search(r'\*\*([A-Z][a-zéèêëàâäùûüôöîïç]+ [A-Z][a-zéèêëàâäùûüôöîïç]+)\*\*', bio_content)
                        if match:
                            epic_name = match.group(1)
                        else:
                            match = re.search(r'([A-Z][a-zéèêëàâäùûüôöîïç]+ [A-Z][a-zéèêëàâäùûüôöîïç]+),? n[ée]', bio_content)
                            if match:
                                epic_name = match.group(1)
                            else:
                                epic_name = "Héros Inconnu"
                        yield log(f"👤 Nom extrait: {epic_name}"), None

                    yield log(f"\n🏛️ Héros de l'épopée: {epic_name}"), None
                    yield log("📚 Création du graphe EpicBiography..."), None

                    try:
                        # Créer le graphe
                        graph = create_epic_biography_graph(
                            retriever=RETRIEVER,
                            llm_client=LLM_CLIENT
                        )
                        yield log("✓ Graphe initialisé"), None

                        yield log("\n⚙️ Génération en cours (peut prendre plusieurs minutes)..."), None
                        yield log("  → Récupération corpus épique (Bible, Iliade...)"), None
                        yield log("  → Extraction faits biographiques"), None
                        yield log("  → Mapping vers 7 actes épiques"), None
                        yield log("  → Génération du draft"), None
                        yield log("  → Validation cohérence"), None
                        yield log("  → Enrichissement mythologique"), None
                        yield log("  → Formatage poétique"), None
                        yield log("  → Génération PDF"), None

                        start = time.time()
                        result = graph.query(bio_raw=bio_content, epic_name=epic_name)
                        elapsed = time.time() - start

                        yield log(f"\n✅ Génération terminée en {elapsed:.1f}s"), None

                        stats = result.get("stats", {})
                        yield log(f"\n📊 Statistiques:"), None
                        yield log(f"  - Mots générés: {stats.get('words', 'N/A')}"), None
                        yield log(f"  - Itérations cohérence: {stats.get('iterations', 'N/A')}"), None
                        yield log(f"  - Cohérence validée: {stats.get('coherence_passed', 'N/A')}"), None

                        pdf_path = result.get("pdf_path")
                        if pdf_path and Path(pdf_path).exists():
                            yield log(f"\n📄 PDF généré: {pdf_path}"), pdf_path
                        else:
                            yield log("\n⚠️ PDF non généré (vérifier installation LaTeX)"), None

                            # Sauvegarder le texte quand même
                            output_dir = Path(config.PDF_OUTPUT_DIR)
                            output_dir.mkdir(parents=True, exist_ok=True)
                            txt_path = output_dir / f"epopee_{epic_name.replace(' ', '_')}_{int(time.time())}.txt"
                            txt_path.write_text(result.get("epic", ""), encoding='utf-8')
                            yield log(f"📝 Texte sauvegardé: {txt_path}"), None

                    except Exception as e:
                        logger.error(f"Epic biography error: {e}", exc_info=True)
                        yield log(f"\n❌ Erreur: {str(e)}"), None

                epic_generate_btn.click(
                    run_epic_biography,
                    inputs=[epic_input_type, epic_bio_text, epic_file_path, epic_name_override],
                    outputs=[epic_log_output, epic_pdf_link]
                )

            # ================================================================
            # TAB 3: Knowledge Base Ingestion
            # ================================================================
            with gr.Tab("📚 Ingestion Corpus"):
                gr.Markdown("### Ingestion hiérarchique (Parent + Child chunks)")

                with gr.Row():
                    with gr.Column():
                        ingest_directory = gr.Textbox(
                            label="Répertoire Documents",
                            placeholder="/mnt/d/Resultats/corpus_chamanique",
                            lines=1
                        )
                        ingest_profile = gr.Dropdown(
                            choices=get_available_profiles(),
                            value="generic",
                            label="Profil"
                        )
                        ingest_reset = gr.Checkbox(
                            label="Reset Database (DANGER: Supprime tout)",
                            value=False
                        )
                        ingest_skip_duplicates = gr.Checkbox(
                            label="Skip Duplicates (Évite ré-ingestion des mêmes fichiers)",
                            value=True
                        )
                        ingest_button = gr.Button("Lancer Ingestion", variant="primary")

                    with gr.Column():
                        ingest_output = gr.Textbox(
                            label="Statut Ingestion (streaming)",
                            lines=20,
                            max_lines=25
                        )

                # Ingestion handler with streaming wrapper
                def run_ingestion_wrapper(directory, profile, reset, skip_dups):
                    """Wrapper to accumulate streaming output for Gradio Textbox"""
                    accumulated = []
                    for message in run_ingestion(directory, profile, reset, skip_dups):
                        accumulated.append(message)
                        # Yield accumulated text with newlines
                        yield "\n".join(accumulated)

                ingest_button.click(
                    run_ingestion_wrapper,
                    inputs=[ingest_directory, ingest_profile, ingest_reset, ingest_skip_duplicates],
                    outputs=ingest_output
                )

            # ================================================================
            # TAB 4: Admin & Stats
            # ================================================================
            with gr.Tab("⚙️ Admin & Statistiques"):
                gr.Markdown("### Monitoring Système & Configuration")

                with gr.Tabs():
                    # Sub-tab: Monitoring
                    with gr.Tab("📊 Monitoring"):
                        with gr.Row():
                            with gr.Column():
                                gr.Markdown("#### Statistiques Base de Données")
                                stats_display = gr.Markdown(value="*Cliquez sur Rafraîchir pour charger les stats*")
                                stats_refresh = gr.Button("Rafraîchir Stats")

                                stats_refresh.click(
                                    lambda: format_db_stats(),
                                    outputs=stats_display
                                )

                            with gr.Column():
                                gr.Markdown("#### Configuration Système")
                                thread_config = get_thread_config()
                                sys_stats = get_system_stats()

                                # GPU info
                                if sys_stats["gpu_available"]:
                                    gpu_info = f"**GPU:** {sys_stats['gpu_name']}\n**VRAM Total:** {sys_stats['gpu_memory_total']} MB"
                                else:
                                    gpu_info = "**GPU:** Non disponible"

                                gr.Markdown(f"""
**CPU Threads:** {thread_config['num_threads']}
**OMP_NUM_THREADS:** {thread_config['omp_threads']}
**MKL_NUM_THREADS:** {thread_config['mkl_threads']}

{gpu_info}

**Embedding Model:** multilingual-e5-large
**Dimensions:** 1024
**Distance Metric:** cosine
                                """)

                    # Sub-tab: Performance Settings
                    with gr.Tab("⚡ Performance"):
                        gr.Markdown("#### Paramètres de Latence (modifiables à chaud)")
                        gr.Markdown("*Ces paramètres affectent la vitesse de réponse vs qualité*")

                        with gr.Row():
                            with gr.Column():
                                gr.Markdown("##### OptimizedRAG Pipeline")

                                perf_reranker_top_k = gr.Slider(
                                    minimum=3,
                                    maximum=20,
                                    value=config.RERANKER_TOP_K,
                                    step=1,
                                    label="Reranker Top-K",
                                    info="Moins = plus rapide (5-10 recommandé)"
                                )

                                perf_multi_query_variants = gr.Slider(
                                    minimum=1,
                                    maximum=5,
                                    value=config.MULTI_QUERY_VARIANTS,
                                    step=1,
                                    label="Multi-Query Variants",
                                    info="Moins = plus rapide (2-3 recommandé)"
                                )

                                perf_hybrid_alpha = gr.Slider(
                                    minimum=0.0,
                                    maximum=1.0,
                                    value=config.HYBRID_ALPHA,
                                    step=0.1,
                                    label="Hybrid Alpha (Vector vs BM25)",
                                    info="0.7 = 70% vector, 30% BM25"
                                )

                            with gr.Column():
                                gr.Markdown("##### Context Budget")

                                perf_retrieval_mode = gr.Dropdown(
                                    choices=["CHILD_ONLY", "PARENT_CONTEXT", "FULL_DOCUMENT"],
                                    value=config.SOVEREIGN_RETRIEVAL_MODE,
                                    label="Retrieval Mode",
                                    info="PARENT_CONTEXT = meilleur contexte"
                                )

                                perf_max_context_ratio = gr.Slider(
                                    minimum=0.3,
                                    maximum=0.9,
                                    value=config.MAX_CONTEXT_RATIO,
                                    step=0.05,
                                    label="Max Context Ratio",
                                    info="% du context window utilisable"
                                )

                                perf_use_optimized_rag = gr.Checkbox(
                                    value=config.USE_OPTIMIZED_RAG,
                                    label="Utiliser OptimizedRAG Pipeline",
                                    info="Intent Router + Multi-Query + Reranker"
                                )

                                gr.Markdown("##### Langue des Réponses")

                                perf_language = gr.Dropdown(
                                    choices=[
                                        ("Français", "fr"),
                                        ("English", "en"),
                                        ("Español", "es"),
                                        ("Deutsch", "de"),
                                        ("Italiano", "it")
                                    ],
                                    value=config.RESPONSE_LANGUAGE,
                                    label="Langue",
                                    info="Langue des réponses du LLM"
                                )

                        perf_apply_btn = gr.Button("✅ Appliquer les changements", variant="primary")
                        perf_status = gr.Textbox(label="Statut", lines=2)

                        def apply_performance_settings(
                            reranker_k, multi_query_n, hybrid_alpha,
                            retrieval_mode, max_context, use_optimized, language
                        ):
                            """Apply performance settings dynamically"""
                            try:
                                # Update config object
                                config.RERANKER_TOP_K = int(reranker_k)
                                config.MULTI_QUERY_VARIANTS = int(multi_query_n)
                                config.HYBRID_ALPHA = float(hybrid_alpha)
                                config.SOVEREIGN_RETRIEVAL_MODE = retrieval_mode
                                config.MAX_CONTEXT_RATIO = float(max_context)
                                config.USE_OPTIMIZED_RAG = use_optimized
                                config.RESPONSE_LANGUAGE = language

                                # Update retriever mode if changed
                                if RETRIEVER:
                                    from src.core.retriever_manager import RetrievalMode
                                    mode_map = {
                                        "CHILD_ONLY": RetrievalMode.CHILD_ONLY,
                                        "PARENT_CONTEXT": RetrievalMode.PARENT_CONTEXT,
                                        "FULL_DOCUMENT": RetrievalMode.FULL_DOCUMENT
                                    }
                                    RETRIEVER.mode = mode_map.get(retrieval_mode, RetrievalMode.PARENT_CONTEXT)

                                lang_names = {"fr": "Français", "en": "English", "es": "Español", "de": "Deutsch", "it": "Italiano"}
                                return f"""✅ Configuration mise à jour:
- Reranker Top-K: {reranker_k}
- Multi-Query Variants: {multi_query_n}
- Hybrid Alpha: {hybrid_alpha}
- Retrieval Mode: {retrieval_mode}
- Max Context Ratio: {max_context}
- OptimizedRAG: {'Activé' if use_optimized else 'Désactivé'}
- Langue: {lang_names.get(language, language)}"""
                            except Exception as e:
                                return f"❌ Erreur: {str(e)}"

                        perf_apply_btn.click(
                            apply_performance_settings,
                            inputs=[
                                perf_reranker_top_k, perf_multi_query_variants, perf_hybrid_alpha,
                                perf_retrieval_mode, perf_max_context_ratio, perf_use_optimized_rag,
                                perf_language
                            ],
                            outputs=perf_status
                        )

            # ================================================================
            # TAB 5: Document Management
            # ================================================================
            with gr.Tab("🗂️ Gestion Documentaire"):
                gr.Markdown("### Gestion des Profils & Documents")

                with gr.Tabs():
                    # Sub-tab 1: Profile Management
                    with gr.Tab("📋 Profils"):
                        gr.Markdown("#### Gérer les Profils")

                        with gr.Row():
                            with gr.Column():
                                gr.Markdown("**Créer un Profil**")
                                new_profile_name = gr.Textbox(
                                    label="Nom du nouveau profil",
                                    placeholder="ex: medical",
                                    lines=1
                                )
                                create_profile_btn = gr.Button("Créer Profil", variant="primary")
                                create_profile_status = gr.Textbox(label="Statut", lines=1)

                                create_profile_btn.click(
                                    create_new_profile,
                                    inputs=new_profile_name,
                                    outputs=create_profile_status
                                )

                            with gr.Column():
                                gr.Markdown("**Supprimer un Profil**")
                                delete_profile_name = gr.Dropdown(
                                    choices=get_available_profiles(),
                                    label="Profil à supprimer",
                                    value="generic"
                                )
                                delete_profile_btn = gr.Button("Supprimer Profil", variant="stop")
                                delete_profile_status = gr.Textbox(label="Statut", lines=1)

                                delete_profile_btn.click(
                                    delete_profile,
                                    inputs=delete_profile_name,
                                    outputs=delete_profile_status
                                )

                        gr.Markdown("---")

                        # Profile Statistics
                        profile_stats_display = gr.Markdown(value="*Cliquez sur Rafraîchir pour charger les statistiques*")
                        refresh_profile_stats_btn = gr.Button("🔄 Rafraîchir Statistiques")

                        refresh_profile_stats_btn.click(
                            lambda: get_profile_statistics(),
                            outputs=profile_stats_display
                        )

                    # Sub-tab 2: Document Browser
                    with gr.Tab("📄 Documents"):
                        gr.Markdown("#### Explorer les Documents")

                        with gr.Row():
                            profile_filter = gr.Dropdown(
                                choices=["Tous"] + get_available_profiles(),
                                value="Tous",
                                label="Filtrer par Profil"
                            )
                            refresh_docs_btn = gr.Button("🔄 Rafraîchir Liste")

                        documents_table = gr.HTML(value="<p><em>Cliquez sur Rafraîchir pour charger la liste des documents</em></p>")

                        def refresh_documents(profile):
                            return format_documents_table(profile)

                        refresh_docs_btn.click(
                            refresh_documents,
                            inputs=profile_filter,
                            outputs=documents_table
                        )

                        profile_filter.change(
                            refresh_documents,
                            inputs=profile_filter,
                            outputs=documents_table
                        )

                    # Sub-tab 3: Profile Migration
                    with gr.Tab("🔄 Migration"):
                        gr.Markdown("#### Migrer Documents entre Profils")
                        gr.Markdown("⚠️ **Attention**: Cette opération modifie les métadonnées des chunks (sans recalcul d'embeddings)")

                        with gr.Row():
                            with gr.Column(scale=1):
                                migrate_source_profile = gr.Dropdown(
                                    choices=get_available_profiles(),
                                    value="generic",
                                    label="Profil Source"
                                )
                                migrate_target_profile = gr.Dropdown(
                                    choices=get_available_profiles(),
                                    value="astrology",
                                    label="Profil Cible"
                                )

                            with gr.Column(scale=1):
                                migrate_output = gr.Textbox(
                                    label="Statut Migration",
                                    lines=8,
                                    max_lines=12
                                )

                        gr.Markdown("##### 📁 Sélectionner les documents à migrer")
                        with gr.Row():
                            refresh_docs_migration_btn = gr.Button("🔄 Rafraîchir liste", size="sm")
                            select_all_btn = gr.Button("☑️ Tout sélectionner", size="sm")
                            deselect_all_btn = gr.Button("☐ Tout désélectionner", size="sm")

                        migrate_doc_checkboxes = gr.CheckboxGroup(
                            choices=get_migration_document_choices("generic"),
                            value=[],
                            label="Documents disponibles",
                            info="Cochez les documents à migrer (vide = tous les documents)",
                            elem_classes=["migration-checkboxes"]
                        )

                        migrate_btn = gr.Button("🚀 Lancer Migration", variant="primary", size="lg")

                        def refresh_migration_docs(profile):
                            """Refresh document list when source profile changes"""
                            choices = get_migration_document_choices(profile)
                            return gr.CheckboxGroup(choices=choices, value=[])

                        def select_all_docs(profile):
                            """Select all documents"""
                            choices = get_migration_document_choices(profile)
                            all_values = [c[1] for c in choices]  # Get all doc_ids
                            return all_values

                        def deselect_all_docs():
                            """Deselect all documents"""
                            return []

                        def run_migration_wrapper(source, target, selected_docs):
                            """Wrapper to accumulate streaming output"""
                            # Convert selected doc_ids list to comma-separated string
                            doc_ids_str = ",".join(selected_docs) if selected_docs else ""
                            accumulated = []
                            for message in migrate_documents_to_profile(source, target, doc_ids_str):
                                accumulated.append(message)
                                yield "\n".join(accumulated)

                        # Event handlers
                        migrate_source_profile.change(
                            refresh_migration_docs,
                            inputs=migrate_source_profile,
                            outputs=migrate_doc_checkboxes
                        )

                        refresh_docs_migration_btn.click(
                            refresh_migration_docs,
                            inputs=migrate_source_profile,
                            outputs=migrate_doc_checkboxes
                        )

                        select_all_btn.click(
                            select_all_docs,
                            inputs=migrate_source_profile,
                            outputs=migrate_doc_checkboxes
                        )

                        deselect_all_btn.click(
                            deselect_all_docs,
                            outputs=migrate_doc_checkboxes
                        )

                        migrate_btn.click(
                            run_migration_wrapper,
                            inputs=[migrate_source_profile, migrate_target_profile, migrate_doc_checkboxes],
                            outputs=migrate_output
                        )

                    # Sub-tab 4: Document Deletion
                    with gr.Tab("🗑️ Suppression"):
                        gr.Markdown("#### Supprimer Documents")
                        gr.Markdown("⚠️ **Danger**: Cette opération supprime définitivement les documents (chunks + DocStore)")

                        with gr.Row():
                            with gr.Column():
                                delete_profile_select = gr.Dropdown(
                                    choices=get_available_profiles(),
                                    value="generic",
                                    label="Profil"
                                )
                                delete_doc_ids = gr.Textbox(
                                    label="Doc IDs à supprimer (obligatoire)",
                                    placeholder="doc_001,doc_002,doc_003",
                                    lines=3
                                )
                                delete_docs_btn = gr.Button("🗑️ Supprimer Documents", variant="stop", size="lg")

                            with gr.Column():
                                delete_output = gr.Textbox(
                                    label="Statut Suppression (streaming)",
                                    lines=15,
                                    max_lines=20
                                )

                        def run_deletion_wrapper(profile, doc_ids):
                            """Wrapper to accumulate streaming output"""
                            accumulated = []
                            for message in delete_documents_from_profile(profile, doc_ids):
                                accumulated.append(message)
                                yield "\n".join(accumulated)

                        delete_docs_btn.click(
                            run_deletion_wrapper,
                            inputs=[delete_profile_select, delete_doc_ids],
                            outputs=delete_output
                        )

                    # Sub-tab 5: Advanced Statistics
                    with gr.Tab("📊 Statistiques Avancées"):
                        gr.Markdown("""
                        ## 🔬 Laboratoire d'Analyse RAG

                        Dashboard complet pour analyse approfondie du système RAG :
                        - Distribution statistique des tailles de chunks
                        - Tracking de l'utilisation des chunks dans les prompts
                        - Analyse des scores de similarité
                        - Export des données pour recherche externe
                        """)

                        with gr.Tabs():
                            # Sub-sub-tab 1: Distribution Chunks
                            with gr.Tab("Distribution Tailles"):
                                gr.Markdown("### Analyse Statistique Distribution Tailles Chunks")

                                stats_refresh_btn = gr.Button("🔄 Analyser Distribution", variant="primary", size="lg")

                                with gr.Row():
                                    with gr.Column():
                                        gr.Markdown("#### Parent Chunks")
                                        parent_histogram = gr.HTML(label="Histogram Parent")
                                        parent_stats_md = gr.Markdown()

                                    with gr.Column():
                                        gr.Markdown("#### Child Chunks")
                                        child_histogram = gr.HTML(label="Histogram Child")
                                        child_stats_md = gr.Markdown()

                                # Event handler
                                stats_refresh_btn.click(
                                    fn=analyze_chunk_distribution,
                                    outputs=[parent_histogram, child_histogram, parent_stats_md, child_stats_md]
                                )

                            # Sub-sub-tab 2: Utilisation Chunks
                            with gr.Tab("Utilisation Chunks"):
                                gr.Markdown("### Tracking Utilisation des Chunks dans les Prompts")

                                usage_refresh_btn = gr.Button("🔄 Analyser Utilisation", variant="primary", size="lg")

                                usage_metrics_md = gr.Markdown()
                                top_chunks_html = gr.HTML(label="Top Chunks Utilisés")

                                usage_refresh_btn.click(
                                    fn=analyze_usage_patterns,
                                    outputs=[usage_metrics_md, top_chunks_html]
                                )

                            # Sub-sub-tab 3: Scores Similarité
                            with gr.Tab("Scores Similarité"):
                                gr.Markdown("### Distribution Scores Similarité (Sampling)")

                                score_analyze_btn = gr.Button("🔄 Analyser Scores (100 samples)", variant="primary", size="lg")
                                gr.Markdown("*⚠️ Analyse via sampling (peut prendre 30-60 secondes)*")

                                score_histogram_html = gr.HTML(label="Distribution Scores")
                                score_stats_md = gr.Markdown()

                                score_analyze_btn.click(
                                    fn=analyze_similarity_distribution,
                                    outputs=[score_histogram_html, score_stats_md]
                                )

                            # Sub-sub-tab 4: Export Données
                            with gr.Tab("Export Données"):
                                gr.Markdown("### Exporter Données Analytics pour Recherche Externe")
                                gr.Markdown("Formats supportés : CSV, JSON, Excel (openpyxl)")

                                with gr.Row():
                                    with gr.Column():
                                        export_format = gr.Radio(
                                            ["CSV", "JSON", "Excel"],
                                            value="CSV",
                                            label="Format Export"
                                        )
                                        export_data_types = gr.CheckboxGroup(
                                            ["Chunks Stats", "Usage Metrics", "Retrieval History"],
                                            value=["Chunks Stats"],
                                            label="Types de Données"
                                        )
                                        export_btn = gr.Button("📥 Générer Export", variant="primary", size="lg")

                                    with gr.Column():
                                        export_status = gr.Textbox(
                                            label="Statut Export",
                                            lines=5,
                                            interactive=False
                                        )
                                        export_file = gr.File(label="Fichier Exporté")

                                def export_wrapper(format_choice, data_types_selected):
                                    """Wrapper pour export avec feedback"""
                                    if not data_types_selected:
                                        return "Erreur: Aucun type de données sélectionné", None

                                    filepath = export_analytics_data(format_choice, data_types_selected)
                                    if filepath:
                                        return f"Export réussi : {filepath}", filepath
                                    else:
                                        return "Erreur lors de l'export (voir logs)", None

                                export_btn.click(
                                    fn=export_wrapper,
                                    inputs=[export_format, export_data_types],
                                    outputs=[export_status, export_file]
                                )

        # Footer
        gr.Markdown("---")
        gr.Markdown("*LangRag v3.0 - Hierarchical Parent Document Retriever | 32 CPU Threads | Fully Local*")

    return app


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    """Launch Gradio app"""
    logger.info("=== LangRag Web Interface Starting ===")

    # Initialize components
    initialize_components()

    # Create app
    app = create_app()

    # Launch
    logger.info("Launching Gradio interface on http://127.0.0.1:7860")
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,  # Local only
        show_error=True,
        theme=gr.themes.Soft()  # Gradio 6.0: theme in launch()
    )


if __name__ == "__main__":
    main()
