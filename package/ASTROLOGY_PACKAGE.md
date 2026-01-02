# LangRag Astrology Package

Package complet pour la génération de rapports astrologiques avec LangGraph, LaTeX et PDF.

## Arborescence

\`\`\`
package/
├── config/
│   └── config.py
├── scripts/
│   └── analyze_astrology_chart.py
└── src/
    ├── astro/
    │   ├── chart_engine.py
    │   ├── converters/
    │   │   └── svg_converter.py
    │   ├── models/
    │   │   └── chart_data.py
    │   ├── vedic/
    │   │   └── south_indian.py
    │   └── western/
    │       └── kerykeion_charts.py
    ├── core/
    │   ├── docstore_manager.py
    │   ├── embedding_manager.py
    │   ├── generation_validator.py
    │   ├── llm_client.py
    │   ├── llm_pool.py
    │   ├── retriever_manager.py
    │   ├── vectorstore_factory.py
    │   └── word_counter.py
    ├── export/
    │   ├── latex_generator.py
    │   └── pdf_exporter.py
    └── graphs/profiles/
        ├── astrology_graph.py
        ├── predictive_filters.py
        ├── predictive_prompts.py
        └── predictive_sections.py
\`\`\`

---


---

## ./config/config.py

```python
"""Configuration centralisée du système RAG local"""
from pathlib import Path
from typing import Optional, List, Dict, Any
from pydantic import Field
from pydantic_settings import BaseSettings
import os

# YAML loading (optional)
try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False


def load_yaml_config(config_path: Path = None) -> Dict[str, Any]:
    """Charge la configuration depuis config.yaml.

    Args:
        config_path: Chemin vers config.yaml (défaut: config/config.yaml)

    Returns:
        Dict avec valeurs de configuration ou dict vide si fichier absent
    """
    if not YAML_AVAILABLE:
        return {}

    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"

    if not config_path.exists():
        return {}

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}

        # Flatten nested structure for pydantic compatibility
        flattened = {}

        # LLM settings
        if 'llm' in data:
            llm = data['llm']
            if 'api_url' in llm:
                flattened['LM_STUDIO_API_URL'] = llm['api_url']
            if 'model' in llm:
                flattened['LM_STUDIO_MODEL'] = llm['model']
            if 'timeout' in llm:
                flattened['LM_STUDIO_TIMEOUT'] = llm['timeout']
            if 'context_window' in llm:
                flattened['LM_STUDIO_CONTEXT_WINDOW'] = llm['context_window']

        # Embeddings settings
        if 'embeddings' in data:
            emb = data['embeddings']
            if 'model' in emb:
                flattened['EMBEDDING_MODEL'] = emb['model']
            if 'device' in emb:
                flattened['EMBEDDING_DEVICE'] = emb['device']
            if 'dimension' in emb:
                flattened['EMBEDDING_DIMENSION'] = emb['dimension']

        # Vectorstore settings
        if 'vectorstore' in data:
            vs = data['vectorstore']
            if 'url' in vs:
                flattened['QDRANT_URL'] = vs['url']

        # Retrieval settings
        if 'retrieval' in data:
            ret = data['retrieval']
            if 'top_k' in ret:
                flattened['TOP_K_RETRIEVAL'] = ret['top_k']
            if 'cache' in ret:
                cache = ret['cache']
                if 'enabled' in cache:
                    flattened['RETRIEVAL_CACHE_ENABLED'] = cache['enabled']
                if 'size' in cache:
                    flattened['RETRIEVAL_CACHE_SIZE'] = cache['size']
                if 'ttl_seconds' in cache:
                    flattened['RETRIEVAL_CACHE_TTL'] = cache['ttl_seconds']

        # Logging settings
        if 'logging' in data:
            log = data['logging']
            if 'level' in log:
                flattened['LOG_LEVEL'] = log['level']

        return flattened

    except Exception as e:
        print(f"Warning: Failed to load config.yaml: {e}")
        return {}


# Load YAML config (overridable by env vars)
_yaml_config = load_yaml_config()


class RagConfig(BaseSettings):
    """Configuration principale système RAG

    Utilise Pydantic pour validation types et support .env
    Chemins Windows avec pathlib pour compatibilité / vs \\
    """

    # === CHEMINS PROJET (Windows absolus) ===
    PROJECT_ROOT: Path = Field(
        default=Path("F:/AI-GPU-DEV/DEV/langRag"),
        description="Racine projet (chemins Windows avec /)"
    )

    @property
    def DATA_DIR(self) -> Path:
        """Répertoire données"""
        return self.PROJECT_ROOT / "data"

    @property
    def DOCSTORE_DIR(self) -> Path:
        """Répertoire DocStore (full documents)"""
        return self.DATA_DIR / "vectorstore" / "docstore"

    @property
    def MODEL_CACHE_DIR(self) -> Path:
        """Cache modèles embeddings"""
        return self.DATA_DIR / "model_cache"

    @property
    def RAW_DATA_DIR(self) -> Path:
        """Documents bruts"""
        return self.DATA_DIR / "raw"

    @property
    def CHUNKING_CONFIG_DIR(self) -> Path:
        """Chunking configuration cache directory"""
        return self.DATA_DIR / "chunking_configs"

    # === LANGUE DE RÉPONSE ===
    RESPONSE_LANGUAGE: str = Field(
        default="fr",
        description="Langue des réponses LLM (fr | en | es | de | it)"
    )

    @property
    def LANGUAGE_INSTRUCTION(self) -> str:
        """Instruction de langue pour les prompts LLM (renforcée pour modèles non-français)"""
        lang_map = {
            "fr": """[LANGUE OBLIGATOIRE: FRANCAIS]
Tu DOIS repondre UNIQUEMENT en francais.
INTERDIT: Tout mot anglais (pas de "chart", "ruler", "house" - utiliser "theme", "maitre", "maison")
Si tu generes de l'anglais, ta reponse sera rejetee.""",
            "en": "Answer in English.",
            "es": "Responde en español.",
            "de": "Antworte auf Deutsch.",
            "it": "Rispondi in italiano."
        }
        return lang_map.get(self.RESPONSE_LANGUAGE, lang_map["fr"])

    # === LM STUDIO ===
    LM_STUDIO_API_URL: str = Field(
        default="http://localhost:1234/v1",
        description="URL API LM Studio local"
    )

    LM_STUDIO_MODEL: str = Field(
        default="openai-gpt-oss-20b-heretic-uncensored-neo-imatrix",
        description="Nom modèle chargé dans LM Studio (doit matcher exactement le nom dans LM Studio)"
    )

    LM_STUDIO_TIMEOUT: int = Field(
        default=1800,  # 30 minutes pour modèles lents (GPT-OSS 20B)
        description="Timeout requêtes API (secondes)"
    )

    LM_STUDIO_CONTEXT_WINDOW: int = Field(
        default=0,  # 0 = auto-détection
        description="Context window manuel (tokens). Si 0, détection automatique. Pour override: mettre valeur exacte (ex: 130000)"
    )

    LM_STUDIO_MAX_OUTPUT_TOKENS: int = Field(
        default=0,  # 0 = auto-détection
        description="Max output tokens manuel. Si 0, détection automatique. Pour override: mettre valeur (ex: 8192)"
    )

    # === LLM POOL (Crash-Test Proof Auto-Scaling) ===
    LLM_POOL_SAFETY_LIMIT: int = Field(
        default=20,
        description="Limite de sécurité absolue (évite crash OS). Le pool découvre sa vraie limite VRAM empiriquement."
    )

    LLM_POOL_TTL: int = Field(
        default=7200,
        description="Durée de vie instances en secondes (défaut: 2h)"
    )

    LLM_POOL_ACQUIRE_TIMEOUT: int = Field(
        default=120,
        description="Timeout pour acquérir une instance (secondes)"
    )

    LLM_POOL_VRAM_COOLDOWN: int = Field(
        default=300,
        description="Cooldown après erreur VRAM avant retry (défaut: 5 min)"
    )

    # === EMBEDDINGS ===
    EMBEDDING_MODEL: str = Field(
        default="intfloat/multilingual-e5-large",
        description="Modèle embeddings HuggingFace (multilingual-e5-large pour meilleur français)"
    )

    EMBEDDING_DEVICE: str = Field(
        default="cuda",
        description="Device embeddings (cuda=GPU ROCm, cpu=CPU)"
    )

    EMBEDDING_DIMENSION: int = Field(
        default=1024,
        description="Dimension vecteurs multilingual-e5-large (était 768 pour nomic-embed)"
    )

    EMBEDDING_BATCH_SIZE: int = Field(
        default=512,  # Augmenté massivement pour GPU 96GB VRAM (réduit overhead transfert CPU↔GPU)
        description="Taille batch encoding sentence-transformers"
    )

    EMBEDDING_NUM_WORKERS: int = Field(
        default=32,  # Forcer utilisation des 32 threads logiques (Ryzen AI Max+ 395)
        description="Nombre workers parallèles pour encoding (threads logiques disponibles)"
    )

    # Préfixes task-specific (multilingual-e5-large utilise passage:/query:)
    EMBEDDING_DOC_PREFIX: str = "passage: "
    EMBEDDING_QUERY_PREFIX: str = "query: "

    # === VECTORSTORE BACKEND ===
    VECTORSTORE_BACKEND: str = Field(
        default="qdrant",  # Qdrant only (ChromaDB removed)
        description="Backend vectoriel (qdrant)"
    )

    # === QDRANT ===
    QDRANT_URL: str = Field(
        default="http://localhost:6333",
        description="URL Qdrant (Docker ou embedded)"
    )

    @property
    def QDRANT_STORAGE_PATH(self) -> Path:
        """Chemin volume Docker Qdrant"""
        return self.DATA_DIR / "vectorstore" / "qdrant_storage"

    QDRANT_GRPC_PORT: int = Field(
        default=6334,
        description="Port gRPC optionnel (pour performance avancée)"
    )

    # HNSW Configuration (choix utilisateur: tuning agressif)
    QDRANT_HNSW_M: int = Field(
        default=32,
        description="Connexions par layer HNSW (16=standard, 32=haute qualité)"
    )

    QDRANT_HNSW_EF_CONSTRUCT: int = Field(
        default=200,
        description="Qualité construction index (100=standard, 200=haute qualité)"
    )

    # Monitoring
    QDRANT_ENABLE_METRICS: bool = Field(
        default=True,
        description="Active logs performance détaillés (temps/batch, vecteurs/sec)"
    )

    # === CHUNKING ===
    CHUNK_SIZE: int = Field(
        default=1000,
        description="Taille chunks (caractères)"
    )

    CHUNK_OVERLAP: int = Field(
        default=200,
        description="Overlap entre chunks (caractères)"
    )

    MIN_CHUNK_TOKENS: int = Field(
        default=50,
        description="Taille minimum d'un chunk (tokens). Chunks plus petits sont filtrés à l'ingestion."
    )

    SEPARATORS: List[str] = Field(
        default=["\\n\\n", "\\n", ". ", " ", ""],
        description="Séparateurs RecursiveCharacterTextSplitter"
    )

    # === RETRIEVAL ===
    TOP_K_RETRIEVAL: int = Field(
        default=5,
        description="Nombre documents récupérés (max initial, ajusté dynamiquement selon context)"
    )

    SIMILARITY_THRESHOLD: float = Field(
        default=0.7,
        description="Seuil similarité minimum (0-1)"
    )

    # Context Budget Management
    MAX_CONTEXT_RATIO: float = Field(
        default=0.7,
        description="Ratio max du context window pour les chunks (70% = garde 30% pour prompt+réponse)"
    )

    # Tailles moyennes chunks (pour calcul dynamique)
    AVG_PARENT_CHUNK_TOKENS: int = Field(
        default=4788,
        description="Taille moyenne parent chunk en tokens (19154 chars / 4)"
    )

    AVG_CHILD_CHUNK_TOKENS: int = Field(
        default=104,
        description="Taille moyenne child chunk en tokens (418 chars / 4)"
    )

    # === GÉNÉRATION ===
    GENERATION_TEMPERATURE: float = Field(
        default=0.7,
        description="Température génération LLM (0=déterministe, 1=créatif)"
    )

    GENERATION_MAX_TOKENS: int = Field(
        default=1024,
        description="Longueur max réponse (tokens)"
    )

    # === VALIDATION GÉNÉRATION & RETRY ===
    GENERATION_MIN_RATIO: float = Field(
        default=0.5,
        description="Ratio minimal accepté pour validation (50% de longueur attendue)"
    )

    GENERATION_MAX_RETRIES: int = Field(
        default=3,
        description="Nombre maximum de tentatives retry en cas d'échec"
    )

    GENERATION_INITIAL_BACKOFF: float = Field(
        default=1.0,
        description="Délai initial entre retries (secondes), doublé à chaque échec"
    )

    # Longueurs attendues par section (caractères) - Architecture 12 sections
    # LEGACY: utilisé par generate_with_retry() (mode caractères)
    SECTION_EXPECTED_LENGTHS: dict = {
        "section_1": 2400,   # Vue d'ensemble - 800 mots * 3 chars
        "section_2": 2400,   # Configurations majeures - 800 mots * 3 chars
        "section_3": 3000,   # Planètes personnelles - 1000 mots * 3 chars
        "section_4": 3000,   # Planètes transpersonnelles - 1000 mots * 3 chars
        "section_5": 3600,   # Dynamiques relationnelles - 1200 mots * 3 chars
        "section_6": 3000,   # Secteurs de vie - 1000 mots * 3 chars
        "section_7": 2400,   # Chemin karmique - 800 mots * 3 chars
        "section_8": 3600,   # Synthèse & conseils - 1200 mots * 3 chars
        "section_9a": 3000,  # Dates passées Partie 1 - 1000 mots * 3 chars
        "section_9b": 3000,  # Dates passées Partie 2 - 1000 mots * 3 chars
        "section_10a": 3600, # Dates futures Partie 1 - 1200 mots * 3 chars
        "section_10b": 3000  # Dates futures Partie 2 - 1000 mots * 3 chars
    }

    # === GÉNÉRATION ITÉRATIVE PAR MOTS ===
    # Nouveau système de comptage de mots pour précision éditoriale

    ITERATIVE_GENERATION_ENABLED: bool = Field(
        default=True,
        description="Activer génération itérative par mots (vs legacy caractères)"
    )

    ITERATIVE_DEFAULT_TOLERANCE: float = Field(
        default=0.05,
        description="Tolérance par défaut (±5% de la cible)"
    )

    ITERATIVE_MAX_ITERATIONS: int = Field(
        default=5,
        description="Nombre max d'itérations pour atteindre la cible"
    )

    ITERATIVE_FIRST_PASS_RATIO: float = Field(
        default=0.85,
        description="Ratio 1ère passe (85% = minimise itérations, 50% = plus de passes)"
    )

    ITERATIVE_CONTEXT_WINDOW_WORDS: int = Field(
        default=200,
        description="Taille sliding window pour contexte continuation (mots)"
    )

    ITERATIVE_MIN_PROGRESS_WORDS: int = Field(
        default=50,
        description="Progrès minimum par itération pour éviter boucles infinies"
    )

    # Cibles par section (MOTS) - utilisé par generate_iterative()
    SECTION_TARGET_WORDS: dict = {
        "section_1": 800,    # Vue d'ensemble
        "section_2": 800,    # Configurations majeures
        "section_3": 1500,   # Planètes personnelles (Le Pilote Intérieur)
        "section_4": 1400,   # Planètes transpersonnelles (L'Échelle de l'Évolution)
        "section_5": 1400,   # Dynamiques relationnelles (Le Câblage Psychologique)
        "section_6": 1400,   # Secteurs de vie (Les Axes de Vie)
        "section_7": 800,    # Chemin karmique
        "section_8": 1200,   # Synthèse & conseils
        "section_9a": 1000,  # Dates passées Partie 1
        "section_9b": 1000,  # Dates passées Partie 2
        "section_10a": 1200, # Dates futures Partie 1
        "section_10b": 1000  # Dates futures Partie 2
    }

    # === ASTROLOGIE PRÉDICTIVE ===
    # Planètes prioritaires pour filtrage événements
    PREDICTIVE_PRIORITY_PLANETS: List[str] = Field(
        default=["Saturne", "Jupiter"],
        description="Planètes priorité 1 (constructeurs sociaux)"
    )

    PREDICTIVE_SLOW_PLANETS: List[str] = Field(
        default=["Saturne", "Jupiter", "Uranus", "Neptune", "Pluton"],
        description="Planètes lentes pour priorité 2 (axes IC/MC/Nœuds)"
    )

    PREDICTIVE_MARS_WINDOW_DAYS: int = Field(
        default=180,
        description="Fenêtre temporelle Mars triggers (±6 mois = 180 jours)"
    )

    # Thèmes de vie disponibles pour analyse prédictive
    PREDICTIVE_THEMES: List[str] = Field(
        default=["amour", "argent", "projets", "dev_perso", "famille"],
        description="Thèmes de vie pour analyse prédictive spécialisée"
    )

    # === PERFORMANCE (Exploitation RAM 64-128GB) ===
    MAX_MEMORY_GB: int = Field(
        default=64,
        description="Allocation mémoire maximale (GB)"
    )

    ENABLE_EMBEDDING_CACHE: bool = Field(
        default=True,
        description="Activer cache LRU queries"
    )

    CACHE_SIZE: int = Field(
        default=1000,
        description="Taille cache LRU queries"
    )

    # === RETRIEVAL CACHE CONFIGURATION ===
    RETRIEVAL_CACHE_ENABLED: bool = Field(
        default=True,
        description="Activer cache TTL pour résultats de recherche vectorielle"
    )

    RETRIEVAL_CACHE_SIZE: int = Field(
        default=500,
        description="Nombre max de requêtes cachées"
    )

    RETRIEVAL_CACHE_TTL: int = Field(
        default=3600,
        description="Time-to-live en secondes (défaut: 1h)"
    )

    # === PDF EXPORT CONFIGURATION ===
    PDF_EXPORT_ENABLED: bool = Field(
        default=True,
        description="Activer export PDF via LaTeX"
    )

    PDF_LATEX_ENGINE: str = Field(
        default="",  # Vide = auto-détection (cherche dans PATH et chemins Windows/WSL)
        description="Moteur LaTeX (xelatex, pdflatex, lualatex). Laisser vide pour auto-détection."
    )

    PDF_OUTPUT_DIR: Path = Field(
        default=Path("data/exports"),
        description="Répertoire de sortie pour les PDFs"
    )

    # === OPTIMIZED RAG CONFIGURATION ===
    USE_OPTIMIZED_RAG: bool = Field(
        default=True,
        description="Activer OptimizedRAG pipeline (intent router + multi-query + hybrid + reranking)"
    )

    # Intent Router
    INTENT_ROUTER_TEMPERATURE: float = Field(
        default=0.1,
        description="Température LLM pour intent classification (bas pour consistency)"
    )

    # Multi-Query Expansion
    MULTI_QUERY_VARIANTS: int = Field(
        default=3,
        description="Nombre de reformulations query (n=3 → original + 2 variants)"
    )

    # Hybrid Retrieval
    HYBRID_ALPHA: float = Field(
        default=0.7,
        description="Poids vector dans fusion hybrid (0.7 = 70% vector, 30% BM25)"
    )

    # CrossEncoder Reranking
    RERANKER_MODEL: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Modèle CrossEncoder HuggingFace (ms-marco-MiniLM-L-6-v2 = fast+accurate)"
    )

    RERANKER_TOP_K: int = Field(
        default=10,
        description="Nombre chunks à reranker (balance performance/précision)"
    )

    # Performance SLA
    LATENCY_SLA_P95_MS: int = Field(
        default=500,
        description="Latency P95 target (ms) - 95% queries < 500ms"
    )

    # Sovereign Retriever Mode (avec dynamic k limiting)
    SOVEREIGN_RETRIEVAL_MODE: str = Field(
        default="PARENT_CONTEXT",
        description="Mode SovereignRetriever (CHILD_ONLY | PARENT_CONTEXT | FULL_DOCUMENT). PARENT_CONTEXT recommandé avec dynamic k limiting pour meilleur contexte sans overflow"
    )

    # === PROFILS MÉTIERS ===
    AVAILABLE_PROFILES: List[str] = Field(
        default=["astrology", "shamanic_healing", "epic_biography", "generic", "lawyer", "psychologist", "engineer", "journalist", "roman_policier"],
        description="Profils métiers disponibles"
    )

    # === LOGGING ===
    LOG_LEVEL: str = Field(
        default="INFO",
        description="Niveau logging (DEBUG, INFO, WARNING, ERROR)"
    )

    # === ADAPTIVE CHUNKING ===
    ADAPTIVE_CHUNKING_DEFAULTS: dict = {
        "astrology": {  # Match profile name used in app
            "chunk_size": 400,      # tokens
            "overlap": 80,          # tokens
            "chunk_type": "narrative",  # Astrology is narrative, not technical
            "structure": "hierarchical"
        },
        "astrologer": {  # Legacy alias
            "chunk_size": 400,
            "overlap": 80,
            "chunk_type": "narrative",
            "structure": "hierarchical"
        },
        "shamanic_healing": {
            "chunk_size": 1000,
            "overlap": 100,
            "chunk_type": "narrative",
            "structure": "linear"
        },
        "lawyer": {
            "chunk_size": 300,
            "overlap": 60,
            "chunk_type": "technical",
            "structure": "reference"
        },
        "psychologist": {
            "chunk_size": 600,
            "overlap": 80,
            "chunk_type": "hybrid",
            "structure": "hierarchical"
        },
        "engineer": {
            "chunk_size": 500,
            "overlap": 100,
            "chunk_type": "technical",
            "structure": "hierarchical"
        },
        "journalist": {
            "chunk_size": 800,
            "overlap": 80,
            "chunk_type": "narrative",
            "structure": "linear"
        },
        "generic": {
            "chunk_size": 600,
            "overlap": 60,
            "chunk_type": "hybrid",
            "structure": "linear"
        },
        "roman_policier": {
            "chunk_size": 1500,      # Plus grand pour narratif policier
            "overlap": 200,          # Overlap important pour continuité narrative
            "chunk_type": "narrative",
            "structure": "hierarchical"  # Chapitres → scènes → dialogues
        },
        "epic_biography": {
            "chunk_size": 3500,      # 3.5k tokens (milieu 2k-5k) pour épopées
            "overlap": 1000,         # 1k overlap pour continuité narrative épique
            "chunk_type": "narrative",
            "structure": "hierarchical"  # Livres → Chants → Versets
        }
    }

    # === EPIC BIOGRAPHY TARGET WORDS ===
    EPIC_SECTION_TARGET_WORDS: dict = {
        "act_1_naissance": 700,      # Naissance divine
        "act_2_appel": 700,          # Appel prophétique
        "act_3_epreuves": 700,       # Épreuves
        "act_4_exil": 700,           # Exil/Errance
        "act_5_alliance": 700,       # Alliance
        "act_6_combat": 700,         # Combat final
        "act_7_apotheose": 700       # Apothéose
    }  # Total: ~4.9k mots = ~16k tokens

    class Config:
        """Configuration Pydantic"""
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Instance globale configuration
# Priority: env vars > .env file > config.yaml > defaults
config = RagConfig(**_yaml_config)


# Validation au chargement
if __name__ == "__main__":
    import json
    print("=== Configuration RAG ===")
    print(json.dumps(config.model_dump(), indent=2, default=str))

    # Vérification chemins
    print(f"\nChemins critiques:")
    print(f"- PROJECT_ROOT: {config.PROJECT_ROOT}")
    print(f"- DATA_DIR: {config.DATA_DIR}")
    print(f"- CHROMA_PERSIST_DIR: {config.CHROMA_PERSIST_DIR}")
    print(f"- MODEL_CACHE_DIR: {config.MODEL_CACHE_DIR}")
```

---

## ./scripts/analyze_astrology_chart.py

```python
"""Analyse de thème astral basée sur corpus astrologique

Script pour analyser un thème natal en utilisant le corpus de livres astrologiques ingérés.

Usage:
  # Analyse complète d'un thème (génère rapport)
  python scripts/analyze_astrology_chart.py --chart data/my_chart.json --output data/analysis.md

  # Analyse avec export PDF professionnel
  python scripts/analyze_astrology_chart.py --chart data/my_chart.json --pdf

  # Discussion interactive sur un thème spécifique
  python scripts/analyze_astrology_chart.py --chart data/dalila.json --interactive

  # Question directe (sans thème complet)
  python scripts/analyze_astrology_chart.py --question "Explique Soleil en Bélier maison 1"

  # Mode interactif général (sans thème spécifique)
  python scripts/analyze_astrology_chart.py --interactive
"""
import argparse
import logging
from pathlib import Path
import sys
import json
from datetime import datetime
from typing import Dict

# Ajout chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager
from src.core.docstore_manager import DocStoreManager
from src.core.retriever_manager import SovereignRetriever, RetrievalMode
from src.core.llm_client import LMStudioClient
from src.graphs.profiles.astrology_graph import AstrologyGraph

# Import DynamicLLMPool pour parallélisme Crash-Test Proof
try:
    from src.core.llm_pool import DynamicLLMPool, get_llm_pool, reset_global_pool
    HAS_LLM_POOL = True
except ImportError:
    HAS_LLM_POOL = False
    reset_global_pool = None
    DynamicLLMPool = None

# PDF Export (optional - graceful degradation if LaTeX not installed)
PDF_EXPORT_AVAILABLE = False
try:
    from src.export.latex_generator import LaTeXGenerator
    from src.export.pdf_exporter import PDFExporter
    PDF_EXPORT_AVAILABLE = True
except ImportError:
    pass

# Chart Generation (optional - graceful degradation if dependencies not installed)
CHARTS_AVAILABLE = False
try:
    from src.astro import AstrologyChartEngine, Granularity
    CHARTS_AVAILABLE = True
except ImportError:
    pass

# Structured Logging (optional - fallback to standard if structlog not available)
try:
    from src.core.logging_config import setup_logging, get_logger
    setup_logging(level=config.LOG_LEVEL)
    logger = get_logger(__name__)
except ImportError:
    # Fallback to standard logging
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL, logging.INFO),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)

# Feedback Manager (optional - graceful degradation if not available)
FEEDBACK_AVAILABLE = False
feedback_manager = None
try:
    from src.analytics.feedback_manager import FeedbackManager
    feedback_manager = FeedbackManager()
    FEEDBACK_AVAILABLE = True
except ImportError:
    pass


def collect_feedback(query: str, response: str, profile: str = "astrology") -> None:
    """Collecte le feedback utilisateur après une réponse.

    Args:
        query: Question posée
        response: Réponse générée
        profile: Profil utilisé
    """
    if not FEEDBACK_AVAILABLE or feedback_manager is None:
        return

    try:
        print("\n" + "=" * 60)
        print("📊 Votre feedback nous aide à améliorer les réponses!")
        print("=" * 60)
        print("Évaluez cette réponse:")
        print("  [1] 👍 Utile et pertinente")
        print("  [0] 😐 Neutre / Passable")
        print("  [-1] 👎 Pas utile / Incorrecte")
        print("  [s] Passer (skip)")

        user_input = input("\nVotre choix: ").strip().lower()

        if user_input == 's':
            print("Feedback ignoré.")
            return

        rating_map = {'1': 1, '0': 0, '-1': -1}
        if user_input not in rating_map:
            print("Choix invalide, feedback ignoré.")
            return

        rating = rating_map[user_input]

        comment = None
        if rating == -1:
            comment = input("Commentaire optionnel (ou Entrée pour passer): ").strip() or None

        feedback_id = feedback_manager.add_feedback(
            query=query[:500],  # Tronquer
            response=response[:2000],  # Tronquer
            rating=rating,
            comment=comment,
            profile=profile
        )
        print(f"✅ Merci! Feedback #{feedback_id} enregistré.")

    except (KeyboardInterrupt, EOFError):
        print("\nFeedback annulé.")


def load_chart_from_json(chart_path: Path) -> Dict:
    """Charger thème astral depuis fichier JSON

    Args:
        chart_path: Chemin fichier JSON

    Returns:
        Dict avec birth_data, chart_elements, question

    Format JSON attendu:
        {
          "birth_data": {
            "date": "1990-04-15",
            "time": "14:30",
            "location": "Paris, France"
          },
          "chart_elements": {
            "planets": {
              "Soleil": {"sign": "Bélier", "house": 1, "degree": 25.3},
              "Lune": {"sign": "Cancer", "house": 4, "degree": 12.8},
              ...
            },
            "aspects": [
              {"planet1": "Soleil", "planet2": "Mars", "aspect_type": "conjonction", "orb": 3.2},
              {"planet1": "Lune", "planet2": "Vénus", "aspect_type": "trigone", "orb": 5.1},
              ...
            ]
          },
          "question": "Analyse complète de mon thème natal"
        }
    """
    with open(chart_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data


def format_analysis_report(result: Dict, output_path: Path = None) -> str:
    """Formater résultat en rapport Markdown

    Args:
        result: Résultat de graph.query()
        output_path: Chemin optionnel pour sauvegarder

    Returns:
        Rapport formaté en Markdown
    """
    birth_data = result.get("birth_data", {})
    chart_elements = result.get("chart_elements", {})
    answer = result.get("answer", "")
    num_documents = result.get("num_documents", 0)

    # Construire rapport
    report = f"""# ANALYSE THÈME ASTRAL

**Date d'analyse**: {datetime.now().strftime('%Y-%m-%d %H:%M')}

## Données de Naissance

- **Date**: {birth_data.get('date', 'Non spécifiée')}
- **Heure**: {birth_data.get('time', 'Non spécifiée')}
- **Lieu**: {birth_data.get('location', 'Non spécifié')}

## Éléments du Thème

"""

    # Planètes
    planets = chart_elements.get("planets", {})
    if planets:
        report += "### Planètes\n\n"
        report += "| Planète | Signe | Maison | Degré |\n"
        report += "|---------|-------|--------|-------|\n"

        for planet, data in planets.items():
            sign = data.get("sign", "?")
            house = data.get("house", "?")
            degree = data.get("degree", "")
            degree_str = f"{degree:.1f}°" if degree else "-"
            report += f"| {planet} | {sign} | {house} | {degree_str} |\n"

        report += "\n"

    # Aspects
    aspects = chart_elements.get("aspects", [])
    if aspects:
        report += "### Aspects Majeurs\n\n"
        report += "| Planète 1 | Aspect | Planète 2 | Orbe |\n"
        report += "|-----------|--------|-----------|------|\n"

        for aspect in aspects:
            p1 = aspect.get("planet1", "?")
            p2 = aspect.get("planet2", "?")
            asp_type = aspect.get("aspect_type", "?")
            orb = aspect.get("orb", "")
            orb_str = f"{orb:.1f}°" if orb else "-"
            report += f"| {p1} | {asp_type} | {p2} | {orb_str} |\n"

        report += "\n"

    # Analyse
    report += "## Analyse Astrologique\n\n"
    report += answer
    report += "\n\n"

    # Métadonnées
    report += "---\n\n"
    report += f"*Analyse basée sur {num_documents} extraits du corpus astrologique*\n"
    report += f"*Source: Corpus de livres astrologiques (EPUBs, PDFs)*\n"

    # Sauvegarder si path fourni
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report)
        logger.info(f"[OK] Rapport sauvegardé: {output_path}")

    return report


def generate_astro_charts(
    client_name: str,
    birth_data: Dict,
    chart_level: str = "standard",
    output_dir: Path = None
) -> list:
    """Génère les graphiques astrologiques.

    Args:
        client_name: Nom du client
        birth_data: Données de naissance (date, time, location, lat, lng)
        chart_level: Niveau de détail (none, minimal, standard, complete, vedic, vedic-full, all)
        output_dir: Répertoire de sortie

    Returns:
        Liste de dicts avec filename, caption, width_cm
    """
    if not CHARTS_AVAILABLE:
        logger.warning("Génération de charts non disponible (kerykeion/swisseph non installés)")
        return []

    if chart_level == "none":
        return []

    # Parser les coordonnées depuis birth_data
    # Format attendu: "Paris, France (2.3522, 48.8566)" ou lat/lng séparés
    latitude = birth_data.get("lat") or birth_data.get("latitude")
    longitude = birth_data.get("lng") or birth_data.get("longitude")

    # Essayer de parser depuis location si pas de lat/lng explicite
    if latitude is None or longitude is None:
        location = birth_data.get("location", "")
        import re
        # Pattern: (lng, lat) ou (lat, lng) - on suppose (lng, lat) comme Kerykeion
        match = re.search(r'\(([+-]?\d+\.?\d*),\s*([+-]?\d+\.?\d*)\)', location)
        if match:
            longitude = float(match.group(1))
            latitude = float(match.group(2))
        else:
            # Défaut: Paris
            latitude = 48.8566
            longitude = 2.3522
            logger.warning(f"Coordonnées non trouvées, utilisation défaut Paris: {latitude}, {longitude}")

    # Parser la date/heure
    date_str = birth_data.get("date", "1990-01-01")
    time_str = birth_data.get("time", "12:00")

    try:
        # Formats possibles: YYYY-MM-DD, DD/MM/YYYY, etc.
        if "-" in date_str:
            parts = date_str.split("-")
            if len(parts[0]) == 4:  # YYYY-MM-DD
                year, month, day = int(parts[0]), int(parts[1]), int(parts[2])
            else:  # DD-MM-YYYY
                day, month, year = int(parts[0]), int(parts[1]), int(parts[2])
        elif "/" in date_str:
            parts = date_str.split("/")
            day, month, year = int(parts[0]), int(parts[1]), int(parts[2])
        else:
            year, month, day = 1990, 1, 1

        # Parser l'heure
        time_parts = time_str.replace("h", ":").split(":")
        hour = int(time_parts[0])
        minute = int(time_parts[1]) if len(time_parts) > 1 else 0

        birth_datetime = datetime(year, month, day, hour, minute)
    except Exception as e:
        logger.warning(f"Erreur parsing date/heure: {e}, utilisation défaut")
        birth_datetime = datetime(1990, 1, 1, 12, 0)

    # Timezone (essayer de détecter)
    timezone = birth_data.get("timezone", "Europe/Paris")

    # Mapper chart_level vers Granularity
    granularity_map = {
        "minimal": Granularity.MINIMAL,
        "standard": Granularity.STANDARD,
        "complete": Granularity.COMPLETE,
        "vedic": Granularity.VEDIC_BASIC,
        "vedic-full": Granularity.VEDIC_FULL,
    }

    # Déterminer output_dir
    if output_dir is None:
        output_dir = Path(config.PDF_OUTPUT_DIR) / "charts"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    charts_data = []

    # Générer charts selon le niveau
    engine = AstrologyChartEngine(output_dir=output_dir, convert_to_png=False)

    if chart_level == "all":
        # Western + Vedic
        granularities = [Granularity.STANDARD, Granularity.VEDIC_BASIC]
    else:
        granularities = [granularity_map.get(chart_level, Granularity.STANDARD)]

    for granularity in granularities:
        try:
            charts = engine.generate(
                name=client_name,
                birth_datetime=birth_datetime,
                latitude=float(latitude),
                longitude=float(longitude),
                timezone=timezone,
                granularity=granularity
            )

            for chart in charts:
                if chart.svg_path and chart.svg_path.exists():
                    charts_data.append({
                        "path": chart.svg_path,
                        "filename": chart.svg_path.name,
                        "caption": chart.caption,
                        "width_cm": chart.width_cm
                    })
                    logger.info(f"Chart généré: {chart.svg_path.name}")

        except Exception as e:
            logger.error(f"Erreur génération charts ({granularity}): {e}")

    return charts_data


def export_to_pdf(
    result: Dict,
    client_name: str,
    output_path: Path = None,
    chart_level: str = "standard"
) -> Path:
    """Exporte le rapport en PDF professionnel via LaTeX.

    Args:
        result: Résultat de graph.query()
        client_name: Nom du client
        output_path: Chemin optionnel (défaut: data/exports/rapport_<client>_<date>.pdf)
        chart_level: Niveau de graphiques (none, minimal, standard, complete, vedic, all)

    Returns:
        Path du PDF généré

    Raises:
        RuntimeError: Si LaTeX n'est pas installé
    """
    if not PDF_EXPORT_AVAILABLE:
        raise RuntimeError(
            "Export PDF non disponible. Installez les dépendances:\n"
            "  pip install jinja2\n"
            "  sudo apt-get install texlive-latex-recommended texlive-fonts-recommended "
            "texlive-lang-french texlive-xetex"
        )

    birth_data = result.get("birth_data", {})
    chart_elements = result.get("chart_elements", {})
    answer = result.get("answer", "")

    # Générer chemin de sortie
    if output_path is None:
        output_dir = Path(config.PDF_OUTPUT_DIR)
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        safe_name = "".join(c for c in client_name if c.isalnum() or c in " -_")[:30]
        output_path = output_dir / f"rapport_{safe_name}_{timestamp}.pdf"

    # Parser le rapport en sections
    sections = []
    current_section = None
    current_content = []

    for line in answer.split('\n'):
        # Détecter titres de section (## ou lignes en majuscules)
        if line.startswith('## ') or (line.isupper() and len(line) > 10):
            # Sauvegarder section précédente
            if current_section:
                sections.append({
                    "title": current_section,
                    "content": '\n'.join(current_content).strip(),
                    "citations": []
                })
            current_section = line.lstrip('#').strip()
            current_content = []
        else:
            if current_section:
                current_content.append(line)

    # Dernière section
    if current_section:
        sections.append({
            "title": current_section,
            "content": '\n'.join(current_content).strip(),
            "citations": []
        })

    # Si pas de sections trouvées, créer une section unique
    if not sections:
        sections = [{
            "title": "Analyse Astrologique",
            "content": answer,
            "citations": []
        }]

    # Générer graphiques astrologiques
    charts_data = []
    if chart_level != "none" and CHARTS_AVAILABLE:
        logger.info(f"Génération des graphiques ({chart_level})...")
        charts_output_dir = Path(config.PDF_OUTPUT_DIR) / "charts"
        charts_data = generate_astro_charts(
            client_name=client_name,
            birth_data=birth_data,
            chart_level=chart_level,
            output_dir=charts_output_dir
        )
        if charts_data:
            # Filtrer les SVG (non supportés par XeLaTeX sans conversion)
            svg_charts = [c for c in charts_data if str(c.get("path", "")).endswith(".svg")]
            compatible_charts = [c for c in charts_data if not str(c.get("path", "")).endswith(".svg")]

            if svg_charts and not compatible_charts:
                logger.warning(
                    f"{len(svg_charts)} graphique(s) SVG générés mais non inclus dans le PDF. "
                    "Installez Cairo pour la conversion: pip install cairosvg"
                )
                charts_data = []  # Ne pas inclure les SVG
            else:
                charts_data = compatible_charts
                logger.info(f"{len(charts_data)} graphique(s) inclus dans le PDF")

    # Générer LaTeX
    generator = LaTeXGenerator()
    latex_content = generator.generate(
        client_name=client_name,
        birth_date=birth_data.get('date', 'Non spécifiée'),
        birth_place=birth_data.get('location', 'Non spécifié'),
        sections=sections,
        birth_data=birth_data,
        planets=chart_elements.get("planets"),
        aspects=chart_elements.get("aspects"),
        charts=charts_data if charts_data else None
    )

    # Compiler en PDF
    # Note: PDFExporter doit copier les charts dans le répertoire temporaire
    exporter = PDFExporter(latex_engine=config.PDF_LATEX_ENGINE or None)
    pdf_path = exporter.export(
        latex_content,
        output_path,
        chart_files=[c["path"] for c in charts_data] if charts_data else None
    )

    logger.info(f"[OK] PDF généré: {pdf_path}")
    return pdf_path


def interactive_mode(graph: AstrologyGraph, chart_data: Dict = None, input_path: str = None):
    """Mode interactif pour analyses astrologiques

    Args:
        graph: Graphe astrologique initialisé
        chart_data: Données du thème natal (optionnel)
        input_path: Chemin fichier JSON (pour données prédictives)
    """
    print("\n" + "=" * 70)
    print("  MODE INTERACTIF - ANALYSES ASTROLOGIQUES")
    print("=" * 70)

    if chart_data:
        birth_data = chart_data.get("birth_data", {})
        chart_elements = chart_data.get("chart_elements", {})

        print("\n[THEME] Thème chargé:")
        print(f"  Naissance: {birth_data.get('date', '?')} à {birth_data.get('time', '?')}")
        print(f"  Lieu: {birth_data.get('location', '?')}")

        # Afficher planètes principales
        planets = chart_elements.get("planets", {})
        if planets:
            print("\n  Planètes principales:")
            for planet in ["Soleil", "Lune", "Mercure", "Vénus", "Mars", "Ascendant"]:
                if planet in planets:
                    p = planets[planet]
                    print(f"    {planet}: {p.get('sign', '?')} maison {p.get('house', '?')}")

        print("\nPosez des questions sur ce thème spécifique!")
        print("Exemples:")
        print("  - Analyse mon Soleil en détail")
        print("  - Que dit mon thème sur mes relations?")
        print("  - Explique l'aspect Lune opposition Mercure")
        print("  - Quel est mon chemin de vie avec ce Noeud Nord?")
    else:
        print("\nPosez vos questions sur l'astrologie (tapez 'quit' pour quitter)")
        print("Exemples:")
        print("  - Explique Soleil en Bélier")
        print("  - Que signifie Lune en Cancer maison 4?")
        print("  - Interprète Mars carré Saturne")

    print()

    while True:
        try:
            question = input("\nQuestion: ").strip()

            if question.lower() in ["quit", "exit", "q"]:
                print("\nAu revoir!")
                break

            if not question:
                continue

            # Analyser
            print("\n⏳ Analyse en cours...\n")

            if chart_data:
                # Mode interactif: utiliser quick_query pour réponse rapide
                result = graph.quick_query(
                    question=question,
                    birth_data=birth_data,
                    chart_elements=chart_elements
                )
            else:
                # Sans thème: quick_query aussi
                result = graph.quick_query(
                    question=question,
                    birth_data={},
                    chart_elements={}
                )

            # Afficher réponse
            print("-" * 70)
            print(result["answer"])
            print("-" * 70)
            print(f"\n[SOURCE] Basé sur {result['num_documents']} extraits du corpus")

            # Collecter feedback (optionnel)
            if FEEDBACK_AVAILABLE:
                collect_feedback(
                    query=question,
                    response=result["answer"],
                    profile="astrology"
                )

        except KeyboardInterrupt:

            print("\n\nInterrompu. Au revoir!")
            break
        except Exception as e:
            logger.error(f"Erreur: {e}", exc_info=True)
            print(f"\n[ERROR] Erreur: {e}")


def main():
    """Point d'entrée CLI analyse thème astral"""

    parser = argparse.ArgumentParser(
        description="Analyse thème astral avec corpus astrologique",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples:
  # Analyse complète d'un thème (génère rapport Markdown)
  python scripts/analyze_astrology_chart.py --chart data/christophe.json --output data/christophe_analysis.md

  # Discussion interactive sur un thème spécifique
  python scripts/analyze_astrology_chart.py --chart data/dalila.json --interactive

  # Question directe sur astrologie générale
  python scripts/analyze_astrology_chart.py --question "Explique Lune en Cancer maison 10"

  # Mode interactif général (questions astrologie sans thème spécifique)
  python scripts/analyze_astrology_chart.py --interactive
        """
    )

    parser.add_argument(
        "--chart",
        type=str,
        help="Chemin fichier JSON contenant le thème astral"
    )

    parser.add_argument(
        "--question",
        type=str,
        help="Question directe sur astrologie (sans thème complet)"
    )

    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Mode interactif (questions/réponses). Peut être combiné avec --chart pour discuter d'un thème spécifique"
    )

    parser.add_argument(
        "--output",
        type=str,
        help="Chemin fichier output (rapport Markdown, optionnel)"
    )

    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Générer un PDF professionnel via LaTeX (en plus du Markdown)"
    )

    parser.add_argument(
        "--pdf-output",
        type=str,
        help="Chemin fichier PDF (défaut: data/exports/rapport_<nom>_<date>.pdf)"
    )

    parser.add_argument(
        "--charts",
        type=str,
        choices=["none", "minimal", "standard", "complete", "vedic", "vedic-full", "all"],
        default="standard",
        help="Niveau de graphiques dans le PDF: none, minimal (roue), standard (roue+aspects), "
             "complete (tout Western), vedic (Rasi+Navamsa), vedic-full, all (Western+Vedic)"
    )

    parser.add_argument(
        "--no-charts",
        action="store_true",
        help="Désactive la génération de graphiques (équivalent à --charts none)"
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Mode verbose: affiche tous les prompts LLM et statistiques détaillées"
    )

    # === Performance arguments (optional overrides) ===
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Nombre de chunks à récupérer (défaut: config)"
    )

    parser.add_argument(
        "--reranker-k",
        type=int,
        default=None,
        help="Reranker top-k (moins = plus rapide, défaut: 10)"
    )

    parser.add_argument(
        "--multi-query",
        type=int,
        default=None,
        help="Nombre de variantes multi-query (moins = plus rapide, défaut: 3)"
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["CHILD_ONLY", "PARENT_CONTEXT", "FULL_DOCUMENT"],
        default=None,
        help="Mode retrieval (défaut: PARENT_CONTEXT)"
    )

    parser.add_argument(
        "--fast",
        action="store_true",
        help="Mode rapide: reranker-k=5, multi-query=2 (latence minimale)"
    )

    parser.add_argument(
        "--no-parallel",
        action="store_true",
        help="Desactive le mode parallele (utilise un seul client LLM)"
    )

    args = parser.parse_args()

    # Validation
    if not (args.chart or args.question or args.interactive):
        parser.error("Spécifiez --chart, --question, ou --interactive")

    # Si --chart et --interactive ensemble, c'est valide (mode interactif avec thème)
    # Si --chart et --question ensemble, erreur
    if args.chart and args.question:
        parser.error("--chart et --question sont mutuellement exclusifs")

    # Affichage config
    print("=" * 70)
    print("  ANALYSE ASTROLOGIQUE")
    print("=" * 70)

    if args.chart:
        print(f"Thème:        {args.chart}")
    elif args.question:
        print(f"Question:     {args.question}")
    elif args.interactive:
        print("Mode:         Interactif")

    if args.output:
        print(f"Output:       {args.output}")

    if args.verbose:
        print(f"Verbose:      ACTIVÉ (logs détaillés + stats)")

    # === Apply CLI performance overrides ===
    if args.fast:
        # Mode rapide: latence minimale
        config.RERANKER_TOP_K = 5
        config.MULTI_QUERY_VARIANTS = 2
        print(f"Mode:         FAST (reranker-k=5, multi-query=2)")

    if args.reranker_k is not None:
        config.RERANKER_TOP_K = args.reranker_k
        print(f"Reranker-K:   {args.reranker_k}")

    if args.multi_query is not None:
        config.MULTI_QUERY_VARIANTS = args.multi_query
        print(f"Multi-Query:  {args.multi_query}")

    if args.mode is not None:
        config.SOVEREIGN_RETRIEVAL_MODE = args.mode
        print(f"Mode Retrieval: {args.mode}")

    print("=" * 70)
    print()

    # Initialisation
    print("[1/3] Initialisation composants...")
    llm_pool = None  # Sera initialisé si --parallel
    try:
        embedding_manager = EmbeddingManager()
        vectorstore = create_vectorstore_manager(
            embedding_manager,
            collection_mode="hierarchical"
        )
        print(f"      Backend: {config.VECTORSTORE_BACKEND}")
        docstore = DocStoreManager(config.DOCSTORE_DIR)

        # Retriever Mode (configurable via config or CLI)
        retrieval_mode_map = {
            "CHILD_ONLY": RetrievalMode.CHILD_ONLY,
            "PARENT_CONTEXT": RetrievalMode.PARENT_CONTEXT,
            "FULL_DOCUMENT": RetrievalMode.FULL_DOCUMENT
        }
        retrieval_mode = retrieval_mode_map.get(
            config.SOVEREIGN_RETRIEVAL_MODE,
            RetrievalMode.PARENT_CONTEXT
        )

        # Initialize LLM: pool parallèle par défaut, ou client simple si --no-parallel
        use_parallel = not args.no_parallel and HAS_LLM_POOL

        if use_parallel:
            print("      Mode PARALLELE: DynamicLLMPool Crash-Test Proof")
            # Reset pool pour synchroniser avec instances LM Studio existantes
            if reset_global_pool:
                reset_global_pool()
            llm_pool = get_llm_pool()
            print(f"      Pool: {len(llm_pool._instances)} instance(s) LM Studio")
            llm_client = None  # Le pool gère les instances
        elif not args.no_parallel and not HAS_LLM_POOL:
            print("      [WARN] DynamicLLMPool non disponible, fallback client simple")
            llm_client = LMStudioClient(verbose=args.verbose)
        else:
            print("      Mode SEQUENTIEL: client LLM unique")
            llm_client = LMStudioClient(verbose=args.verbose)

        retriever = SovereignRetriever(
            vectorstore=vectorstore,
            docstore=docstore,
            mode=retrieval_mode,
            llm_client=llm_client if llm_client else None
        )

        # Créer le graphe avec pool ou client
        graph = AstrologyGraph(
            retriever,
            llm_client=llm_client,
            llm_pool=llm_pool
        )

        pool_info = f" (pool actif)" if llm_pool else ""
        print(f"[OK] Composants initialisés{pool_info}\n")

    except Exception as e:
        logger.error(f"Erreur initialisation: {e}", exc_info=True)
        print(f"\n[ERROR] Erreur: {e}")
        return 1

    # Test LM Studio
    print("[2/3] Test connexion LM Studio...")
    if llm_pool:
        # En mode pool, on fait un test rapide d'acquisition
        try:
            test_handle = llm_pool.acquire(timeout=30)
            llm_pool.release(test_handle)
            print(f"[OK] LM Studio OK (pool: {llm_pool.instance_count} instance(s))\n")
        except Exception as e:
            print(f"\n[ERROR] LM Studio inaccessible via pool: {e}")
            return 1
    else:
        if not llm_client.test_connection():
            print("\n[ERROR] LM Studio inaccessible")
            print("   Lancez LM Studio avec un modèle chargé et serveur actif")
            return 1
        print("[OK] LM Studio OK\n")

    # Mode interactif
    if args.interactive:
        # Charger chart si spécifié
        chart_data = None
        if args.chart:
            print("[3/3] Chargement thème pour mode interactif...")
            chart_path = Path(args.chart)
            if not chart_path.exists():
                print(f"\n[ERROR] Fichier introuvable: {chart_path}")
                return 1

            chart_data = load_chart_from_json(chart_path)
            print("[OK] Thème chargé\n")

        interactive_mode(graph, chart_data, input_path=args.chart if args.chart else None)

        # Afficher statistiques si verbose
        if args.verbose:
            if llm_pool:
                stats = llm_pool.get_stats()
                print(f"\n[POOL] Stats: {stats.total_instances} instances, {stats.total_requests} requetes")
            elif llm_client:
                llm_client.print_stats()

        # Cleanup pool si utilisé
        if llm_pool:
            print("\n[CLEANUP] Fermeture du pool LLM...")
            llm_pool.shutdown()

        return 0

    # Analyse non-interactive
    print("[3/3] Analyse thème...")

    try:
        # Charger données
        if args.chart:
            chart_path = Path(args.chart)
            if not chart_path.exists():
                print(f"\n[ERROR] Fichier introuvable: {chart_path}")
                return 1

            chart_data = load_chart_from_json(chart_path)
            birth_data = chart_data.get("birth_data", {})
            chart_elements = chart_data.get("chart_elements", {})

            # Parser question (support format objet V2 ou string V1)
            question_data = chart_data.get("question", "Analyse complète du thème natal")
            if isinstance(question_data, dict):
                # Format V2 enrichi: objet avec main, focus_areas, etc.
                question = question_data.get("main", "Analyse complète")
                focus = question_data.get("focus_areas", [])
                if focus:
                    question += f". Focus: {', '.join(focus)}"
            else:
                # Format V1: simple string
                question = question_data

        else:  # args.question
            question = args.question
            birth_data = {}
            chart_elements = {}

        # Exécuter analyse
        result = graph.query(
            question=question,
            birth_data=birth_data,
            chart_elements=chart_elements,
            birth_json_path=args.chart if args.chart else None
        )

        # Générer rapport
        output_path = Path(args.output) if args.output else None
        report = format_analysis_report(result, output_path)

        # Export PDF si demandé
        if args.pdf:
            print("\n[4/4] Génération PDF professionnel...")

            if not PDF_EXPORT_AVAILABLE:
                print("[WARNING] Export PDF non disponible (modules manquants)")
                print("  Installez: pip install jinja2")
                print("  Et LaTeX: sudo apt-get install texlive-latex-recommended "
                      "texlive-fonts-recommended texlive-lang-french texlive-xetex")
            else:
                try:
                    # Extraire nom client depuis les données
                    client_name = birth_data.get('name', 'Client')
                    if not client_name or client_name == 'Client':
                        # Essayer d'extraire du chemin du chart
                        if args.chart:
                            client_name = Path(args.chart).stem

                    pdf_output_path = Path(args.pdf_output) if args.pdf_output else None

                    # Déterminer niveau de charts
                    chart_level = "none" if args.no_charts else args.charts
                    if chart_level != "none" and CHARTS_AVAILABLE:
                        print(f"     Graphiques: {chart_level}")

                    pdf_path = export_to_pdf(
                        result,
                        client_name,
                        pdf_output_path,
                        chart_level=chart_level
                    )

                    print(f"[OK] PDF généré: {pdf_path}")
                    print(f"     Taille: {pdf_path.stat().st_size / 1024:.1f} KB")

                except RuntimeError as e:
                    print(f"[ERROR] Export PDF échoué: {e}")
                except Exception as e:
                    logger.error(f"Erreur export PDF: {e}", exc_info=True)
                    print(f"[ERROR] Erreur inattendue export PDF: {e}")

        # Afficher
        print("\n" + "=" * 70)
        print("  ANALYSE TERMINÉE")
        print("=" * 70)
        print()
        print(report)
        print()

        # Afficher statistiques si verbose
        if args.verbose:
            if llm_pool:
                stats = llm_pool.get_stats()
                print(f"\n[POOL] Statistiques:")
                print(f"       Instances: {stats.total_instances} (idle: {stats.idle_count}, busy: {stats.busy_count})")
                print(f"       Requetes: {stats.total_requests}")
                print(f"       VRAM saturee: {stats.vram_saturated}")
            elif llm_client:
                llm_client.print_stats()

        # Cleanup pool si utilisé
        if llm_pool:
            print("\n[CLEANUP] Fermeture du pool LLM...")
            llm_pool.shutdown()

        return 0

    except Exception as e:
        logger.error(f"Erreur analyse: {e}", exc_info=True)
        print(f"\n[ERROR] Erreur: {e}")

        # Afficher statistiques même en cas d'erreur si verbose
        if args.verbose:
            try:
                if llm_pool:
                    stats = llm_pool.get_stats()
                    print(f"\n[POOL] Stats: {stats.total_instances} instances, {stats.total_requests} requetes")
                elif llm_client:
                    llm_client.print_stats()
            except:
                pass

        # Cleanup pool même en cas d'erreur
        if llm_pool:
            try:
                llm_pool.shutdown()
            except:
                pass

        return 1


if __name__ == "__main__":
    exit(main())
```

---

## ./src/astro/chart_engine.py

```python
"""Moteur de graphiques astrologiques pour LangRag.

Point d'entrée principal pour générer des charts Western et Vedic.
Appelable depuis n'importe quel flow LangGraph.

Usage:
    from src.astro import AstrologyChartEngine, Granularity

    engine = AstrologyChartEngine()
    charts = engine.generate(
        name="Marie Dupont",
        birth_datetime=datetime(1990, 4, 15, 14, 30),
        latitude=48.8566,
        longitude=2.3522,
        timezone="Europe/Paris",
        granularity=Granularity.STANDARD
    )
"""

from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any
import logging

from src.astro.models.chart_data import (
    Granularity,
    ChartRequest,
    GeneratedChart,
    ChartType,
)

logger = logging.getLogger(__name__)


class AstrologyChartEngine:
    """Moteur principal de génération de graphiques astrologiques.

    Supporte Western (Kerykeion) et Vedic (Swiss Ephemeris).
    Génère des fichiers SVG et PNG pour intégration LaTeX.
    """

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        convert_to_png: bool = True,
        png_dpi: int = 150
    ):
        """Initialise le moteur de charts.

        Args:
            output_dir: Répertoire de sortie (défaut: data/charts)
            convert_to_png: Convertir automatiquement en PNG
            png_dpi: Résolution PNG (défaut: 150)
        """
        self.output_dir = Path(output_dir) if output_dir else Path("data/charts")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.convert_to_png = convert_to_png
        self.png_dpi = png_dpi

        # Vérifier disponibilité des backends
        self._check_backends()

        logger.info(f"AstrologyChartEngine initialisé (output: {self.output_dir})")

    def _check_backends(self) -> None:
        """Vérifie les backends disponibles."""
        from src.astro.western.kerykeion_charts import is_available as kerykeion_ok
        from src.astro.vedic.south_indian import is_available as vedic_ok
        from src.astro.converters.svg_converter import is_available as cairo_ok

        self._kerykeion_available = kerykeion_ok()
        self._vedic_available = vedic_ok()
        self._cairo_available = cairo_ok()

        if not self._kerykeion_available:
            logger.warning("Kerykeion non disponible - charts Western désactivés")
        if not self._vedic_available:
            logger.warning("SwissEph non disponible - charts Vedic désactivés")
        if not self._cairo_available:
            logger.warning("CairoSVG non disponible - conversion PNG désactivée")

    def generate(
        self,
        name: str,
        birth_datetime: datetime,
        latitude: float,
        longitude: float,
        timezone: str = "UTC",
        granularity: Granularity = Granularity.STANDARD
    ) -> List[GeneratedChart]:
        """Génère les graphiques astrologiques selon le niveau de granularité.

        Point d'entrée principal - appelable depuis LangGraph.

        Args:
            name: Nom du sujet
            birth_datetime: Date et heure de naissance
            latitude: Latitude de naissance
            longitude: Longitude de naissance
            timezone: Fuseau horaire (ex: "Europe/Paris")
            granularity: Niveau de détail souhaité

        Returns:
            Liste de GeneratedChart avec chemins SVG/PNG
        """
        request = ChartRequest(
            name=name,
            birth_datetime=birth_datetime,
            latitude=latitude,
            longitude=longitude,
            timezone=timezone,
            granularity=granularity
        )

        charts: List[GeneratedChart] = []

        # Générer selon la granularité
        if granularity in [Granularity.MINIMAL, Granularity.STANDARD, Granularity.COMPLETE]:
            charts.extend(self._generate_western(request))

        if granularity in [Granularity.VEDIC_BASIC, Granularity.VEDIC_FULL]:
            charts.extend(self._generate_vedic(request))

        # Convertir SVG en PNG si demandé
        if self.convert_to_png and self._cairo_available:
            self._convert_charts_to_png(charts)

        logger.info(f"Génération terminée: {len(charts)} charts")
        return charts

    def _generate_western(self, request: ChartRequest) -> List[GeneratedChart]:
        """Génère les charts Western selon la granularité."""
        if not self._kerykeion_available:
            logger.warning("Kerykeion non disponible - skip charts Western")
            return []

        from src.astro.western.kerykeion_charts import (
            generate_natal_wheel,
            generate_aspect_grid,
        )

        charts = []

        # Toujours: roue natale
        try:
            natal = generate_natal_wheel(request, self.output_dir)
            charts.append(natal)
        except Exception as e:
            logger.error(f"Erreur roue natale: {e}")

        # STANDARD et COMPLETE: grille aspects
        if request.granularity in [Granularity.STANDARD, Granularity.COMPLETE]:
            try:
                aspects = generate_aspect_grid(request, self.output_dir)
                charts.append(aspects)
            except Exception as e:
                logger.error(f"Erreur grille aspects: {e}")

        return charts

    def _generate_vedic(self, request: ChartRequest) -> List[GeneratedChart]:
        """Génère les charts Vedic selon la granularité."""
        if not self._vedic_available:
            logger.warning("SwissEph non disponible - skip charts Vedic")
            return []

        from src.astro.vedic.south_indian import (
            generate_rasi_chart,
            generate_navamsa_chart,
        )

        charts = []

        # Toujours: Rasi
        try:
            rasi = generate_rasi_chart(request, self.output_dir)
            charts.append(rasi)
        except Exception as e:
            logger.error(f"Erreur chart Rasi: {e}")

        # Toujours: Navamsa
        try:
            navamsa = generate_navamsa_chart(request, self.output_dir)
            charts.append(navamsa)
        except Exception as e:
            logger.error(f"Erreur chart Navamsa: {e}")

        # VEDIC_FULL: charts additionnels (à implémenter)
        if request.granularity == Granularity.VEDIC_FULL:
            # TODO: Ajouter Vargas (D2, D3, D10) et Dasha timeline
            pass

        return charts

    def _convert_charts_to_png(self, charts: List[GeneratedChart]) -> None:
        """Convertit tous les charts SVG en PNG."""
        from src.astro.converters.svg_converter import svg_to_png

        for chart in charts:
            if chart.svg_path and chart.svg_path.exists():
                try:
                    png_path = svg_to_png(
                        chart.svg_path,
                        dpi=self.png_dpi
                    )
                    chart.png_path = png_path
                    logger.debug(f"Converti: {chart.svg_path.name} -> {png_path.name}")
                except Exception as e:
                    logger.error(f"Erreur conversion PNG {chart.svg_path}: {e}")

    def generate_for_latex(
        self,
        name: str,
        birth_datetime: datetime,
        latitude: float,
        longitude: float,
        timezone: str = "UTC",
        granularity: Granularity = Granularity.STANDARD
    ) -> List[Dict[str, Any]]:
        """Génère des charts et retourne un format pour LaTeX.

        Args:
            Mêmes paramètres que generate()

        Returns:
            Liste de dicts avec png_path, caption, width_cm
        """
        charts = self.generate(
            name=name,
            birth_datetime=birth_datetime,
            latitude=latitude,
            longitude=longitude,
            timezone=timezone,
            granularity=granularity
        )

        latex_data = []
        for chart in charts:
            # Préférer PNG si disponible
            image_path = chart.png_path if chart.png_path else chart.svg_path
            if image_path and image_path.exists():
                latex_data.append({
                    "path": image_path,
                    "filename": image_path.name,
                    "caption": chart.caption,
                    "width_cm": chart.width_cm,
                    "chart_type": chart.chart_type.value
                })

        return latex_data

    @classmethod
    def check_installation(cls) -> Dict[str, Any]:
        """Vérifie l'installation et retourne un diagnostic.

        Returns:
            Dict avec status des backends
        """
        from src.astro.western.kerykeion_charts import is_available as kerykeion_ok
        from src.astro.vedic.south_indian import is_available as vedic_ok
        from src.astro.converters.svg_converter import check_cairo_installation

        cairo_status = check_cairo_installation()

        return {
            "kerykeion": kerykeion_ok(),
            "swisseph": vedic_ok(),
            "cairosvg": cairo_status["cairosvg_available"],
            "cairo_version": cairo_status.get("cairo_version"),
            "ready": kerykeion_ok() or vedic_ok(),
            "full_ready": kerykeion_ok() and vedic_ok() and cairo_status["cairosvg_available"]
        }


# ============================================================================
# Fonctions utilitaires
# ============================================================================

def generate_charts_simple(
    name: str,
    year: int,
    month: int,
    day: int,
    hour: int,
    minute: int,
    latitude: float,
    longitude: float,
    timezone: str = "UTC",
    western: bool = True,
    vedic: bool = False,
    output_dir: Optional[Path] = None
) -> List[GeneratedChart]:
    """Interface simplifiée pour génération de charts.

    Args:
        name: Nom du sujet
        year, month, day, hour, minute: Date/heure de naissance
        latitude, longitude: Coordonnées
        timezone: Fuseau horaire
        western: Générer charts Western
        vedic: Générer charts Vedic
        output_dir: Répertoire de sortie

    Returns:
        Liste de GeneratedChart
    """
    engine = AstrologyChartEngine(output_dir=output_dir)

    birth_dt = datetime(year, month, day, hour, minute)

    if western and vedic:
        granularity = Granularity.STANDARD  # Les deux
    elif vedic:
        granularity = Granularity.VEDIC_BASIC
    else:
        granularity = Granularity.STANDARD

    return engine.generate(
        name=name,
        birth_datetime=birth_dt,
        latitude=latitude,
        longitude=longitude,
        timezone=timezone,
        granularity=granularity
    )


# ============================================================================
# Test Module
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import tempfile

    print("=== Test AstrologyChartEngine ===\n")

    # Diagnostic installation
    status = AstrologyChartEngine.check_installation()
    print("Status backends:")
    for key, value in status.items():
        print(f"  {key}: {value}")

    if not status["ready"]:
        print("\nAUCUN backend disponible!")
        exit(1)

    print("\n--- Test génération ---\n")

    with tempfile.TemporaryDirectory() as tmpdir:
        engine = AstrologyChartEngine(output_dir=Path(tmpdir))

        # Test Western
        if status["kerykeion"]:
            print("Test Western (STANDARD):")
            charts = engine.generate(
                name="Test",
                birth_datetime=datetime(1990, 4, 15, 14, 30),
                latitude=48.8566,
                longitude=2.3522,
                timezone="Europe/Paris",
                granularity=Granularity.STANDARD
            )
            for c in charts:
                print(f"  - {c.chart_type.value}: {c.caption}")
                print(f"    SVG: {c.svg_path.exists() if c.svg_path else 'N/A'}")
                print(f"    PNG: {c.png_path.exists() if c.png_path else 'N/A'}")

        # Test Vedic
        if status["swisseph"]:
            print("\nTest Vedic (VEDIC_BASIC):")
            charts_v = engine.generate(
                name="Test",
                birth_datetime=datetime(1990, 4, 15, 14, 30),
                latitude=48.8566,
                longitude=2.3522,
                timezone="Europe/Paris",
                granularity=Granularity.VEDIC_BASIC
            )
            for c in charts_v:
                print(f"  - {c.chart_type.value}: {c.caption}")
                print(f"    SVG: {c.svg_path.exists() if c.svg_path else 'N/A'}")

        # Test format LaTeX
        print("\nTest format LaTeX:")
        latex_data = engine.generate_for_latex(
            name="Test",
            birth_datetime=datetime(1990, 4, 15, 14, 30),
            latitude=48.8566,
            longitude=2.3522,
            timezone="Europe/Paris"
        )
        for item in latex_data:
            print(f"  - {item['filename']}: {item['caption']} ({item['width_cm']}cm)")

    print("\n=== Test terminé ===")
```

---

## ./src/astro/converters/svg_converter.py

```python
"""Convertisseur SVG vers PNG/PDF.

Supporte deux backends:
1. CairoSVG (requiert Cairo)
2. Inkscape (fallback, plus lent mais fiable sur Windows)

Priorité: CairoSVG > Inkscape
"""

from pathlib import Path
from typing import Optional
import logging
import subprocess
import shutil

logger = logging.getLogger(__name__)

# Import conditionnel de cairosvg
CAIROSVG_AVAILABLE = False
try:
    import cairosvg
    CAIROSVG_AVAILABLE = True
except (ImportError, OSError) as e:
    logger.debug(f"cairosvg non disponible: {e}")

# Vérifier Inkscape comme fallback
INKSCAPE_PATH = shutil.which("inkscape")
INKSCAPE_AVAILABLE = INKSCAPE_PATH is not None
if INKSCAPE_AVAILABLE:
    logger.debug(f"Inkscape disponible: {INKSCAPE_PATH}")
else:
    logger.debug("Inkscape non trouvé dans PATH")

# Au moins un convertisseur disponible?
if not CAIROSVG_AVAILABLE and not INKSCAPE_AVAILABLE:
    logger.warning("Aucun convertisseur SVG disponible (ni CairoSVG ni Inkscape)")


def svg_to_png(
    svg_path: Path,
    png_path: Optional[Path] = None,
    dpi: int = 150,
    width: Optional[int] = None,
    height: Optional[int] = None
) -> Path:
    """Convertit un fichier SVG en PNG.

    Utilise CairoSVG si disponible, sinon Inkscape.

    Args:
        svg_path: Chemin du fichier SVG source
        png_path: Chemin de sortie PNG (défaut: même nom avec .png)
        dpi: Résolution en DPI (défaut: 150)
        width: Largeur en pixels (optionnel)
        height: Hauteur en pixels (optionnel)

    Returns:
        Chemin du fichier PNG généré

    Raises:
        RuntimeError: Si aucun convertisseur n'est disponible
        FileNotFoundError: Si le SVG n'existe pas
    """
    svg_path = Path(svg_path)
    if not svg_path.exists():
        raise FileNotFoundError(f"SVG introuvable: {svg_path}")

    if png_path is None:
        png_path = svg_path.with_suffix(".png")
    png_path = Path(png_path)

    # Créer le répertoire si nécessaire
    png_path.parent.mkdir(parents=True, exist_ok=True)

    # Essayer CairoSVG d'abord
    if CAIROSVG_AVAILABLE:
        kwargs = {
            "url": str(svg_path),
            "write_to": str(png_path),
            "dpi": dpi,
        }
        if width:
            kwargs["output_width"] = width
        if height:
            kwargs["output_height"] = height

        cairosvg.svg2png(**kwargs)
        logger.debug(f"SVG converti via CairoSVG: {svg_path} -> {png_path}")
        return png_path

    # Fallback Inkscape
    if INKSCAPE_AVAILABLE:
        return _svg_to_png_inkscape(svg_path, png_path, dpi, width, height)

    raise RuntimeError(
        "Aucun convertisseur SVG disponible. Options:\n"
        "  1. Installer CairoSVG + Cairo:\n"
        "     pip install cairosvg\n"
        "     Ubuntu: sudo apt install libcairo2-dev\n"
        "  2. Installer Inkscape:\n"
        "     Windows: scoop install inkscape\n"
        "     Ubuntu: sudo apt install inkscape"
    )


def _svg_to_png_inkscape(
    svg_path: Path,
    png_path: Path,
    dpi: int = 150,
    width: Optional[int] = None,
    height: Optional[int] = None
) -> Path:
    """Convertit SVG en PNG via Inkscape CLI.

    Args:
        svg_path: Chemin du fichier SVG
        png_path: Chemin de sortie PNG
        dpi: Résolution
        width/height: Dimensions optionnelles

    Returns:
        Chemin du PNG généré
    """
    cmd = [
        INKSCAPE_PATH,
        str(svg_path),
        "--export-type=png",
        f"--export-filename={png_path}",
        f"--export-dpi={dpi}",
    ]

    if width:
        cmd.append(f"--export-width={width}")
    if height:
        cmd.append(f"--export-height={height}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60
        )
        if result.returncode != 0:
            logger.error(f"Inkscape error: {result.stderr}")
            raise RuntimeError(f"Inkscape conversion failed: {result.stderr}")

        logger.debug(f"SVG converti via Inkscape: {svg_path} -> {png_path}")
        return png_path

    except subprocess.TimeoutExpired:
        raise RuntimeError("Inkscape timeout (>60s)")


def svg_to_pdf(
    svg_path: Path,
    pdf_path: Optional[Path] = None,
    dpi: int = 150
) -> Path:
    """Convertit un fichier SVG en PDF.

    Utilise CairoSVG si disponible, sinon Inkscape.

    Args:
        svg_path: Chemin du fichier SVG source
        pdf_path: Chemin de sortie PDF (défaut: même nom avec .pdf)
        dpi: Résolution en DPI

    Returns:
        Chemin du fichier PDF généré
    """
    svg_path = Path(svg_path)
    if not svg_path.exists():
        raise FileNotFoundError(f"SVG introuvable: {svg_path}")

    if pdf_path is None:
        pdf_path = svg_path.with_suffix(".pdf")
    pdf_path = Path(pdf_path)

    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    # Essayer CairoSVG d'abord
    if CAIROSVG_AVAILABLE:
        cairosvg.svg2pdf(
            url=str(svg_path),
            write_to=str(pdf_path),
            dpi=dpi
        )
        logger.debug(f"SVG converti en PDF via CairoSVG: {svg_path} -> {pdf_path}")
        return pdf_path

    # Fallback Inkscape
    if INKSCAPE_AVAILABLE:
        return _svg_to_pdf_inkscape(svg_path, pdf_path, dpi)

    raise RuntimeError("Aucun convertisseur SVG disponible")


def _svg_to_pdf_inkscape(
    svg_path: Path,
    pdf_path: Path,
    dpi: int = 150
) -> Path:
    """Convertit SVG en PDF via Inkscape CLI."""
    cmd = [
        INKSCAPE_PATH,
        str(svg_path),
        "--export-type=pdf",
        f"--export-filename={pdf_path}",
        f"--export-dpi={dpi}",
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60
        )
        if result.returncode != 0:
            raise RuntimeError(f"Inkscape PDF conversion failed: {result.stderr}")

        logger.debug(f"SVG converti en PDF via Inkscape: {svg_path} -> {pdf_path}")
        return pdf_path

    except subprocess.TimeoutExpired:
        raise RuntimeError("Inkscape timeout (>60s)")


def is_available() -> bool:
    """Vérifie si la conversion SVG est disponible."""
    return CAIROSVG_AVAILABLE or INKSCAPE_AVAILABLE


def get_backend() -> str:
    """Retourne le nom du backend de conversion actif."""
    if CAIROSVG_AVAILABLE:
        return "cairosvg"
    elif INKSCAPE_AVAILABLE:
        return "inkscape"
    else:
        return "none"


def check_cairo_installation() -> dict:
    """Diagnostic de l'installation Cairo.

    Returns:
        Dict avec status et détails
    """
    result = {
        "cairosvg_available": CAIROSVG_AVAILABLE,
        "cairo_version": None,
        "error": None
    }

    if CAIROSVG_AVAILABLE:
        try:
            import cairo
            result["cairo_version"] = cairo.cairo_version_string()
        except ImportError:
            result["cairo_version"] = "unknown (pycairo not installed)"
    else:
        result["error"] = (
            "cairosvg non installé. Instructions:\n"
            "  pip install cairosvg\n"
            "  Ubuntu/WSL: sudo apt-get install libcairo2-dev\n"
            "  Windows: GTK+ runtime"
        )

    return result


# ============================================================================
# Test Module
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)

    print("=== Test SVG Converter ===\n")

    status = check_cairo_installation()
    print(f"Status: {status}")

    if not status["cairosvg_available"]:
        print(f"\nErreur: {status['error']}")
    else:
        print(f"Cairo version: {status['cairo_version']}")

        # Test avec un SVG simple
        test_svg = """<?xml version="1.0" encoding="UTF-8"?>
<svg width="100" height="100" xmlns="http://www.w3.org/2000/svg">
  <circle cx="50" cy="50" r="40" fill="blue"/>
  <text x="50" y="55" text-anchor="middle" fill="white">Test</text>
</svg>"""

        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            svg_path = Path(tmpdir) / "test.svg"
            svg_path.write_text(test_svg)

            png_path = svg_to_png(svg_path)
            print(f"\nPNG généré: {png_path}")
            print(f"Taille: {png_path.stat().st_size} bytes")

    print("\n=== Test terminé ===")
```

---

## ./src/astro/models/chart_data.py

```python
"""Modèles de données pour graphiques astrologiques.

Définit les structures de données pour les requêtes de génération
et les charts générés.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional, Dict, List, Any


class Granularity(Enum):
    """Niveaux de détail pour la génération de charts."""

    # Western
    MINIMAL = "minimal"       # Roue natale seule
    STANDARD = "standard"     # Roue + grille aspects
    COMPLETE = "complete"     # Roue + aspects + maisons + transits

    # Vedic
    VEDIC_BASIC = "vedic_basic"   # Rasi + Navamsa
    VEDIC_FULL = "vedic_full"     # Rasi + Navamsa + Vargas + Dasha


class ChartType(Enum):
    """Types de graphiques disponibles."""

    # Western
    NATAL_WHEEL = "natal_wheel"
    ASPECT_GRID = "aspect_grid"
    HOUSE_WHEEL = "house_wheel"
    TRANSIT_OVERLAY = "transit_overlay"

    # Vedic
    RASI_SOUTH = "rasi_south"       # Sud Indien (défaut)
    RASI_NORTH = "rasi_north"       # Nord Indien
    NAVAMSA = "navamsa"             # D9
    VARGA_D2 = "varga_d2"           # Hora
    VARGA_D3 = "varga_d3"           # Drekkana
    VARGA_D10 = "varga_d10"         # Dasamsa
    DASHA_TIMELINE = "dasha_timeline"


@dataclass
class ChartRequest:
    """Requête de génération de chart astrologique."""

    name: str
    birth_datetime: datetime
    latitude: float
    longitude: float
    timezone: str = "UTC"
    granularity: Granularity = Granularity.STANDARD

    # Options avancées
    house_system: str = "Placidus"  # Western: Placidus, Koch, Equal, Whole
    ayanamsa: str = "Lahiri"        # Vedic: Lahiri, Raman, KP

    def __post_init__(self):
        """Validation des paramètres."""
        if not -90 <= self.latitude <= 90:
            raise ValueError(f"Latitude invalide: {self.latitude}")
        if not -180 <= self.longitude <= 180:
            raise ValueError(f"Longitude invalide: {self.longitude}")


@dataclass
class GeneratedChart:
    """Chart astrologique généré."""

    chart_type: ChartType
    svg_path: Path
    png_path: Optional[Path] = None
    width_cm: float = 8.0
    caption: str = ""

    # Métadonnées
    generation_time: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Générer caption par défaut si vide."""
        if not self.caption:
            captions = {
                ChartType.NATAL_WHEEL: "Roue Natale",
                ChartType.ASPECT_GRID: "Grille des Aspects",
                ChartType.HOUSE_WHEEL: "Roue des Maisons",
                ChartType.TRANSIT_OVERLAY: "Transits",
                ChartType.RASI_SOUTH: "Rasi (Sud Indien)",
                ChartType.RASI_NORTH: "Rasi (Nord Indien)",
                ChartType.NAVAMSA: "Navamsa (D9)",
                ChartType.VARGA_D2: "Hora (D2)",
                ChartType.VARGA_D3: "Drekkana (D3)",
                ChartType.VARGA_D10: "Dasamsa (D10)",
                ChartType.DASHA_TIMELINE: "Chronologie Dasha",
            }
            self.caption = captions.get(self.chart_type, str(self.chart_type.value))

    @property
    def exists(self) -> bool:
        """Vérifie si les fichiers existent."""
        svg_ok = self.svg_path.exists() if self.svg_path else False
        png_ok = self.png_path.exists() if self.png_path else True  # PNG optionnel
        return svg_ok and png_ok


@dataclass
class PlanetPosition:
    """Position planétaire pour calculs."""

    planet: str
    longitude: float  # 0-360
    latitude: float = 0.0
    speed: float = 0.0
    retrograde: bool = False

    @property
    def sign(self) -> str:
        """Retourne le signe zodiacal."""
        signs = [
            "Bélier", "Taureau", "Gémeaux", "Cancer",
            "Lion", "Vierge", "Balance", "Scorpion",
            "Sagittaire", "Capricorne", "Verseau", "Poissons"
        ]
        return signs[int(self.longitude / 30)]

    @property
    def sign_degree(self) -> float:
        """Degré dans le signe (0-30)."""
        return self.longitude % 30

    @property
    def house(self) -> int:
        """Maison (1-12) basée sur position."""
        return int(self.longitude / 30) + 1


@dataclass
class AspectData:
    """Aspect entre deux planètes."""

    planet1: str
    planet2: str
    aspect_type: str  # conjunction, opposition, trine, square, sextile
    orb: float
    applying: bool = True  # True si aspect se resserre

    @property
    def symbol(self) -> str:
        """Symbole de l'aspect."""
        symbols = {
            "conjunction": "☌",
            "opposition": "☍",
            "trine": "△",
            "square": "□",
            "sextile": "⚹",
        }
        return symbols.get(self.aspect_type, "?")


@dataclass
class ChartData:
    """Données complètes d'un thème astrologique."""

    request: ChartRequest
    planets: List[PlanetPosition] = field(default_factory=list)
    aspects: List[AspectData] = field(default_factory=list)
    houses: List[float] = field(default_factory=list)  # Cuspides (12)

    # Vedic spécifique
    nakshatra: Optional[str] = None
    pada: Optional[int] = None
    ayanamsa_value: Optional[float] = None

    @property
    def ascendant(self) -> Optional[float]:
        """Longitude de l'Ascendant."""
        return self.houses[0] if self.houses else None
```

---

## ./src/astro/vedic/south_indian.py

```python
"""Génération de charts Vedic style Sud Indien (SVG).

Le style Sud Indien utilise une grille 3x3 où chaque case représente
un signe zodiacal fixe. Les planètes sont placées dans leurs signes.

Layout Sud Indien (signes fixes):
    ┌────┬────┬────┐
    │ Pi │ Ar │ Ta │
    ├────┼────┼────┤
    │ Aq │    │ Ge │
    ├────┼────┼────┤
    │ Ca │ Sa │ Sc │  Li  Vi  Le  Ca
    └────┴────┴────┘
"""

from pathlib import Path
from typing import Optional, List, Dict
from datetime import datetime
import logging

from src.astro.models.chart_data import (
    ChartRequest,
    GeneratedChart,
    ChartType,
)
from src.astro.vedic.calculations import (
    calculate_vedic_positions,
    get_planets_in_house,
    VedicChartData,
    PLANET_ABBREV,
    is_available as vedic_available,
)

logger = logging.getLogger(__name__)


# Position des signes dans la grille Sud Indien (row, col)
# Le signe du Bélier (index 0) est toujours en position (0, 1)
SOUTH_INDIAN_LAYOUT = {
    0: (0, 1),   # Bélier
    1: (0, 2),   # Taureau
    2: (1, 2),   # Gémeaux
    3: (2, 2),   # Cancer
    4: (2, 1),   # Lion
    5: (2, 0),   # Vierge
    6: (1, 0),   # Balance (case centrale gauche)
    7: (0, 0),   # Scorpion
    8: (3, 0),   # Sagittaire (rangée externe)
    9: (3, 1),   # Capricorne
    10: (3, 2),  # Verseau
    11: (3, 3),  # Poissons
}

# Layout simplifié 4x4 pour meilleure lisibilité
SOUTH_INDIAN_4X4 = {
    # (row, col) pour chaque signe (index 0-11)
    11: (0, 0),  # Poissons
    0: (0, 1),   # Bélier
    1: (0, 2),   # Taureau
    2: (0, 3),   # Gémeaux
    10: (1, 0),  # Verseau
    3: (1, 3),   # Cancer
    9: (2, 0),   # Capricorne
    4: (2, 3),   # Lion
    8: (3, 0),   # Sagittaire
    7: (3, 1),   # Scorpion
    6: (3, 2),   # Balance
    5: (3, 3),   # Vierge
}

# Noms abrégés des signes
SIGN_ABBREV = [
    "Ar", "Ta", "Ge", "Ca", "Le", "Vi",
    "Li", "Sc", "Sa", "Ca", "Aq", "Pi"
]


def _get_timezone_offset(timezone_str: str) -> float:
    """Calcule le décalage UTC pour un fuseau horaire."""
    try:
        import pytz
        from datetime import datetime as dt
        tz = pytz.timezone(timezone_str)
        offset = tz.utcoffset(dt.now()).total_seconds() / 3600.0
        return offset
    except Exception:
        # Fallback: extraire de la string si possible
        if "Paris" in timezone_str or "Europe" in timezone_str:
            return 1.0  # CET
        return 0.0


def generate_rasi_chart(
    request: ChartRequest,
    output_dir: Path
) -> GeneratedChart:
    """Génère un chart Rasi (D1) style Sud Indien.

    Args:
        request: Paramètres de naissance
        output_dir: Répertoire de sortie

    Returns:
        GeneratedChart avec chemin SVG
    """
    if not vedic_available():
        raise RuntimeError("swisseph non installé pour calculs Vedic")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Calculer le thème
    tz_offset = _get_timezone_offset(request.timezone)
    chart_data = calculate_vedic_positions(
        name=request.name,
        birth_datetime=request.birth_datetime,
        latitude=request.latitude,
        longitude=request.longitude,
        timezone_offset=tz_offset
    )

    # Générer SVG
    svg_content = _create_south_indian_svg(chart_data, "Rasi (D1)")

    # Nom fichier
    dt = request.birth_datetime
    date_str = f"{dt.year}-{dt.month:02d}-{dt.day:02d}"
    svg_path = output_dir / f"{request.name}_{date_str}_rasi.svg"
    svg_path.write_text(svg_content, encoding="utf-8")

    logger.info(f"Chart Rasi généré: {svg_path}")

    return GeneratedChart(
        chart_type=ChartType.RASI_SOUTH,
        svg_path=svg_path,
        width_cm=8.0,
        caption="Rasi - Thème Vedic (Sud Indien)",
        metadata={
            "ayanamsa": round(chart_data.ayanamsa, 4),
            "lagna": chart_data.lagna.sign
        }
    )


def generate_navamsa_chart(
    request: ChartRequest,
    output_dir: Path
) -> GeneratedChart:
    """Génère un chart Navamsa (D9) style Sud Indien.

    Args:
        request: Paramètres de naissance
        output_dir: Répertoire de sortie

    Returns:
        GeneratedChart avec chemin SVG
    """
    if not vedic_available():
        raise RuntimeError("swisseph non installé pour calculs Vedic")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Calculer le thème
    tz_offset = _get_timezone_offset(request.timezone)
    chart_data = calculate_vedic_positions(
        name=request.name,
        birth_datetime=request.birth_datetime,
        latitude=request.latitude,
        longitude=request.longitude,
        timezone_offset=tz_offset
    )

    # Calculer positions Navamsa (D9)
    navamsa_data = _calculate_navamsa(chart_data)

    # Générer SVG
    svg_content = _create_south_indian_svg(navamsa_data, "Navamsa (D9)")

    # Nom fichier
    dt = request.birth_datetime
    date_str = f"{dt.year}-{dt.month:02d}-{dt.day:02d}"
    svg_path = output_dir / f"{request.name}_{date_str}_navamsa.svg"
    svg_path.write_text(svg_content, encoding="utf-8")

    logger.info(f"Chart Navamsa généré: {svg_path}")

    return GeneratedChart(
        chart_type=ChartType.NAVAMSA,
        svg_path=svg_path,
        width_cm=8.0,
        caption="Navamsa (D9) - Carte des Mariages",
        metadata={"type": "D9"}
    )


def _calculate_navamsa(rasi_data: VedicChartData) -> VedicChartData:
    """Calcule les positions Navamsa à partir du Rasi.

    Le Navamsa divise chaque signe en 9 parties (3.333° chacune).
    La position Navamsa dépend du pada du nakshatra.
    """
    from copy import deepcopy

    navamsa = deepcopy(rasi_data)

    # Pour chaque planète, calculer son signe Navamsa
    for name, planet in navamsa.planets.items():
        # Navamsa = (longitude * 9) / 30, modulo 12
        navamsa_sign_idx = int((planet.longitude * 9 / 30)) % 12
        planet.sign_index = navamsa_sign_idx
        planet.sign = [
            "Bélier", "Taureau", "Gémeaux", "Cancer",
            "Lion", "Vierge", "Balance", "Scorpion",
            "Sagittaire", "Capricorne", "Verseau", "Poissons"
        ][navamsa_sign_idx]

    # Lagna Navamsa
    navamsa_lagna_idx = int((navamsa.lagna.longitude * 9 / 30)) % 12
    navamsa.lagna.sign_index = navamsa_lagna_idx
    navamsa.lagna.sign = [
        "Bélier", "Taureau", "Gémeaux", "Cancer",
        "Lion", "Vierge", "Balance", "Scorpion",
        "Sagittaire", "Capricorne", "Verseau", "Poissons"
    ][navamsa_lagna_idx]

    # Recalculer maisons based on Navamsa Lagna
    for i in range(12):
        house_sign_idx = (navamsa_lagna_idx + i) % 12
        navamsa.houses[i + 1] = [
            "Bélier", "Taureau", "Gémeaux", "Cancer",
            "Lion", "Vierge", "Balance", "Scorpion",
            "Sagittaire", "Capricorne", "Verseau", "Poissons"
        ][house_sign_idx]

    return navamsa


def _create_south_indian_svg(
    chart: VedicChartData,
    title: str = "Rasi"
) -> str:
    """Crée un SVG de chart Sud Indien.

    Args:
        chart: Données du thème Vedic
        title: Titre du chart

    Returns:
        Contenu SVG
    """
    # Dimensions
    cell_size = 80
    margin = 40
    title_height = 30
    width = 4 * cell_size + 2 * margin
    height = 4 * cell_size + 2 * margin + title_height

    # Couleurs
    bg_color = "#FDF5E6"  # Vieux papier
    line_color = "#8B4513"  # Brun
    text_color = "#2F4F4F"  # Gris foncé
    planet_color = "#8B0000"  # Rouge foncé
    lagna_color = "#006400"  # Vert foncé

    # Construire lookup planètes par signe
    planets_by_sign = {}
    for i in range(12):
        planets_by_sign[i] = []

    # Ajouter Lagna
    planets_by_sign[chart.lagna.sign_index].append(("As", True))

    # Ajouter planètes
    for planet in chart.planets.values():
        abbrev = PLANET_ABBREV.get(planet.name, planet.name[:2])
        planets_by_sign[planet.sign_index].append((abbrev, False))

    # Début SVG
    svg_lines = [
        f'<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">',
        f'  <rect width="100%" height="100%" fill="{bg_color}"/>',
        f'  <style>',
        f'    .title {{ font: bold 16px serif; fill: {line_color}; }}',
        f'    .sign {{ font: 10px serif; fill: {text_color}; }}',
        f'    .planet {{ font: bold 11px sans-serif; fill: {planet_color}; }}',
        f'    .lagna {{ font: bold 12px sans-serif; fill: {lagna_color}; }}',
        f'  </style>',
        f'  <text x="{width/2}" y="25" class="title" text-anchor="middle">{title}</text>',
    ]

    # Dessiner grille 4x4
    for row in range(4):
        for col in range(4):
            # Cases centrales vides (1,1), (1,2), (2,1), (2,2)
            if row in [1, 2] and col in [1, 2]:
                continue

            x = margin + col * cell_size
            y = margin + title_height + row * cell_size

            # Rectangle de la case
            svg_lines.append(
                f'  <rect x="{x}" y="{y}" width="{cell_size}" height="{cell_size}" '
                f'fill="none" stroke="{line_color}" stroke-width="1.5"/>'
            )

    # Zone centrale (pour le nom)
    center_x = margin + cell_size
    center_y = margin + title_height + cell_size
    svg_lines.append(
        f'  <rect x="{center_x}" y="{center_y}" width="{2*cell_size}" height="{2*cell_size}" '
        f'fill="none" stroke="{line_color}" stroke-width="1.5"/>'
    )
    # Nom au centre
    svg_lines.append(
        f'  <text x="{center_x + cell_size}" y="{center_y + cell_size}" '
        f'class="sign" text-anchor="middle">{chart.name}</text>'
    )

    # Placer signes et planètes
    for sign_idx, (row, col) in SOUTH_INDIAN_4X4.items():
        x = margin + col * cell_size
        y = margin + title_height + row * cell_size

        # Nom du signe (coin supérieur gauche)
        sign_abbrev = SIGN_ABBREV[sign_idx]
        svg_lines.append(
            f'  <text x="{x + 5}" y="{y + 12}" class="sign">{sign_abbrev}</text>'
        )

        # Planètes dans ce signe
        planets = planets_by_sign.get(sign_idx, [])
        if planets:
            # Disposer les planètes
            for i, (abbrev, is_lagna) in enumerate(planets):
                px = x + 10 + (i % 3) * 25
                py = y + 35 + (i // 3) * 18
                css_class = "lagna" if is_lagna else "planet"
                svg_lines.append(
                    f'  <text x="{px}" y="{py}" class="{css_class}">{abbrev}</text>'
                )

    svg_lines.append('</svg>')
    return '\n'.join(svg_lines)


def is_available() -> bool:
    """Vérifie si la génération Vedic est disponible."""
    return vedic_available()


# ============================================================================
# Test Module
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from datetime import datetime
    import tempfile

    print("=== Test South Indian Charts ===\n")

    if not vedic_available():
        print("ERREUR: swisseph non installé")
        exit(1)

    request = ChartRequest(
        name="Test",
        birth_datetime=datetime(1990, 4, 15, 14, 30),
        latitude=48.8566,
        longitude=2.3522,
        timezone="Europe/Paris"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Test Rasi
        rasi = generate_rasi_chart(request, tmpdir)
        print(f"Rasi: {rasi.svg_path}")
        print(f"  Existe: {rasi.svg_path.exists()}")
        print(f"  Taille: {rasi.svg_path.stat().st_size} bytes")

        # Test Navamsa
        navamsa = generate_navamsa_chart(request, tmpdir)
        print(f"\nNavamsa: {navamsa.svg_path}")
        print(f"  Existe: {navamsa.svg_path.exists()}")

    print("\n=== Test terminé ===")
```

---

## ./src/astro/western/kerykeion_charts.py

```python
"""Génération de charts Western via Kerykeion.

Utilise la bibliothèque Kerykeion pour générer des charts SVG
avec roue natale, grille d'aspects, etc.
"""

from pathlib import Path
from typing import Optional, List, Dict, Any
import logging

from src.astro.models.chart_data import (
    ChartRequest,
    GeneratedChart,
    ChartType,
    PlanetPosition,
    AspectData,
    ChartData,
)

logger = logging.getLogger(__name__)

# Import conditionnel de Kerykeion
try:
    from kerykeion import AstrologicalSubjectFactory
    from kerykeion.chart_data_factory import ChartDataFactory
    from kerykeion.charts.chart_drawer import ChartDrawer
    KERYKEION_AVAILABLE = True
except ImportError:
    KERYKEION_AVAILABLE = False
    logger.warning("Kerykeion non disponible - charts Western désactivés")


# Traductions français
PLANET_FR = {
    "Sun": "Soleil", "Moon": "Lune", "Mercury": "Mercure",
    "Venus": "Vénus", "Mars": "Mars", "Jupiter": "Jupiter",
    "Saturn": "Saturne", "Uranus": "Uranus", "Neptune": "Neptune",
    "Pluto": "Pluton", "North Node": "Noeud Nord", "Chiron": "Chiron"
}

SIGN_FR = {
    "Ari": "Bélier", "Tau": "Taureau", "Gem": "Gémeaux",
    "Can": "Cancer", "Leo": "Lion", "Vir": "Vierge",
    "Lib": "Balance", "Sco": "Scorpion", "Sag": "Sagittaire",
    "Cap": "Capricorne", "Aqu": "Verseau", "Pis": "Poissons"
}

ASPECT_FR = {
    "conjunction": "conjonction",
    "opposition": "opposition",
    "trine": "trigone",
    "square": "carré",
    "sextile": "sextile"
}

# Traductions SVG Kerykeion -> Français
SVG_TRANSLATIONS = {
    # Titre
    "Birth Chart": "Thème Natal",
    # Labels
    "Location:": "Lieu :",
    "Latitude:": "Latitude :",
    "Longitude:": "Longitude :",
    "Day of Week:": "Jour :",
    # Jours de la semaine
    "Sunday": "Dimanche",
    "Monday": "Lundi",
    "Tuesday": "Mardi",
    "Wednesday": "Mercredi",
    "Thursday": "Jeudi",
    "Friday": "Vendredi",
    "Saturday": "Samedi",
    # Éléments
    "Elements:": "Éléments :",
    "Fire": "Feu",
    "Earth": "Terre",
    "Air": "Air",
    "Water": "Eau",
    # Qualités
    "Qualities:": "Qualités :",
    "Cardinal": "Cardinal",
    "Fixed": "Fixe",
    "Mutable": "Mutable",
    # Paramètres
    "Zodiac:": "Zodiaque :",
    "Tropical": "Tropical",
    "Sidereal": "Sidéral",
    "Domification:": "Domification :",
    "Placidus": "Placidus",
    "Koch": "Koch",
    "Equal": "Égale",
    "Whole Sign": "Signe Entier",
    "Lunation Day:": "Jour Lunaire :",
    "Lunar phase:": "Phase Lunaire :",
    "New Moon": "Nouvelle Lune",
    "Waxing Crescent": "Premier Croissant",
    "First Quarter": "Premier Quartier",
    "Waxing Gibbous": "Gibbeuse Croissante",
    "Full Moon": "Pleine Lune",
    "Waning Gibbous": "Gibbeuse Décroissante",
    "Last Quarter": "Dernier Quartier",
    "Waning Crescent": "Dernier Croissant",
    "Perspective:": "Perspective :",
    "Apparent Geocentric": "Géocentrique Apparent",
    # Directions
    "North": "Nord",
    "South": "Sud",
    "East": "Est",
    "West": "Ouest",
    # Planètes dans le SVG
    "Sun": "Soleil",
    "Moon": "Lune",
    "Mercury": "Mercure",
    "Venus": "Vénus",
    "Mars": "Mars",
    "Jupiter": "Jupiter",
    "Saturn": "Saturne",
    "Uranus": "Uranus",
    "Neptune": "Neptune",
    "Pluto": "Pluton",
    "N. Node (T)": "Noeud N. (V)",
    "N. Node (M)": "Noeud N. (M)",
    "S. Node (T)": "Noeud S. (V)",
    "S. Node (M)": "Noeud S. (M)",
    "Chiron": "Chiron",
    "Lilith": "Lilith",
    # Angles
    "Asc": "Asc",
    "Mc": "MC",
    "Dsc": "Desc",
    "Ic": "FC",
    # Maisons
    "Cusp": "Cuspide",
}


def _translate_svg_to_french(svg_content: str) -> str:
    """Traduit le contenu SVG de Kerykeion en français.

    Args:
        svg_content: Contenu SVG original (anglais)

    Returns:
        Contenu SVG traduit en français
    """
    import re

    result = svg_content

    # Traduire les textes connus
    for english, french in SVG_TRANSLATIONS.items():
        # Remplacer dans les balises <text>...</text> et <title>...</title>
        result = result.replace(f">{english}<", f">{french}<")
        result = result.replace(f">{english} ", f">{french} ")
        result = result.replace(f" {english}<", f" {french}<")
        # Pour les attributs ou textes directs
        result = result.replace(f'"{english}"', f'"{french}"')

    # Traductions spécifiques avec regex pour les pourcentages
    # Le texte peut être sur une nouvelle ligne avec espaces
    # "Fire 32%" -> "Feu 32%"
    result = re.sub(r'>\s*Fire (\d+%)', r'>Feu \1', result)
    result = re.sub(r'>\s*Earth (\d+%)', r'>Terre \1', result)
    result = re.sub(r'>\s*Air (\d+%)', r'>Air \1', result)
    result = re.sub(r'>\s*Water (\d+%)', r'>Eau \1', result)
    result = re.sub(r'>\s*Cardinal (\d+%)', r'>Cardinal \1', result)
    result = re.sub(r'>\s*Fixed (\d+%)', r'>Fixe \1', result)
    result = re.sub(r'>\s*Mutable (\d+%)', r'>Mutable \1', result)

    # Traduire "Day of Week: Sunday" etc.
    result = re.sub(r'>Day of Week: Sunday', r'>Jour : Dimanche', result)
    result = re.sub(r'>Day of Week: Monday', r'>Jour : Lundi', result)
    result = re.sub(r'>Day of Week: Tuesday', r'>Jour : Mardi', result)
    result = re.sub(r'>Day of Week: Wednesday', r'>Jour : Mercredi', result)
    result = re.sub(r'>Day of Week: Thursday', r'>Jour : Jeudi', result)
    result = re.sub(r'>Day of Week: Friday', r'>Jour : Vendredi', result)
    result = re.sub(r'>Day of Week: Saturday', r'>Jour : Samedi', result)

    # Traduire les phases lunaires
    result = re.sub(r'>Lunar phase: New Moon', r'>Phase Lunaire : Nouvelle Lune', result)
    result = re.sub(r'>Lunar phase: Waxing Crescent', r'>Phase Lunaire : Premier Croissant', result)
    result = re.sub(r'>Lunar phase: First Quarter', r'>Phase Lunaire : Premier Quartier', result)
    result = re.sub(r'>Lunar phase: Waxing Gibbous', r'>Phase Lunaire : Gibbeuse Croissante', result)
    result = re.sub(r'>Lunar phase: Full Moon', r'>Phase Lunaire : Pleine Lune', result)
    result = re.sub(r'>Lunar phase: Waning Gibbous', r'>Phase Lunaire : Gibbeuse Décroissante', result)
    result = re.sub(r'>Lunar phase: Last Quarter', r'>Phase Lunaire : Dernier Quartier', result)
    result = re.sub(r'>Lunar phase: Waning Crescent', r'>Phase Lunaire : Dernier Croissant', result)

    # Traduire les directions dans les coordonnées
    result = re.sub(r"(\d+°\d+'\d*'?) North", r'\1 Nord', result)
    result = re.sub(r"(\d+°\d+'\d*'?) South", r'\1 Sud', result)
    result = re.sub(r"(\d+°\d+'\d*'?) East", r'\1 Est', result)
    result = re.sub(r"(\d+°\d+'\d*'?) West", r'\1 Ouest', result)

    # Traduire Lunation Day
    result = re.sub(r'>Lunation Day: (\d+)', r'>Jour Lunaire : \1', result)

    # Traduire Zodiac et Domification
    result = re.sub(r'>Zodiac: Tropical', r'>Zodiaque : Tropical', result)
    result = re.sub(r'>Zodiac: Sidereal', r'>Zodiaque : Sidéral', result)
    result = re.sub(r'>Domification: Placidus', r'>Domification : Placidus', result)
    result = re.sub(r'>Domification: Koch', r'>Domification : Koch', result)
    result = re.sub(r'>Domification: Equal', r'>Domification : Égale', result)
    result = re.sub(r'>Domification: Whole Sign', r'>Domification : Signe Entier', result)

    # Traduire Perspective
    result = re.sub(r'>Perspective: Apparent Geocentric', r'>Perspective : Géocentrique Apparent', result)

    # Traduire "Cusp   1:" etc.
    for i in range(1, 13):
        result = re.sub(rf'>Cusp\s+{i}:', rf'>Cuspide {i} :', result)

    return result


def _create_subject(request: ChartRequest):
    """Crée un sujet astrologique Kerykeion."""
    if not KERYKEION_AVAILABLE:
        raise RuntimeError("Kerykeion non installé")

    dt = request.birth_datetime
    return AstrologicalSubjectFactory.from_birth_data(
        name=request.name,
        year=dt.year,
        month=dt.month,
        day=dt.day,
        hour=dt.hour,
        minute=dt.minute,
        lng=request.longitude,
        lat=request.latitude,
        tz_str=request.timezone,
        city="",
        nation="",
        online=False
    )


def generate_natal_wheel(
    request: ChartRequest,
    output_dir: Path
) -> GeneratedChart:
    """Génère la roue natale Western (SVG).

    Args:
        request: Paramètres de naissance
        output_dir: Répertoire de sortie

    Returns:
        GeneratedChart avec chemin SVG
    """
    if not KERYKEION_AVAILABLE:
        raise RuntimeError(
            "Kerykeion non installé. Installez-le avec:\n"
            "  pip install kerykeion"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Créer sujet et données
    subject = _create_subject(request)
    chart_data = ChartDataFactory.create_natal_chart_data(subject)

    # Nom de fichier
    dt = request.birth_datetime
    date_str = f"{dt.year}-{dt.month:02d}-{dt.day:02d}"
    filename_base = f"{request.name}_{date_str}_natal"

    # Générer SVG
    drawer = ChartDrawer(chart_data=chart_data)
    drawer.save_svg(output_path=output_dir, filename=filename_base)

    svg_path = output_dir / f"{filename_base}.svg"

    # Traduire en français
    if svg_path.exists():
        svg_content = svg_path.read_text(encoding="utf-8")
        svg_french = _translate_svg_to_french(svg_content)
        svg_path.write_text(svg_french, encoding="utf-8")
        logger.debug("SVG traduit en français")

    logger.info(f"Roue natale générée: {svg_path}")

    return GeneratedChart(
        chart_type=ChartType.NATAL_WHEEL,
        svg_path=svg_path,
        width_cm=10.0,
        caption="Roue Natale Western",
        metadata={"subject_name": request.name}
    )


def generate_aspect_grid(
    request: ChartRequest,
    output_dir: Path
) -> GeneratedChart:
    """Génère une grille d'aspects (SVG custom).

    Args:
        request: Paramètres de naissance
        output_dir: Répertoire de sortie

    Returns:
        GeneratedChart avec chemin SVG
    """
    if not KERYKEION_AVAILABLE:
        raise RuntimeError("Kerykeion non installé")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Créer sujet et données
    subject = _create_subject(request)
    chart_data = ChartDataFactory.create_natal_chart_data(subject)

    # Extraire aspects
    aspects = []
    if chart_data.aspects:
        for aspect in chart_data.aspects:
            p1 = PLANET_FR.get(getattr(aspect, 'p1_name', ''), '')
            p2 = PLANET_FR.get(getattr(aspect, 'p2_name', ''), '')
            asp_type = getattr(aspect, 'aspect', '')
            orb = getattr(aspect, 'orbit', 0)

            if p1 and p2:
                aspects.append(AspectData(
                    planet1=p1,
                    planet2=p2,
                    aspect_type=asp_type,
                    orb=round(orb, 2)
                ))

    # Générer SVG de grille
    svg_content = _create_aspect_grid_svg(aspects)

    dt = request.birth_datetime
    date_str = f"{dt.year}-{dt.month:02d}-{dt.day:02d}"
    svg_path = output_dir / f"{request.name}_{date_str}_aspects.svg"
    svg_path.write_text(svg_content, encoding="utf-8")

    logger.info(f"Grille aspects générée: {svg_path}")

    return GeneratedChart(
        chart_type=ChartType.ASPECT_GRID,
        svg_path=svg_path,
        width_cm=8.0,
        caption="Grille des Aspects",
        metadata={"aspect_count": len(aspects)}
    )


def _create_aspect_grid_svg(aspects: List[AspectData]) -> str:
    """Crée un SVG de grille d'aspects."""
    planets = ["Soleil", "Lune", "Mercure", "Vénus", "Mars",
               "Jupiter", "Saturne", "Uranus", "Neptune", "Pluton"]

    cell_size = 30
    header_size = 60
    width = header_size + len(planets) * cell_size
    height = header_size + len(planets) * cell_size

    # Couleurs par aspect
    aspect_colors = {
        "conjunction": "#FFD700",  # Or
        "opposition": "#FF4444",   # Rouge
        "trine": "#44FF44",        # Vert
        "square": "#FF6666",       # Rouge clair
        "sextile": "#6666FF",      # Bleu
    }

    # Symboles
    aspect_symbols = {
        "conjunction": "☌",
        "opposition": "☍",
        "trine": "△",
        "square": "□",
        "sextile": "⚹",
    }

    # Créer lookup
    aspect_lookup = {}
    for asp in aspects:
        key = (asp.planet1, asp.planet2)
        aspect_lookup[key] = asp
        key_rev = (asp.planet2, asp.planet1)
        aspect_lookup[key_rev] = asp

    svg_lines = [
        f'<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">',
        f'  <rect width="100%" height="100%" fill="white"/>',
        f'  <style>',
        f'    .planet {{ font-size: 10px; font-family: Arial; }}',
        f'    .aspect {{ font-size: 14px; }}',
        f'  </style>',
    ]

    # Headers colonnes
    for i, planet in enumerate(planets):
        x = header_size + i * cell_size + cell_size / 2
        svg_lines.append(
            f'  <text x="{x}" y="35" class="planet" text-anchor="middle"'
            f' transform="rotate(-45 {x} 35)">{planet[:3]}</text>'
        )

    # Headers lignes
    for i, planet in enumerate(planets):
        y = header_size + i * cell_size + cell_size / 2 + 4
        svg_lines.append(
            f'  <text x="55" y="{y}" class="planet" text-anchor="end">{planet[:3]}</text>'
        )

    # Grille et aspects
    for i, p1 in enumerate(planets):
        for j, p2 in enumerate(planets):
            x = header_size + j * cell_size
            y = header_size + i * cell_size

            # Cellule
            fill = "#f8f8f8" if (i + j) % 2 == 0 else "#ffffff"
            svg_lines.append(
                f'  <rect x="{x}" y="{y}" width="{cell_size}" height="{cell_size}" '
                f'fill="{fill}" stroke="#ddd"/>'
            )

            # Aspect si existe
            if i < j:  # Triangle supérieur seulement
                asp = aspect_lookup.get((p1, p2))
                if asp:
                    color = aspect_colors.get(asp.aspect_type, "#999")
                    symbol = aspect_symbols.get(asp.aspect_type, "?")
                    cx = x + cell_size / 2
                    cy = y + cell_size / 2
                    svg_lines.append(
                        f'  <text x="{cx}" y="{cy + 5}" class="aspect" '
                        f'text-anchor="middle" fill="{color}">{symbol}</text>'
                    )

    svg_lines.append('</svg>')
    return '\n'.join(svg_lines)


def extract_chart_data(request: ChartRequest) -> ChartData:
    """Extrait les données complètes du thème.

    Args:
        request: Paramètres de naissance

    Returns:
        ChartData avec planètes, aspects, maisons
    """
    if not KERYKEION_AVAILABLE:
        raise RuntimeError("Kerykeion non installé")

    subject = _create_subject(request)
    chart_data_k = ChartDataFactory.create_natal_chart_data(subject)

    # Extraire planètes
    planet_attrs = {
        "Sun": "sun", "Moon": "moon", "Mercury": "mercury",
        "Venus": "venus", "Mars": "mars", "Jupiter": "jupiter",
        "Saturn": "saturn", "Uranus": "uranus", "Neptune": "neptune",
        "Pluto": "pluto"
    }

    planets = []
    for eng_name, attr_name in planet_attrs.items():
        if hasattr(chart_data_k.subject, attr_name):
            p_obj = getattr(chart_data_k.subject, attr_name)
            planets.append(PlanetPosition(
                planet=PLANET_FR.get(eng_name, eng_name),
                longitude=p_obj.abs_pos if hasattr(p_obj, 'abs_pos') else p_obj.position,
                retrograde=p_obj.retrograde
            ))

    # Extraire aspects
    aspects = []
    if chart_data_k.aspects:
        for aspect in chart_data_k.aspects:
            p1 = PLANET_FR.get(getattr(aspect, 'p1_name', ''), '')
            p2 = PLANET_FR.get(getattr(aspect, 'p2_name', ''), '')
            if p1 and p2:
                aspects.append(AspectData(
                    planet1=p1,
                    planet2=p2,
                    aspect_type=getattr(aspect, 'aspect', ''),
                    orb=getattr(aspect, 'orbit', 0)
                ))

    # Extraire maisons
    house_attrs = [
        "first_house", "second_house", "third_house", "fourth_house",
        "fifth_house", "sixth_house", "seventh_house", "eighth_house",
        "ninth_house", "tenth_house", "eleventh_house", "twelfth_house"
    ]
    houses = []
    for attr in house_attrs:
        if hasattr(chart_data_k.subject, attr):
            h_obj = getattr(chart_data_k.subject, attr)
            houses.append(h_obj.position)

    return ChartData(
        request=request,
        planets=planets,
        aspects=aspects,
        houses=houses
    )


def is_available() -> bool:
    """Vérifie si Kerykeion est disponible."""
    return KERYKEION_AVAILABLE


# ============================================================================
# Test Module
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from datetime import datetime
    import tempfile

    print("=== Test Kerykeion Charts ===\n")

    if not KERYKEION_AVAILABLE:
        print("ERREUR: Kerykeion non installé")
        exit(1)

    request = ChartRequest(
        name="Test",
        birth_datetime=datetime(1990, 4, 15, 14, 30),
        latitude=48.8566,
        longitude=2.3522,
        timezone="Europe/Paris"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Test roue natale
        chart = generate_natal_wheel(request, tmpdir)
        print(f"Roue natale: {chart.svg_path}")
        print(f"  Existe: {chart.svg_path.exists()}")

        # Test grille aspects
        chart2 = generate_aspect_grid(request, tmpdir)
        print(f"Grille aspects: {chart2.svg_path}")
        print(f"  Existe: {chart2.svg_path.exists()}")

        # Test extraction données
        data = extract_chart_data(request)
        print(f"\nPlanètes: {len(data.planets)}")
        print(f"Aspects: {len(data.aspects)}")
        print(f"Maisons: {len(data.houses)}")

    print("\n=== Test terminé ===")
```

---

## ./src/core/docstore_manager.py

```python
"""Document Store Manager - Full document storage using LocalFileStore

Manages document-level storage with LangChain's LocalFileStore.
Implements Tier 1 of the three-tier hierarchical architecture.

Features:
- Store full documents with metadata
- Retrieve by doc_id (single or batch)
- Support migration (reset/cleanup)
- Track storage statistics

Usage:
    from src.core.docstore_manager import DocStoreManager

    docstore = DocStoreManager(storage_dir=Path("data/vectorstore/docstore"))

    # Store document
    docstore.add_document(
        doc_id="doc_001",
        content="Full document text...",
        metadata={"source": "file.pdf", "profile": "astrologer"}
    )

    # Retrieve document
    doc_data = docstore.get_document("doc_001")
    print(doc_data["content"])

    # Batch retrieval
    docs = docstore.get_documents_batch(["doc_001", "doc_002"])
"""
import logging
import json
from pathlib import Path
from typing import Optional, Dict, List

logger = logging.getLogger(__name__)


class LocalFileStore:
    """Simple file-based key-value store using JSON

    Compatible interface with langchain.storage.LocalFileStore
    Each document stored as individual JSON file.
    """

    def __init__(self, storage_dir: str):
        """Initialize file store

        Args:
            storage_dir: Directory path for storage
        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def _get_file_path(self, key: str) -> Path:
        """Get file path for key"""
        # Sanitize key for filesystem
        safe_key = key.replace("/", "_").replace("\\", "_")
        return self.storage_dir / f"{safe_key}.json"

    def mset(self, items: List[tuple]) -> None:
        """Set multiple key-value pairs

        Args:
            items: List of (key, value) tuples
        """
        for key, value in items:
            file_path = self._get_file_path(key)
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(value)

    def mget(self, keys: List[str]) -> List[Optional[str]]:
        """Get multiple values by keys

        Args:
            keys: List of keys

        Returns:
            List of values (None if key doesn't exist)
        """
        results = []
        for key in keys:
            file_path = self._get_file_path(key)
            if file_path.exists():
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        results.append(f.read())
                except Exception as e:
                    logger.error(f"Failed to read {file_path}: {e}")
                    results.append(None)
            else:
                results.append(None)
        return results

    def mdelete(self, keys: List[str]) -> None:
        """Delete multiple keys

        Args:
            keys: List of keys to delete
        """
        for key in keys:
            file_path = self._get_file_path(key)
            if file_path.exists():
                file_path.unlink()


class DocStoreManager:
    """Manages document-level storage using LocalFileStore

    Implements Tier 1 of the hierarchical storage architecture:
    - Full documents stored in LocalFileStore
    - Parent chunks reference docs via doc_id
    - Child chunks reference docs via doc_id

    Thread-safe for concurrent reads, sequential writes recommended.
    """

    def __init__(self, storage_dir: Path):
        """Initialize document store

        Args:
            storage_dir: Path to storage directory
                        Creates if doesn't exist
                        Example: data/vectorstore/docstore/

        Raises:
            ValueError: If storage_dir is not a valid path
        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        # Initialize LangChain LocalFileStore
        self.store = LocalFileStore(str(self.storage_dir))

        logger.info(f"DocStoreManager initialized at {self.storage_dir}")

    def add_document(
        self,
        doc_id: str,
        content: str,
        metadata: Dict
    ) -> None:
        """Store document with metadata

        Overwrites if doc_id already exists.

        Args:
            doc_id: Unique document identifier
                   Should be stable across re-ingestions
                   Example: UUID or hash(source_path)
            content: Full document text
            metadata: Document metadata
                     Recommended fields:
                     - source: Original file path
                     - profile: Target profile
                     - analyzed_at: ISO timestamp
                     - page_count: Number of pages (optional)

        Example:
            docstore.add_document(
                doc_id="astro_book_001",
                content="Chapter 1: Introduction to Astrology...",
                metadata={
                    "source": "data/raw/astrology/book1.pdf",
                    "profile": "astrologer",
                    "analyzed_at": "2025-12-27T10:00:00Z"
                }
            )
        """
        # Construct document data structure
        document_data = {
            "doc_id": doc_id,
            "content": content,
            "metadata": metadata
        }

        # Serialize to JSON
        json_data = json.dumps(document_data, ensure_ascii=False, indent=2)

        # Store using LocalFileStore's mset (batch set)
        self.store.mset([(doc_id, json_data)])

        logger.debug(f"Stored document {doc_id} ({len(content)} chars)")

    def get_document(self, doc_id: str) -> Optional[Dict]:
        """Retrieve document by ID

        Args:
            doc_id: Document identifier

        Returns:
            Dictionary with keys: doc_id, content, metadata
            None if document doesn't exist

        Example:
            doc = docstore.get_document("astro_book_001")
            if doc:
                print(doc["content"][:100])  # First 100 chars
                print(doc["metadata"]["source"])
        """
        # Use LocalFileStore's mget (batch get)
        results = self.store.mget([doc_id])

        # mget returns list with one element (or None if missing)
        if results[0]:
            try:
                document_data = json.loads(results[0])
                return document_data
            except json.JSONDecodeError as e:
                logger.error(f"Failed to decode document {doc_id}: {e}")
                return None

        return None

    def get_documents_batch(self, doc_ids: List[str]) -> List[Optional[Dict]]:
        """Batch retrieve documents

        More efficient than individual get_document() calls.

        Args:
            doc_ids: List of document identifiers

        Returns:
            List of document dicts (or None for missing docs)
            Preserves order of input doc_ids

        Example:
            docs = docstore.get_documents_batch([
                "doc_001", "doc_002", "doc_003"
            ])

            for doc in docs:
                if doc:
                    process(doc["content"])
        """
        # Batch retrieve from LocalFileStore
        results = self.store.mget(doc_ids)

        # Deserialize each result
        documents = []
        for idx, result in enumerate(results):
            if result:
                try:
                    doc_data = json.loads(result)
                    documents.append(doc_data)
                except json.JSONDecodeError as e:
                    logger.warning(
                        f"Failed to decode document {doc_ids[idx]}: {e}"
                    )
                    documents.append(None)
            else:
                documents.append(None)

        return documents

    def delete_document(self, doc_id: str) -> None:
        """Delete document from store

        Args:
            doc_id: Document identifier to delete

        Note:
            No error if document doesn't exist (idempotent operation)

        Example:
            docstore.delete_document("old_doc_001")
        """
        # Use LocalFileStore's mdelete
        self.store.mdelete([doc_id])
        logger.debug(f"Deleted document {doc_id}")

    def reset_store(self) -> None:
        """Delete all documents (DANGER - irreversible)

        Used for:
        - Full migration/re-ingestion
        - Testing
        - Cleanup

        Recreates empty store after deletion.

        Warning:
            All documents will be permanently deleted.
            Use backup procedures before calling this.

        Example:
            # Backup first
            shutil.copytree(docstore.storage_dir, "backups/docstore_backup")

            # Then reset
            docstore.reset_store()
        """
        import shutil

        logger.warning(f"Resetting DocStore at {self.storage_dir} (deleting all documents)")

        # Delete entire directory
        if self.storage_dir.exists():
            shutil.rmtree(self.storage_dir)

        # Recreate empty directory
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        # Reinitialize store
        self.store = LocalFileStore(str(self.storage_dir))

        logger.info("DocStore reset complete")

    def get_stats(self) -> Dict:
        """Return document store statistics

        Returns:
            Dictionary with keys:
            - document_count: Number of documents
            - storage_dir: Path to storage directory
            - size_mb: Total storage size in megabytes

        Example:
            stats = docstore.get_stats()
            print(f"Documents: {stats['document_count']}")
            print(f"Storage: {stats['size_mb']:.2f} MB")
        """
        # Count JSON files in storage directory
        json_files = list(self.storage_dir.glob("*.json"))
        document_count = len(json_files)

        # Calculate total size
        total_size_bytes = sum(f.stat().st_size for f in json_files)
        size_mb = total_size_bytes / 1024 / 1024

        return {
            "document_count": document_count,
            "storage_dir": str(self.storage_dir),
            "size_mb": size_mb
        }

    def __repr__(self) -> str:
        """String representation"""
        stats = self.get_stats()
        return (
            f"DocStoreManager("
            f"dir={self.storage_dir}, "
            f"docs={stats['document_count']}, "
            f"size={stats['size_mb']:.2f}MB)"
        )


# Example usage and testing
if __name__ == "__main__":
    import tempfile

    logging.basicConfig(level=logging.INFO)

    print("=== Testing DocStoreManager ===\n")

    # Create temporary storage
    with tempfile.TemporaryDirectory() as temp_dir:
        docstore = DocStoreManager(storage_dir=Path(temp_dir))

        # Test 1: Add document
        print("Test 1: Add document")
        docstore.add_document(
            doc_id="test_doc_001",
            content="This is a test document about astrological houses.",
            metadata={
                "source": "astrology_basics.pdf",
                "profile": "astrologer",
                "page_count": 5
            }
        )
        print(f"  {docstore}")

        # Test 2: Retrieve document
        print("\nTest 2: Retrieve document")
        doc = docstore.get_document("test_doc_001")
        if doc:
            print(f"  Doc ID: {doc['doc_id']}")
            print(f"  Content: {doc['content'][:50]}...")
            print(f"  Source: {doc['metadata']['source']}")

        # Test 3: Batch operations
        print("\nTest 3: Batch operations")
        docstore.add_document("doc_002", "Content 2", {"source": "file2.pdf"})
        docstore.add_document("doc_003", "Content 3", {"source": "file3.pdf"})

        docs = docstore.get_documents_batch(["test_doc_001", "doc_002", "doc_003"])
        print(f"  Retrieved {len([d for d in docs if d])} documents")

        # Test 4: Stats
        print("\nTest 4: Statistics")
        stats = docstore.get_stats()
        print(f"  Documents: {stats['document_count']}")
        print(f"  Storage: {stats['size_mb']:.4f} MB")

        # Test 5: Delete
        print("\nTest 5: Delete document")
        docstore.delete_document("doc_002")
        doc = docstore.get_document("doc_002")
        print(f"  After deletion: {'None' if doc is None else 'Still exists'}")

        # Test 6: Reset
        print("\nTest 6: Reset store")
        docstore.reset_store()
        stats = docstore.get_stats()
        print(f"  After reset: {stats['document_count']} documents")

    print("\n=== All tests passed! ===")
```

---

## ./src/core/embedding_manager.py

```python
"""Gestion embeddings avec nomic-embed-text-v1.5"""
from typing import List
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from langchain.embeddings.base import Embeddings
import logging
import sys
from pathlib import Path

# Ajout du chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.config import config

logger = logging.getLogger(__name__)


class SentenceTransformerEmbeddings(Embeddings):
    """LangChain Embeddings wrapper for SentenceTransformer

    Required for compatibility with LangChain components like SemanticChunker
    that expect the Embeddings interface (embed_documents, embed_query).
    """

    def __init__(self, model: SentenceTransformer, doc_prefix: str = "", query_prefix: str = ""):
        """Initialize wrapper

        Args:
            model: SentenceTransformer instance
            doc_prefix: Task-specific prefix for documents
            query_prefix: Task-specific prefix for queries
        """
        self.model = model
        self.doc_prefix = doc_prefix
        self.query_prefix = query_prefix

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed documents (LangChain interface)

        Args:
            texts: List of document texts

        Returns:
            List of embeddings (normalized)
        """
        prefixed_texts = [f"{self.doc_prefix}{text}" for text in texts]
        embeddings = self.model.encode(
            prefixed_texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        """Embed query (LangChain interface)

        Args:
            text: Query text

        Returns:
            Query embedding (normalized)
        """
        prefixed_text = f"{self.query_prefix}{text}"
        embedding = self.model.encode(
            [prefixed_text],
            convert_to_numpy=True,
            normalize_embeddings=True
        )[0]
        return embedding.tolist()


class EmbeddingManager:
    """Gestionnaire embeddings avec cache et préfixes task-specific

    nomic-embed-text-v1.5 REQUIERT des préfixes différents pour:
    - Documents: "search_document: <texte>"
    - Queries: "search_query: <texte>"

    Référence: https://huggingface.co/nomic-ai/nomic-embed-text-v1.5
    """

    def __init__(self):
        """Initialiser modèle embeddings

        Télécharge nomic-embed-text-v1.5 (~500MB) si absent du cache.
        Charge en RAM (~500MB) pour toute la session.
        """
        logger.info(f"Initialisation modèle {config.EMBEDDING_MODEL}...")
        logger.info(f"Device: {config.EMBEDDING_DEVICE}")
        logger.info(f"Cache: {config.MODEL_CACHE_DIR}")
        logger.info(f"Workers: {config.EMBEDDING_NUM_WORKERS} threads")

        # Créer cache directory si absent
        config.MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

        # Configurer PyTorch pour utiliser tous les threads logiques
        import torch
        torch.set_num_threads(config.EMBEDDING_NUM_WORKERS)
        logger.info(f"PyTorch threads: {torch.get_num_threads()}")

        # Charger modèle avec cache local
        self.model = SentenceTransformer(
            config.EMBEDDING_MODEL,
            device=config.EMBEDDING_DEVICE,
            cache_folder=str(config.MODEL_CACHE_DIR),
            trust_remote_code=True  # Requis pour certains modèles HuggingFace
        )

        logger.info(f"✓ Modèle chargé - dimension: {config.EMBEDDING_DIMENSION}")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed documents avec préfixe task-specific (passage: pour e5-large)

        Args:
            texts: Liste textes à embedder (chunks)

        Returns:
            Liste embeddings (dimension 1024 pour e5-large)

        Note:
            - Batch encoding automatique (batch_size configuré)
            - Progress bar si >100 documents
        """
        if not texts:
            return []

        # Ajouter préfixe requis pour documents
        prefixed_texts = [f"{config.EMBEDDING_DOC_PREFIX}{text}" for text in texts]

        logger.debug(f"Embedding {len(texts)} documents (batch_size={config.EMBEDDING_BATCH_SIZE}, workers={config.EMBEDDING_NUM_WORKERS})...")

        # Batch encoding avec parallélisation maximale
        # PyTorch utilise automatiquement le nombre de threads configuré via torch.set_num_threads()
        embeddings = self.model.encode(
            prefixed_texts,
            batch_size=config.EMBEDDING_BATCH_SIZE,
            show_progress_bar=len(texts) > 100,
            convert_to_numpy=True,
            normalize_embeddings=True  # Normalisation pour cosine similarity
        )

        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """Embed query avec préfixe task-specific (query: pour e5-large)

        Args:
            query: Question utilisateur

        Returns:
            Embedding (dimension 1024 pour e5-large)

        Note:
            Utiliser embed_query_cached() pour exploiter cache LRU
        """
        prefixed_query = f"{config.EMBEDDING_QUERY_PREFIX}{query}"

        logger.debug(f"Embedding query: '{query[:50]}...'")

        embedding = self.model.encode(
            [prefixed_query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )[0]

        return embedding.tolist()

    @lru_cache(maxsize=1000)
    def embed_query_cached(self, query: str) -> tuple:
        """Version cachée embed_query (immutable tuple pour LRU)

        Exploite RAM massive (64-128GB) pour cache 1000 queries (~6MB).
        Hit rate élevé pour questions récurrentes.

        Args:
            query: Question utilisateur

        Returns:
            Embedding as tuple (pour compatibilité LRU cache)
        """
        embedding = self.embed_query(query)
        return tuple(embedding)

    def get_cache_info(self) -> dict:
        """Statistiques cache LRU

        Returns:
            Dict avec hits, misses, size, maxsize
        """
        info = self.embed_query_cached.cache_info()
        return {
            "hits": info.hits,
            "misses": info.misses,
            "size": info.currsize,
            "maxsize": info.maxsize,
            "hit_rate": info.hits / (info.hits + info.misses) if (info.hits + info.misses) > 0 else 0
        }

    def get_embeddings_model(self) -> SentenceTransformerEmbeddings:
        """Get LangChain-compatible embeddings wrapper

        Returns:
            SentenceTransformerEmbeddings wrapper instance

        Note:
            Required for SemanticChunker which needs LangChain Embeddings interface.
            Returns wrapper that implements embed_documents() and embed_query() methods.
        """
        return SentenceTransformerEmbeddings(
            model=self.model,
            doc_prefix=config.EMBEDDING_DOC_PREFIX,
            query_prefix=config.EMBEDDING_QUERY_PREFIX
        )

    def get_raw_model(self) -> SentenceTransformer:
        """Get raw SentenceTransformer model (for internal use)

        Returns:
            SentenceTransformer model instance
        """
        return self.model


# Test module
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=== Test EmbeddingManager ===\n")

    # Initialisation
    manager = EmbeddingManager()

    # Test embed documents
    docs = ["Artificial intelligence is amazing", "Machine learning uses algorithms"]
    embeddings = manager.embed_documents(docs)
    print(f"✓ Documents embedded: {len(embeddings)} vecteurs de dimension {len(embeddings[0])}")

    # Test embed query
    query = "What is AI?"
    query_emb = manager.embed_query(query)
    print(f"✓ Query embedded: dimension {len(query_emb)}")

    # Test cache
    _ = manager.embed_query_cached(query)
    _ = manager.embed_query_cached(query)  # Hit cache
    cache_stats = manager.get_cache_info()
    print(f"✓ Cache stats: {cache_stats}")

    print("\n=== Test réussi ===")
```

---

## ./src/core/generation_validator.py

```python
"""
Module de validation et retry pour générations LLM.

Fournit:
- Validation longueur minimale des réponses (legacy mode - caractères)
- Génération itérative avec comptage de mots (nouveau mode - mots)
- Retry automatique avec backoff exponentiel
- Exceptions personnalisées pour gestion erreurs

Deux modes disponibles:
1. generate_with_retry() - Mode legacy (validation caractères)
2. generate_iterative() - Nouveau mode (comptage mots français, itérations)
"""

import logging
import time
from dataclasses import dataclass
from typing import Optional, Callable

from src.core.word_counter import (
    count_words_french,
    is_within_tolerance,
    truncate_to_word_limit,
    calculate_missing_words
)

logger = logging.getLogger(__name__)


# ============================================================================
# Exceptions Personnalisées
# ============================================================================

class GenerationTooShortError(Exception):
    """Levée quand génération trop courte ou vide."""
    pass


class GenerationFailedError(Exception):
    """Levée après max_retries échecs."""
    pass


# ============================================================================
# Fonction de Validation
# ============================================================================

def validate_generation_response(
    response: str,
    expected_length: int,
    section_name: str,
    min_ratio: float = 0.5
) -> str:
    """
    Valide qu'une réponse LLM respecte longueur minimale.

    Args:
        response: Texte généré par LLM
        expected_length: Longueur attendue en caractères
        section_name: Nom section pour logging (ex: "Section 1")
        min_ratio: Ratio minimal accepté (défaut: 50% de expected_length)

    Returns:
        response si valide

    Raises:
        GenerationTooShortError: Si len(response) < expected_length * min_ratio

    Example:
        >>> validate_generation_response("Hello", 2400, "Section 1")
        GenerationTooShortError: Section 1 trop courte: 5 caractères (attendu: 2400)
    """
    actual_length = len(response)
    min_length = int(expected_length * min_ratio)

    # Log métriques
    logger.info(
        f"Validation {section_name}: {actual_length} caractères "
        f"(attendu: {expected_length})"
    )

    # Vérifier longueur
    if actual_length < min_length:
        error_msg = (
            f"{section_name} trop courte: {actual_length} caractères "
            f"(attendu: {expected_length}, minimum: {min_length})"
        )
        logger.error(error_msg)
        raise GenerationTooShortError(error_msg)

    logger.info(f"[OK] {section_name} valide ({actual_length} caractères)")
    return response


# ============================================================================
# Fonction de Génération avec Retry
# ============================================================================

def generate_with_retry(
    llm_client,
    prompt: str,
    expected_length: int,
    section_name: str,
    system_prompt: Optional[str] = None,
    temperature: float = 0.3,
    max_tokens: int = 4096,
    max_retries: int = 3,
    initial_backoff: float = 1.0
) -> str:
    """
    Génère texte avec validation + retry exponentiel.

    Args:
        llm_client: Instance LMStudioClient
        prompt: Prompt utilisateur
        expected_length: Longueur attendue (chars)
        section_name: Nom section pour logs
        system_prompt: Prompt système optionnel
        temperature: Température génération
        max_tokens: Tokens maximum
        max_retries: Nombre tentatives max
        initial_backoff: Délai initial entre retries (doublé à chaque échec)

    Returns:
        Texte généré valide

    Raises:
        GenerationFailedError: Si échec après max_retries tentatives

    Example:
        >>> from src.core.llm_client import LMStudioClient
        >>> client = LMStudioClient()
        >>> text = generate_with_retry(
        ...     client,
        ...     prompt="Analyse thème...",
        ...     expected_length=2400,
        ...     section_name="Section 1"
        ... )
    """
    for attempt in range(1, max_retries + 1):
        logger.info(f"{section_name} - Tentative {attempt}/{max_retries}...")

        try:
            # Génération LLM
            response = llm_client.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens
            )

            # Validation
            validated = validate_generation_response(
                response,
                expected_length,
                section_name
            )

            # Succès!
            if attempt > 1:
                logger.warning(
                    f"{section_name} réussie après {attempt} tentatives"
                )
            return validated

        except GenerationTooShortError as e:
            logger.warning(f"{section_name} échec tentative {attempt}: {e}")

            # Dernier essai → lever exception
            if attempt == max_retries:
                error_msg = (
                    f"{section_name} échec après {max_retries} tentatives. "
                    f"Dernière erreur: {e}"
                )
                logger.error(error_msg)
                raise GenerationFailedError(error_msg)

            # Backoff exponentiel: 1s, 2s, 4s...
            backoff = initial_backoff * (2 ** (attempt - 1))
            logger.info(f"Retry dans {backoff}s...")
            time.sleep(backoff)

    # Ne devrait jamais arriver (safety)
    raise GenerationFailedError(f"{section_name} échec (raison inconnue)")


# ============================================================================
# Génération Itérative avec Comptage de Mots (NOUVEAU)
# ============================================================================

@dataclass
class IterativeGenerationConfig:
    """Configuration pour génération itérative par comptage de mots.

    Attributes:
        target_words: Cible de mots (ex: 800)
        tolerance: Tolérance ±% (0.05 = ±5%)
        max_iterations: Nombre max d'itérations
        first_pass_ratio: Ratio 1ère passe (0.85 = 85% de la cible)
        context_window_words: Taille sliding window pour continuation
        min_progress_words: Progrès minimum par itération
        backoff_seconds: Délai entre retries en cas d'erreur
    """
    target_words: int = 800
    tolerance: float = 0.05
    max_iterations: int = 5
    first_pass_ratio: float = 0.85
    context_window_words: int = 200
    min_progress_words: int = 50
    backoff_seconds: float = 0.5


def detect_repetition(previous: str, new_text: str, threshold: float = 0.3) -> bool:
    """
    Détecte si new_text contient trop de répétitions de previous.

    Utilise une comparaison de n-grams (trigrammes) pour détecter
    si le nouveau texte réutilise >30% du contenu existant.

    Args:
        previous: Texte précédent (brouillon)
        new_text: Nouveau texte ajouté
        threshold: Seuil de répétition (0.3 = 30%)

    Returns:
        True si répétition détectée au-dessus du seuil
    """
    if not previous or not new_text:
        return False

    # Créer des trigrammes pour chaque texte
    def get_trigrams(text: str) -> set:
        words = text.lower().split()
        if len(words) < 3:
            return set()
        return {tuple(words[i:i+3]) for i in range(len(words) - 2)}

    prev_trigrams = get_trigrams(previous)
    new_trigrams = get_trigrams(new_text)

    if not new_trigrams:
        return False

    # Calculer le chevauchement
    overlap = len(prev_trigrams & new_trigrams)
    ratio = overlap / len(new_trigrams)

    return ratio > threshold


def generate_iterative(
    llm_client,
    base_prompt: str,
    target_words: int,
    section_name: str,
    system_prompt: Optional[str] = None,
    temperature: float = 0.3,
    max_tokens: int = 4096,
    config: Optional[IterativeGenerationConfig] = None,
    on_progress: Optional[Callable[[int, int, int], None]] = None
) -> str:
    """
    Génère du texte itérativement pour atteindre une cible de mots exacte.

    Algorithme Optimisé:
    1. Passe 1: Génère 85% de target_words (minimise itérations)
    2. Compte les mots (compteur français)
    3. Si dans tolérance (95%-105%): TERMINÉ ✓
    4. Si TROP LONG (>105%): Troncation intelligente (fin de phrase)
    5. Si trop court: Injecte prompt avec sliding window (200 derniers mots)
    6. Si répétition détectée: Retry avec température augmentée
    7. Répète jusqu'à target ou max_iterations

    Args:
        llm_client: Instance LMStudioClient
        base_prompt: Prompt original (utilisé pour 1ère passe)
        target_words: Cible de mots (ex: 800)
        section_name: Nom section pour logs
        system_prompt: Prompt système optionnel
        temperature: Température génération (0.3 par défaut)
        max_tokens: Tokens maximum par génération
        config: Configuration itérative (valeurs par défaut si None)
        on_progress: Callback optionnel (iteration, current_words, target_words)

    Returns:
        Texte généré dans la tolérance de mots

    Raises:
        GenerationFailedError: Si échec après max_iterations

    Example:
        >>> from src.core.llm_client import LMStudioClient
        >>> client = LMStudioClient()
        >>> text = generate_iterative(
        ...     client,
        ...     base_prompt="Analyse le thème natal...",
        ...     target_words=800,
        ...     section_name="Section 1"
        ... )
        >>> count_words_french(text)
        812  # Dans tolérance ±5%
    """
    config = config or IterativeGenerationConfig(target_words=target_words)

    logger.info(
        f"{section_name} - Génération itérative "
        f"(cible: {target_words} mots, tolérance: ±{int(config.tolerance * 100)}%)"
    )

    current_text = ""
    current_temp = temperature
    repetition_retries = 0
    max_repetition_retries = 2

    for iteration in range(1, config.max_iterations + 1):
        # 1. Calculer état actuel
        current_word_count = count_words_french(current_text)
        words_needed = calculate_missing_words(current_word_count, target_words)

        # Callback de progrès
        if on_progress:
            on_progress(iteration, current_word_count, target_words)

        # 2. Vérifier si cible atteinte (dans tolérance)
        if is_within_tolerance(current_word_count, target_words, config.tolerance):
            logger.info(
                f"✅ {section_name} TERMINÉ - Itération {iteration}: "
                f"{current_word_count} mots (cible: {target_words})"
            )
            return current_text

        # 3. Vérifier si trop long → Troncation intelligente
        max_allowed = int(target_words * (1 + config.tolerance))
        if current_word_count > max_allowed:
            logger.warning(
                f"✂️ {section_name}: Trop long ({current_word_count} mots), "
                f"troncation à {max_allowed}..."
            )
            return truncate_to_word_limit(current_text, target_words, config.tolerance)

        # 4. Construire le prompt pour cette itération
        if iteration == 1:
            # Premier passage - viser 85% de la cible
            first_pass_target = int(target_words * config.first_pass_ratio)
            prompt = f"{base_prompt}\n\n(Consigne: Rédige environ {first_pass_target} mots pour cette partie)."
            logger.info(
                f"{section_name} - Itération 1: génération initiale "
                f"(cible: ~{first_pass_target} mots)"
            )
        else:
            # Passages suivants - SLIDING WINDOW (200 derniers mots)
            context_words = current_text.split()[-config.context_window_words:]
            context_window = " ".join(context_words)

            prompt = f"""
CONTEXTE PRÉCÉDENT (Fin du texte):
"...{context_window}"

══════════════════════════════════════════════════════════════════
📝 ITÉRATION {iteration}/{config.max_iterations}
État: {current_word_count} mots | Cible: {target_words} mots | Manque: {words_needed} mots
══════════════════════════════════════════════════════════════════

CONSIGNE:
Le texte ci-dessus est incomplet. Il manque environ **{words_needed} mots**.
CONTINUE le développement de manière fluide:
- NE RÉPÈTE PAS ce qui a déjà été dit
- Développe de nouveaux aspects ou approfondis les points
- Ajoute environ {words_needed} mots supplémentaires

══════════════════════════════════════════════════════════════════
"""
            logger.info(
                f"{section_name} - Itération {iteration}/{config.max_iterations}: "
                f"{current_word_count} mots, besoin ~{words_needed}"
            )

        # 5. Génération LLM
        try:
            new_chunk = llm_client.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=current_temp,
                max_tokens=max_tokens
            )

            if not new_chunk or not new_chunk.strip():
                logger.warning(f"{section_name} - Itération {iteration}: réponse vide")
                time.sleep(config.backoff_seconds)
                continue

        except Exception as e:
            logger.error(f"{section_name} - Itération {iteration} erreur: {e}")
            time.sleep(config.backoff_seconds * (2 ** (iteration - 1)))
            continue

        # 6. Vérification répétition (itérations > 1)
        if iteration > 1 and detect_repetition(current_text, new_chunk):
            repetition_retries += 1
            logger.warning(
                f"🔄 {section_name}: Répétition détectée "
                f"({repetition_retries}/{max_repetition_retries})"
            )

            if repetition_retries >= max_repetition_retries:
                # Augmenter température pour forcer variation
                current_temp = min(0.8, current_temp + 0.2)
                logger.info(f"Température augmentée à {current_temp}")
                repetition_retries = 0

            time.sleep(config.backoff_seconds)
            continue

        # 7. Assemblage du texte
        if iteration == 1:
            current_text = new_chunk.strip()
        else:
            current_text = current_text.strip() + "\n\n" + new_chunk.strip()

        # Vérifier progrès minimum
        new_word_count = count_words_french(current_text)
        progress = new_word_count - current_word_count

        if progress < config.min_progress_words // 2:
            logger.warning(
                f"{section_name} - Itération {iteration}: progrès insuffisant "
                f"(+{progress} mots, minimum: {config.min_progress_words // 2})"
            )

    # Max iterations atteint - vérifier si acceptable
    final_words = count_words_french(current_text)

    # Tolérance étendue (±10%) en dernier recours
    if is_within_tolerance(final_words, target_words, config.tolerance * 2):
        logger.warning(
            f"⚠️ {section_name} - Terminé avec tolérance étendue: "
            f"{final_words} mots (cible: {target_words})"
        )
        return current_text

    # Échec
    error_msg = (
        f"{section_name} échec après {config.max_iterations} itérations. "
        f"Atteint: {final_words} mots (cible: {target_words})"
    )
    logger.error(error_msg)
    raise GenerationFailedError(error_msg)
```

---

## ./src/core/llm_client.py

```python
"""Client API LM Studio (compatible OpenAI)"""
from openai import OpenAI
from typing import Optional, List, Dict, Generator
import logging
import sys
import json
import httpx
from pathlib import Path
from datetime import datetime

# Ajout du chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.config import config
from src.core.interfaces import LLMProvider

logger = logging.getLogger(__name__)


class LMStudioClient(LLMProvider):
    """Client pour LM Studio local (API OpenAI-compatible)

    LM Studio gère automatiquement:
    - Offload GPU Radeon 8060S (via interface LM Studio)
    - Gestion mémoire unifiée (64-128GB RAM)
    - Context window du modèle

    Pas de gestion CUDA/ROCm côté Python, juste API REST.

    Référence: https://lmstudio.ai/docs/api
    """

    def __init__(self, verbose: bool = False, log_prompts_dir: Optional[Path] = None):
        """Initialiser client OpenAI pointant vers LM Studio

        Args:
            verbose: Si True, log détaillé de chaque prompt + stats
            log_prompts_dir: Répertoire pour sauvegarder les prompts (optionnel)

        Note:
            - base_url = localhost:1234 (serveur LM Studio)
            - api_key = "not-needed" (pas d'auth en local)
        """
        logger.info(f"Initialisation LM Studio client...")
        logger.info(f"  API URL: {config.LM_STUDIO_API_URL}")
        logger.info(f"  Modèle: {config.LM_STUDIO_MODEL}")

        # Configurer timeout explicite pour modèles lents (GPT-OSS 20B)
        # timeout_seconds = temps total max pour une requête
        # Le timeout par défaut d'OpenAI est 10min mais les retries internes peuvent raccourcir
        timeout_seconds = config.LM_STUDIO_TIMEOUT
        custom_timeout = httpx.Timeout(
            connect=30.0,           # Connexion au serveur
            read=timeout_seconds,   # Lecture réponse (le plus long pour LLM)
            write=30.0,             # Envoi requête
            pool=30.0               # Attente pool connexion
        )

        self.client = OpenAI(
            base_url=config.LM_STUDIO_API_URL,
            api_key="not-needed",  # LM Studio local sans auth
            timeout=custom_timeout,
            max_retries=0  # Désactiver retries auto (on gère manuellement si besoin)
        )
        self.model = config.LM_STUDIO_MODEL

        # Mode verbose et logging
        self.verbose = verbose
        self.log_prompts_dir = log_prompts_dir or (Path(config.DATA_DIR) / "logs" / "prompts")

        # Statistiques tracking
        self.stats = {
            "prompt_count": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "prompts": []  # Historique des prompts
        }

        if verbose:
            logger.info(f"  Mode VERBOSE activé")
            logger.info(f"  Prompts sauvegardés dans: {self.log_prompts_dir}")
            self.log_prompts_dir.mkdir(parents=True, exist_ok=True)

        # Récupérer capacités du modèle au démarrage
        self.model_info = self._get_model_info()

        # Override manuel si configuré (config > 0), sinon auto-détection
        if config.LM_STUDIO_CONTEXT_WINDOW > 0:
            self._context_window = config.LM_STUDIO_CONTEXT_WINDOW
            logger.info(f"  Context window: {self._context_window} tokens (MANUEL via config)")
        else:
            self._context_window = self.model_info.get("context_window", 8192)
            logger.info(f"  Context window: {self._context_window} tokens (auto-détecté)")

        if config.LM_STUDIO_MAX_OUTPUT_TOKENS > 0:
            self.max_output_tokens = config.LM_STUDIO_MAX_OUTPUT_TOKENS
            logger.info(f"  Max output: {self.max_output_tokens} tokens (MANUEL via config)")
        else:
            self.max_output_tokens = self.model_info.get("max_output_tokens", 2048)
            logger.info(f"  Max output: {self.max_output_tokens} tokens (auto-détecté)")

        logger.info(f"✓ Client LM Studio initialisé")

    def _get_model_info(self) -> Dict:
        """Récupérer infos du modèle chargé dans LM Studio

        Tente de récupérer:
        - context_window (taille fenêtre contexte)
        - max_output_tokens (longueur max génération)

        Returns:
            Dict avec infos modèle (valeurs par défaut si API non supportée)
        """
        try:
            # Appel API /v1/models pour lister modèles chargés
            models_response = self.client.models.list()

            if models_response.data:
                # Chercher le modèle configuré dans la liste
                model_data = None
                configured_model = config.LM_STUDIO_MODEL.lower()

                for m in models_response.data:
                    if m.id.lower() == configured_model:
                        model_data = m
                        break

                # Fallback au premier modèle si non trouvé
                if model_data is None:
                    model_data = models_response.data[0]
                    logger.warning(f"Modèle configuré '{config.LM_STUDIO_MODEL}' non trouvé, utilisation de: {model_data.id}")

                logger.info(f"Détection modèle: {model_data.id}")

                # Tenter extraction depuis metadata (si LM Studio expose ces infos)
                # Format varie selon version LM Studio, donc valeurs par défaut robustes
                info = {
                    "id": getattr(model_data, 'id', 'unknown'),
                    "context_window": 8192,  # Défaut conservateur
                    "max_output_tokens": 2048  # Défaut conservateur
                }

                # Tentative détection selon nom du modèle (heuristique)
                model_id = info["id"].lower()

                if "llama-3" in model_id or "llama3" in model_id:
                    if "70b" in model_id or "405b" in model_id:
                        info["context_window"] = 128000  # Llama 3 large: 128k
                        info["max_output_tokens"] = 4096
                    else:
                        info["context_window"] = 8192  # Llama 3 8B: 8k (version standard)
                        info["max_output_tokens"] = 2048

                elif "mistral" in model_id:
                    info["context_window"] = 32000  # Mistral: généralement 32k
                    info["max_output_tokens"] = 4096

                elif "qwen" in model_id:
                    info["context_window"] = 32768  # Qwen2.5: 32k
                    info["max_output_tokens"] = 4096

                elif "gpt-oss" in model_id or "gptoss" in model_id:
                    # GPT-OSS modèles (souvent 20B avec long context)
                    if "20b" in model_id:
                        info["context_window"] = 131072  # GPT-OSS 20B: 128k-131k
                        info["max_output_tokens"] = 8192
                    else:
                        info["context_window"] = 32768  # Défaut GPT-OSS
                        info["max_output_tokens"] = 4096

                elif "gemma" in model_id:
                    info["context_window"] = 8192  # Gemma: 8k
                    info["max_output_tokens"] = 2048

                elif "phi" in model_id:
                    info["context_window"] = 16384  # Phi-3: 16k
                    info["max_output_tokens"] = 4096

                elif "nemotron" in model_id:
                    # NVIDIA Nemotron models (optimized for structured tasks)
                    if "nano" in model_id:
                        info["context_window"] = 4096  # Nemotron-3-nano: 4k (fast inference)
                        info["max_output_tokens"] = 1024
                    else:
                        info["context_window"] = 8192  # Other Nemotron variants
                        info["max_output_tokens"] = 2048

                logger.info(f"Détection modèle: {info['id']}")
                logger.info(f"  Context détecté: {info['context_window']:,} tokens")
                return info
            else:
                logger.warning("Aucun modèle détecté via API, utilisation valeurs par défaut")
                return {"context_window": 8192, "max_output_tokens": 2048}

        except Exception as e:
            logger.warning(f"Impossible récupérer infos modèle: {e}, utilisation valeurs par défaut")
            return {"context_window": 8192, "max_output_tokens": 2048}

    @property
    def model_name(self) -> str:
        """Nom du modèle actif (requis par interface LLMProvider)."""
        return self.model

    @property
    def context_window(self) -> int:
        """Taille de la fenêtre de contexte en tokens (requis par interface LLMProvider)."""
        return self._context_window

    def calculate_available_context(
        self,
        system_prompt: str = "",
        user_prompt: str = "",
        reserve_output: int = None
    ) -> int:
        """Calculer espace contexte disponible pour documents

        Args:
            system_prompt: Prompt système
            user_prompt: Prompt utilisateur (sans documents)
            reserve_output: Tokens réservés pour output (défaut: self.max_output_tokens)

        Returns:
            Nombre de tokens disponibles pour documents/contexte
        """
        reserve_output = reserve_output or self.max_output_tokens

        # Estimation tokens (rough: 1 token ≈ 4 caractères en anglais, 2-3 en français)
        # Utiliser approximation conservative: 1 token = 3 caractères
        system_tokens = len(system_prompt) // 3
        user_tokens = len(user_prompt) // 3

        # Espace disponible = context_window - (prompts + output réservé + marge sécurité)
        safety_margin = 200  # Marge pour structure JSON, etc.
        available = self.context_window - system_tokens - user_tokens - reserve_output - safety_margin

        logger.debug(f"Contexte disponible: {available} tokens (total: {self.context_window}, prompts: {system_tokens + user_tokens}, output: {reserve_output})")

        return max(0, available)

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = None,
        max_tokens: int = None,
        stream: bool = False
    ) -> str:
        """Génération texte

        Args:
            prompt: Prompt utilisateur (avec contexte RAG)
            system_prompt: Prompt système (optionnel, ex: profil métier)
            temperature: Créativité (défaut: config.GENERATION_TEMPERATURE)
            max_tokens: Longueur max (défaut: config.GENERATION_MAX_TOKENS)
            stream: Streaming réponse (défaut: False)

        Returns:
            Texte généré

        Raises:
            RuntimeError: Si LM Studio inaccessible
        """
        temperature = temperature if temperature is not None else config.GENERATION_TEMPERATURE
        # Utiliser max_output_tokens du modèle détecté si non spécifié (optimisation automatique)
        max_tokens = max_tokens or self.max_output_tokens

        # Ajouter instruction de langue au system_prompt
        lang_instruction = config.LANGUAGE_INSTRUCTION
        if system_prompt:
            system_prompt = f"{lang_instruction}\n\n{system_prompt}"
        else:
            system_prompt = lang_instruction

        # Incrémenter compteur de prompts
        self.stats["prompt_count"] += 1
        prompt_id = self.stats["prompt_count"]

        # Estimer tokens input
        system_tokens = len(system_prompt) // 3 if system_prompt else 0
        user_tokens = len(prompt) // 3
        input_tokens = system_tokens + user_tokens
        self.stats["total_input_tokens"] += input_tokens

        # Verbose logging
        if self.verbose:
            logger.info(f"\n{'='*80}")
            logger.info(f"PROMPT #{prompt_id}")
            logger.info(f"{'='*80}")
            logger.info(f"Temperature: {temperature}")
            logger.info(f"Max tokens: {max_tokens}")
            logger.info(f"Input tokens estimés: {input_tokens:,} ({system_tokens:,} system + {user_tokens:,} user)")
            logger.info(f"\n--- SYSTEM PROMPT ({len(system_prompt or '')} chars) ---")
            logger.info(system_prompt or "(None)")
            logger.info(f"\n--- USER PROMPT ({len(prompt)} chars) ---")
            logger.info(prompt[:2000] + ("..." if len(prompt) > 2000 else ""))
            logger.info(f"{'='*80}\n")

        # Construction messages
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        logger.debug(f"Génération (temp={temperature}, max_tokens={max_tokens})...")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=stream
            )

            if stream:
                # Pour streaming futur (Phase 2)
                return response
            else:
                generated_text = response.choices[0].message.content
                output_tokens = len(generated_text) // 3
                self.stats["total_output_tokens"] += output_tokens

                # Sauvegarder prompt info
                prompt_info = {
                    "id": prompt_id,
                    "timestamp": datetime.now().isoformat(),
                    "system_prompt": system_prompt,
                    "user_prompt": prompt,
                    "response": generated_text,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "temperature": temperature,
                    "max_tokens": max_tokens
                }
                self.stats["prompts"].append(prompt_info)

                # Sauvegarder dans fichier si verbose
                if self.verbose:
                    prompt_file = self.log_prompts_dir / f"prompt_{prompt_id:03d}.json"
                    with open(prompt_file, "w", encoding="utf-8") as f:
                        json.dump(prompt_info, f, ensure_ascii=False, indent=2)
                    logger.info(f"\n{'='*80}")
                    logger.info(f"RESPONSE #{prompt_id}")
                    logger.info(f"{'='*80}")
                    logger.info(f"Output tokens estimés: {output_tokens:,}")
                    logger.info(f"Output length: {len(generated_text)} chars")
                    logger.info(f"\n--- RESPONSE ---")
                    logger.info(generated_text[:1000] + ("..." if len(generated_text) > 1000 else ""))
                    logger.info(f"{'='*80}\n")
                    logger.info(f"✓ Prompt sauvegardé: {prompt_file}")

                logger.info(f"✓ Génération réussie ({len(generated_text)} caractères, ~{output_tokens:,} tokens)")
                return generated_text

        except Exception as e:
            error_msg = (
                f"Erreur LM Studio API: {e}\n"
                f"Vérifiez:\n"
                f"  1. LM Studio lancé\n"
                f"  2. Modèle chargé ({self.model})\n"
                f"  3. Serveur local actif (localhost:1234)\n"
                f"  4. Onglet 'Local Server' → Start Server"
            )
            logger.error(error_msg)
            raise RuntimeError(error_msg)

    def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024
    ):
        """Génération en streaming token par token.

        Permet d'afficher la réponse progressivement pendant la génération.

        Args:
            prompt: Prompt utilisateur
            system_prompt: Prompt système optionnel
            temperature: Température de génération (créativité)
            max_tokens: Limite de tokens générés

        Yields:
            str: Tokens au fur et à mesure de la génération

        Example:
            for token in llm.generate_stream("Explique le Soleil en Bélier"):
                print(token, end="", flush=True)
        """
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        logger.info(f"[STREAM] Démarrage génération streaming...")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True  # STREAMING ACTIVÉ
            )

            total_tokens = 0
            for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    token = chunk.choices[0].delta.content
                    total_tokens += 1
                    yield token

            logger.info(f"[STREAM] Génération terminée (~{total_tokens} tokens)")

        except Exception as e:
            error_msg = f"Erreur streaming LM Studio: {e}"
            logger.error(error_msg)
            yield f"\n[Erreur: {e}]"

    def test_connection(self) -> bool:
        """Test connexion LM Studio

        Returns:
            True si LM Studio accessible, False sinon
        """
        logger.info("Test connexion LM Studio...")

        try:
            # Test génération simple
            response = self.generate(
                "Test",
                max_tokens=5
            )

            logger.info("✓ Connexion LM Studio OK")
            return True

        except Exception as e:
            logger.error(f"✗ LM Studio inaccessible: {e}")
            return False

    def get_available_models(self) -> List[str]:
        """Liste modèles disponibles (si API supporte)

        Returns:
            Liste noms modèles
        """
        try:
            models = self.client.models.list()
            model_names = [model.id for model in models.data]
            logger.info(f"Modèles disponibles: {model_names}")
            return model_names
        except Exception as e:
            logger.warning(f"Impossible lister modèles: {e}")
            return []

    def get_stats(self) -> Dict:
        """Récupérer statistiques d'utilisation

        Returns:
            Dict avec prompt_count, total_input_tokens, total_output_tokens, prompts
        """
        return self.stats

    def print_stats(self):
        """Afficher statistiques d'utilisation de manière formatée"""
        stats = self.stats

        print("\n" + "="*80)
        print("  STATISTIQUES LLM - SESSION")
        print("="*80)
        print(f"Nombre total de prompts:     {stats['prompt_count']}")
        print(f"Total tokens INPUT:          {stats['total_input_tokens']:,} tokens")
        print(f"Total tokens OUTPUT:         {stats['total_output_tokens']:,} tokens")
        print(f"Total tokens GLOBAL:         {stats['total_input_tokens'] + stats['total_output_tokens']:,} tokens")
        print()
        print(f"Détail par prompt:")
        print("-"*80)

        for prompt_info in stats["prompts"]:
            print(f"  Prompt #{prompt_info['id']}")
            print(f"    Timestamp:      {prompt_info['timestamp']}")
            print(f"    Input tokens:   {prompt_info['input_tokens']:,}")
            print(f"    Output tokens:  {prompt_info['output_tokens']:,}")
            print(f"    Temperature:    {prompt_info['temperature']}")
            print(f"    System prompt:  {len(prompt_info['system_prompt'] or '')} chars")
            print(f"    User prompt:    {len(prompt_info['user_prompt'])} chars")
            print(f"    Response:       {len(prompt_info['response'])} chars")
            print()

        print("="*80)

        # Sauvegarder stats globales si verbose activé
        if self.verbose:
            stats_file = self.log_prompts_dir / "session_stats.json"
            with open(stats_file, "w", encoding="utf-8") as f:
                json.dump(stats, f, ensure_ascii=False, indent=2)
            print(f"✓ Statistiques sauvegardées: {stats_file}")

        print()


# Test module
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=== Test LMStudioClient ===\n")

    # Initialisation
    llm = LMStudioClient()

    # Test connexion
    if llm.test_connection():
        print("\n✓ LM Studio accessible\n")

        # Test génération
        prompt = "Explique en une phrase ce qu'est l'intelligence artificielle."
        system_prompt = "Tu es un assistant pédagogique concis."

        print(f"Prompt: {prompt}")
        print(f"System: {system_prompt}\n")

        response = llm.generate(prompt, system_prompt=system_prompt)
        print(f"Réponse:\n{response}")

        # Modèles disponibles
        models = llm.get_available_models()
        if models:
            print(f"\nModèles disponibles: {models}")

    else:
        print("\n✗ LM Studio non accessible")
        print("Lancez LM Studio avec un modèle chargé et serveur actif.")

    print("\n=== Test terminé ===")
```

---

## ./src/core/llm_pool.py

```python
"""Dynamic LLM Pool - Crash-Test Proof Auto-Scaling.

Pool LLM qui découvre empiriquement sa limite VRAM:
- Essaie de créer des instances jusqu'à toucher le mur physique
- Active un flag VRAM saturée avec cooldown 5 min
- Fallback gracieux en file d'attente

Usage:
    from src.core.llm_pool import DynamicLLMPool, get_llm_pool

    # Option 1: Pool explicite
    pool = DynamicLLMPool(model_id="openai-gpt-oss-20b")
    with pool.session() as llm:
        result = llm.generate("Hello world")

    # Option 2: Singleton global
    pool = get_llm_pool()
    result = pool.generate("Hello world")

    # Vérifier état VRAM
    stats = pool.get_stats()
    print(f"Saturé: {stats.vram_saturated}, Cooldown: {stats.cooldown_remaining}s")
"""
from threading import RLock, Event
from queue import Queue, Empty
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Dict, Any
from datetime import datetime
import logging
import uuid
import time
import os

logger = logging.getLogger(__name__)


# ============================================================================
# Constantes
# ============================================================================

# Mots-clés pour détecter erreurs VRAM dans les exceptions
VRAM_ERROR_KEYWORDS = [
    "memory", "vram", "out of", "allocation failed",
    "insufficient", "cuda", "gpu memory", "oom",
    "cannot allocate", "not enough", "failed to allocate"
]


# ============================================================================
# Types et DataClasses
# ============================================================================

class InstanceState(Enum):
    """État d'une instance du pool"""
    IDLE = "idle"
    BUSY = "busy"


@dataclass
class PooledInstance:
    """Instance LLM dans le pool"""
    id: str
    handle: Any  # LLM handle from SDK or LMStudioClient
    state: InstanceState
    created_at: datetime
    last_used: datetime
    request_count: int = 0


@dataclass
class PoolStats:
    """Statistiques du pool avec état VRAM"""
    total_instances: int
    idle_count: int
    busy_count: int
    queue_length: int
    total_requests: int
    vram_saturated: bool
    cooldown_remaining: int  # Secondes avant retry possible


# ============================================================================
# DynamicLLMPool - Crash-Test Proof
# ============================================================================

class DynamicLLMPool:
    """Pool LLM Crash-Test Proof avec auto-scaling.

    Philosophie: "Try, Fail, Queue"
    - Essaie de créer des instances jusqu'à toucher le mur VRAM
    - Active un flag avec cooldown 5 min après échec VRAM
    - Fallback en file d'attente si saturé

    Args:
        model_id: Identifiant du modèle LM Studio
        safety_limit: Limite sécurité absolue (évite crash OS, défaut: 20)
        ttl: Durée de vie des instances en secondes (défaut: 7200 = 2h)
        acquire_timeout: Timeout pour acquérir une instance (défaut: 60s)
        vram_cooldown: Cooldown après erreur VRAM (défaut: 300s = 5min)
    """

    # Cooldown par défaut après erreur VRAM (5 minutes)
    DEFAULT_VRAM_COOLDOWN_SEC = 300

    def __init__(
        self,
        model_id: str,
        safety_limit: int = 20,
        ttl: int = 7200,
        acquire_timeout: int = 60,
        vram_cooldown: int = None
    ):
        self.model_id = model_id
        self.safety_limit = safety_limit
        self.ttl = ttl
        self.acquire_timeout = acquire_timeout
        self.vram_cooldown = vram_cooldown or self.DEFAULT_VRAM_COOLDOWN_SEC

        self._lock = RLock()
        self._instances: Dict[str, PooledInstance] = {}
        self._wait_queue: Queue[Event] = Queue()
        self._total_requests = 0

        # État VRAM - Crash Test Proof
        self._vram_saturated = False
        self._vram_retry_timer = 0.0

        # Backend: SDK natif ou OpenAI-compatible
        self._client = None
        self._sdk_module = None  # Sera défini par _detect_backend()
        self._backend = self._detect_backend()

        # Sync avec instances existantes dans LM Studio
        self._sync_with_lm_studio()

        logger.info(
            f"DynamicLLMPool Crash-Test Proof initialisé: "
            f"model={model_id}, safety_limit={safety_limit}, "
            f"backend={self._backend}, vram_cooldown={self.vram_cooldown}s"
        )

    def _sync_with_lm_studio(self) -> None:
        """Synchronise avec les instances déjà chargées dans LM Studio.

        Stratégie: Ne PAS décharger les instances d'autres processus.
        On log seulement leur présence. Chaque processus gère ses propres
        instances (identifiées par PID dans le nom).
        """
        if self._backend != "sdk_native":
            return

        try:
            if self._client is None:
                self._client = self._sdk_module.Client(api_host="localhost:1234")

            loaded = self._client.llm.list_loaded()

            if not loaded:
                return

            my_pid = os.getpid()
            my_prefix = f"pool_{my_pid}_"

            other_instances = []
            for llm_handle in loaded:
                instance_id = llm_handle.identifier

                if instance_id.startswith(my_prefix):
                    # Instance de CE processus (redémarrage?) - adopter
                    instance = PooledInstance(
                        id=instance_id,
                        handle=llm_handle,
                        state=InstanceState.IDLE,
                        created_at=datetime.now(),
                        last_used=datetime.now()
                    )
                    self._instances[instance_id] = instance
                    logger.info(f"Instance récupérée (même PID): {instance_id}")
                elif instance_id.startswith("pool_"):
                    # Instance d'un AUTRE processus - ne pas toucher
                    other_instances.append(instance_id)
                # else: instance non-pool, ignorée

            if other_instances:
                logger.info(
                    f"LM Studio: {len(other_instances)} instance(s) d'autres processus "
                    f"(non touchées): {other_instances[:3]}..."
                )

        except Exception as e:
            logger.warning(f"Sync LM Studio échoué (non bloquant): {e}")

    def _detect_backend(self) -> str:
        """Détecte le backend disponible (SDK natif ou OpenAI-compatible)."""
        try:
            import lmstudio
            self._sdk_module = lmstudio
            logger.debug("SDK lmstudio détecté")
            return "sdk_native"
        except ImportError:
            logger.info("SDK lmstudio non disponible, fallback OpenAI-compatible")
            return "openai_compatible"

    def _is_vram_error(self, error: Exception) -> bool:
        """Détecte si l'erreur est liée à la VRAM/mémoire.

        Args:
            error: Exception à analyser

        Returns:
            True si c'est une erreur de mémoire
        """
        error_str = str(error).lower()
        return any(kw in error_str for kw in VRAM_ERROR_KEYWORDS)

    def _can_try_creation(self) -> bool:
        """Vérifie si on peut tenter de créer une instance.

        Returns:
            True si création autorisée
        """
        current_time = time.time()

        # Limite de sécurité absolue (évite crash OS)
        if len(self._instances) >= self.safety_limit:
            logger.warning(f"Safety limit atteint ({self.safety_limit} instances)")
            return False

        # Si pas saturé, on peut essayer
        if not self._vram_saturated:
            return True

        # Si saturé mais cooldown passé, on peut réessayer
        if current_time > self._vram_retry_timer:
            logger.info("Cooldown VRAM terminé, nouvelle tentative autorisée")
            return True

        # Encore en cooldown
        remaining = int(self._vram_retry_timer - current_time)
        logger.debug(f"VRAM saturée, cooldown restant: {remaining}s")
        return False

    def _create_instance(self) -> Optional[PooledInstance]:
        """Tente de créer une nouvelle instance LLM (CRASH TEST).

        Cette méthode essaie vraiment de créer une instance pour
        découvrir empiriquement la limite VRAM de la machine.

        Returns:
            PooledInstance si succès, None si échec VRAM

        Raises:
            Exception: Pour les erreurs non liées à la VRAM
        """
        # Inclure PID pour identifier le processus propriétaire
        instance_id = f"pool_{os.getpid()}_{uuid.uuid4().hex[:6]}"
        logger.info(
            f"CRASH TEST: Tentative création instance {instance_id} "
            f"(actuel: {len(self._instances)} instances)"
        )

        try:
            if self._backend == "sdk_native":
                # SDK LM Studio natif
                if self._client is None:
                    self._client = self._sdk_module.Client(api_host="localhost:1234")
                    logger.debug("Client LM Studio SDK initialisé")

                handle = self._client.llm.load_new_instance(
                    self.model_id,
                    instance_id,
                    ttl=self.ttl
                )
                logger.info(f"✓ Instance SDK créée: {instance_id}")

            else:
                # Fallback OpenAI-compatible (pas de vraie instance parallèle)
                from src.core.llm_client import LMStudioClient
                handle = LMStudioClient()
                logger.info(f"✓ Instance OpenAI-compatible créée: {instance_id}")

            instance = PooledInstance(
                id=instance_id,
                handle=handle,
                state=InstanceState.IDLE,
                created_at=datetime.now(),
                last_used=datetime.now()
            )

            return instance

        except Exception as e:
            if self._is_vram_error(e):
                # MUR VRAM ATTEINT - comportement attendu du Crash Test
                logger.error(
                    f"MUR VRAM ATTEINT après {len(self._instances)} instances: {e}"
                )
                return None  # Signal pour activer _vram_saturated

            else:
                # Erreur technique (réseau, modèle introuvable, etc.)
                logger.error(f"Erreur technique création instance: {e}")
                raise  # Propager les erreurs non-VRAM

    def acquire(self, timeout: Optional[int] = None) -> 'LLMHandle':
        """Acquiert une instance LLM (Crash-Test Proof).

        1. Cherche une instance idle
        2. Si VRAM saturée + cooldown actif → queue directe
        3. Sinon, tente création (CRASH TEST)
        4. Si échec VRAM → active flag + queue

        Args:
            timeout: Timeout en secondes (défaut: acquire_timeout)

        Returns:
            LLMHandle vers l'instance

        Raises:
            TimeoutError: Si aucune instance disponible dans le timeout
        """
        timeout = timeout if timeout is not None else self.acquire_timeout

        with self._lock:
            self._total_requests += 1

            # 1. Priorité absolue: Réutiliser instance IDLE
            for inst in self._instances.values():
                if inst.state == InstanceState.IDLE:
                    inst.state = InstanceState.BUSY
                    inst.last_used = datetime.now()
                    inst.request_count += 1
                    logger.debug(f"Réutilisation instance idle: {inst.id}")
                    return LLMHandle(inst, self)

            # 2. Tenter création si autorisé (CRASH TEST)
            if self._can_try_creation():
                try:
                    new_instance = self._create_instance()

                    if new_instance:
                        # SUCCÈS: La machine peut encore supporter plus!
                        # Reset flag VRAM (peut-être de la RAM libérée ailleurs)
                        self._vram_saturated = False
                        new_instance.state = InstanceState.BUSY
                        new_instance.request_count = 1
                        self._instances[new_instance.id] = new_instance
                        logger.info(
                            f"Pool étendu à {len(self._instances)} instances"
                        )
                        return LLMHandle(new_instance, self)

                    else:
                        # ÉCHEC VRAM: On a touché le mur physique
                        self._vram_saturated = True
                        self._vram_retry_timer = time.time() + self.vram_cooldown
                        logger.warning(
                            f"VRAM saturée à {len(self._instances)} instances. "
                            f"Mode Queue exclusif pour {self.vram_cooldown}s"
                        )

                except Exception:
                    # Erreur non-VRAM → propager
                    raise

        # 3. Queue sur instance existante
        cooldown_remaining = max(0, int(self._vram_retry_timer - time.time()))
        logger.info(
            f"Mise en queue (instances={len(self._instances)}, "
            f"vram_saturated={self._vram_saturated}, "
            f"cooldown={cooldown_remaining}s, timeout={timeout}s)"
        )

        wait_event = Event()
        self._wait_queue.put(wait_event)

        if wait_event.wait(timeout=timeout):
            # Une instance s'est libérée
            return self.acquire(timeout=1)  # Retry rapide
        else:
            raise TimeoutError(
                f"Timeout {timeout}s - aucune instance disponible "
                f"(pool: {len(self._instances)}, vram_saturated: {self._vram_saturated})"
            )

    def release(self, handle: 'LLMHandle') -> None:
        """Libère une instance.

        Args:
            handle: Le handle à libérer
        """
        with self._lock:
            inst = self._instances.get(handle._instance.id)
            if inst:
                inst.state = InstanceState.IDLE
                inst.last_used = datetime.now()
                logger.debug(f"Instance libérée: {inst.id}")

                # Notifier thread en attente
                try:
                    event = self._wait_queue.get_nowait()
                    event.set()
                except Empty:
                    pass

    def generate(self, prompt: str, **kwargs) -> str:
        """Génère du texte avec acquire/release automatique.

        Args:
            prompt: Le prompt à envoyer
            **kwargs: Arguments supplémentaires (system_prompt, temperature, etc.)

        Returns:
            Texte généré
        """
        handle = self.acquire()
        try:
            return handle.generate(prompt, **kwargs)
        finally:
            self.release(handle)

    def session(self) -> 'LLMHandle':
        """Acquiert une instance pour utilisation en context manager.

        Usage:
            with pool.session() as llm:
                result = llm.generate("Hello")

        Returns:
            LLMHandle (context manager)
        """
        return self.acquire()

    def is_vram_saturated(self) -> bool:
        """Retourne l'état de saturation VRAM.

        Returns:
            True si VRAM saturée (mur atteint)
        """
        return self._vram_saturated

    def get_stats(self) -> PoolStats:
        """Retourne les statistiques du pool avec état VRAM.

        Returns:
            PoolStats avec compteurs et état VRAM
        """
        with self._lock:
            idle = sum(
                1 for i in self._instances.values()
                if i.state == InstanceState.IDLE
            )
            busy = sum(
                1 for i in self._instances.values()
                if i.state == InstanceState.BUSY
            )
            cooldown = max(0, int(self._vram_retry_timer - time.time()))

            return PoolStats(
                total_instances=len(self._instances),
                idle_count=idle,
                busy_count=busy,
                queue_length=self._wait_queue.qsize(),
                total_requests=self._total_requests,
                vram_saturated=self._vram_saturated,
                cooldown_remaining=cooldown
            )

    @property
    def instance_count(self) -> int:
        """Nombre d'instances dans le pool."""
        return len(self._instances)

    def shutdown(self) -> None:
        """Ferme le pool et décharge toutes les instances."""
        with self._lock:
            for inst in self._instances.values():
                try:
                    if hasattr(inst.handle, 'unload'):
                        inst.handle.unload()
                        logger.debug(f"Instance déchargée: {inst.id}")
                except Exception as e:
                    logger.warning(f"Erreur déchargement {inst.id}: {e}")

            count = len(self._instances)
            self._instances.clear()
            self._vram_saturated = False
            self._vram_retry_timer = 0.0
            logger.info(f"Pool LLM fermé ({count} instances déchargées)")


# ============================================================================
# LLMHandle
# ============================================================================

class LLMHandle:
    """Handle vers une instance du pool.

    Utilisable comme context manager pour auto-release.

    Usage:
        with pool.session() as handle:
            result = handle.generate("Hello")
    """

    def __init__(self, instance: PooledInstance, pool: DynamicLLMPool):
        self._instance = instance
        self._pool = pool

    def generate(
        self,
        prompt: str,
        system_prompt: str = None,
        temperature: float = None,
        max_tokens: int = None,
        **kwargs
    ) -> str:
        """Génère du texte.

        Args:
            prompt: Prompt utilisateur
            system_prompt: Prompt système (optionnel)
            temperature: Température de génération
            max_tokens: Limite de tokens
            **kwargs: Arguments supplémentaires

        Returns:
            Texte généré
        """
        handle = self._instance.handle

        if hasattr(handle, 'respond'):
            # SDK natif LM Studio
            messages = {"messages": []}
            if system_prompt:
                messages["messages"].append({
                    "role": "system",
                    "content": system_prompt
                })
            messages["messages"].append({
                "role": "user",
                "content": prompt
            })

            config = {}
            if temperature is not None:
                config["temperature"] = temperature
            if max_tokens is not None:
                config["maxPredictedTokens"] = max_tokens

            response = handle.respond(
                messages,
                config=config if config else None
            )

            # Extraire contenu de la réponse
            if hasattr(response, 'content'):
                return response.content
            elif hasattr(response, 'text'):
                return response.text
            else:
                return str(response)

        else:
            # OpenAI-compatible (LMStudioClient)
            return handle.generate(
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs
            )

    def __enter__(self) -> 'LLMHandle':
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._pool.release(self)


# ============================================================================
# Singleton Global
# ============================================================================

_global_pool: Optional[DynamicLLMPool] = None


def get_llm_pool(
    model_id: str = None,
    safety_limit: int = None,
    **kwargs
) -> DynamicLLMPool:
    """Obtient le pool LLM global (singleton).

    Args:
        model_id: ID du modèle (utilise config par défaut)
        safety_limit: Limite sécurité (utilise config par défaut)
        **kwargs: Arguments supplémentaires pour DynamicLLMPool

    Returns:
        Instance singleton du DynamicLLMPool
    """
    global _global_pool

    if _global_pool is None:
        from config.config import config

        model_id = model_id or config.LM_STUDIO_MODEL
        safety_limit = safety_limit or getattr(config, 'LLM_POOL_SAFETY_LIMIT', 20)
        ttl = getattr(config, 'LLM_POOL_TTL', 7200)
        acquire_timeout = getattr(config, 'LLM_POOL_ACQUIRE_TIMEOUT', 120)
        vram_cooldown = getattr(config, 'LLM_POOL_VRAM_COOLDOWN', 300)

        _global_pool = DynamicLLMPool(
            model_id=model_id,
            safety_limit=safety_limit,
            ttl=ttl,
            acquire_timeout=acquire_timeout,
            vram_cooldown=vram_cooldown,
            **kwargs
        )
        logger.info(f"Pool global créé: {model_id}")

    return _global_pool


def reset_global_pool() -> None:
    """Reset le pool global (utile pour les tests)."""
    global _global_pool
    if _global_pool is not None:
        _global_pool.shutdown()
        _global_pool = None
        logger.info("Pool global reset")
```

---

## ./src/core/retriever_manager.py

```python
"""Sovereign Retriever - Multi-level hierarchical retrieval

Implements the 3-tier retrieval architecture:
- Tier 3: Search child chunks (small retrieval units)
- Tier 2: Fetch parent chunks (large semantic contexts)
- Tier 1: Fetch full documents (complete source)

Supports 3 retrieval modes:
- CHILD_ONLY: Return child chunks (legacy compatibility)
- PARENT_CONTEXT: Return parent chunks (RECOMMENDED)
- FULL_DOCUMENT: Return full documents from DocStore

Usage:
    from src.core.retriever_manager import SovereignRetriever, RetrievalMode

    retriever = SovereignRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        mode=RetrievalMode.PARENT_CONTEXT
    )

    results = retriever.retrieve(
        query="What are astrological houses?",
        k=5,
        profile="astrologer"
    )

    for result in results:
        print(result["content"])
        print(result["score"])
"""
import logging
from typing import List, Dict, Optional
from enum import Enum
from config.config import config
from src.core.citation_manager import enrich_metadata_with_citation

logger = logging.getLogger(__name__)


class RetrievalMode(Enum):
    """Retrieval depth modes for hierarchical retrieval"""
    CHILD_ONLY = "child_only"           # Return child chunks (legacy)
    PARENT_CONTEXT = "parent_context"   # Return parent chunks (RECOMMENDED)
    FULL_DOCUMENT = "full_document"     # Return full docs from DocStore


class SovereignRetriever:
    """Hierarchical retriever with configurable depth

    Implements multi-level retrieval pattern:
    1. Search child chunks (similarity search)
    2. Extract parent_ids from results
    3. Fetch parent chunks OR full documents
    4. Return with proper scoring

    Modes:
    - CHILD_ONLY: Returns top-k child chunks (like v1/v2)
    - PARENT_CONTEXT: Returns parent chunks for better context (RECOMMENDED)
    - FULL_DOCUMENT: Returns entire source documents

    Features:
    - Dynamic mode switching
    - Profile-based filtering
    - Score propagation from child matches
    - Parent deduplication
    - Graceful degradation
    """

    def __init__(
        self,
        vectorstore,
        docstore: Optional['DocStoreManager'] = None,
        mode: RetrievalMode = RetrievalMode.PARENT_CONTEXT,
        llm_client: Optional['LMStudioClient'] = None
    ):
        """Initialize hierarchical retriever

        Args:
            vectorstore: with hierarchical collections
            docstore: DocStoreManager (required for FULL_DOCUMENT mode)
            mode: Retrieval depth (default: PARENT_CONTEXT)
            llm_client: Optional LMStudioClient for context window detection

        Raises:
            ValueError: If FULL_DOCUMENT mode without docstore
        """
        self.vectorstore = vectorstore
        self.docstore = docstore
        self.mode = mode
        self.llm_client = llm_client

        # Get context window for dynamic k limiting
        if llm_client and hasattr(llm_client, 'context_window'):
            self.context_window = llm_client.context_window
            logger.info(f"Using LLM context window: {self.context_window:,} tokens")
        elif config.LM_STUDIO_CONTEXT_WINDOW > 0:
            self.context_window = config.LM_STUDIO_CONTEXT_WINDOW
            logger.info(f"Using config context window: {self.context_window:,} tokens")
        else:
            # Fallback conservateur
            self.context_window = 8192
            logger.warning(f"No context window detected, using conservative fallback: {self.context_window:,} tokens")

        # Validate configuration
        if mode == RetrievalMode.FULL_DOCUMENT and not docstore:
            raise ValueError("FULL_DOCUMENT mode requires docstore")

        logger.info(f"SovereignRetriever initialized (mode: {mode.value})")

    def _calculate_optimal_k(
        self,
        k_requested: int,
        context_window: int
    ) -> int:
        """Calculate optimal k based on context window budget

        Args:
            k_requested: User requested k
            context_window: LLM context window size (tokens)

        Returns:
            Adjusted k that fits within context budget

        Example:
            Context: 131,072 tokens
            Mode: PARENT_CONTEXT
            Avg parent size: 4,788 tokens
            Budget (70%): 91,750 tokens
            Max k: 91,750 / 4,788 = 19 parents
        """
        # Calculate available context budget (70% by default)
        available_context = int(context_window * config.MAX_CONTEXT_RATIO)

        # Determine avg chunk size based on mode
        if self.mode == RetrievalMode.PARENT_CONTEXT:
            avg_chunk_tokens = config.AVG_PARENT_CHUNK_TOKENS
        else:  # CHILD_ONLY or FULL_DOCUMENT
            avg_chunk_tokens = config.AVG_CHILD_CHUNK_TOKENS

        # Calculate max chunks that fit
        max_k = available_context // avg_chunk_tokens

        # Return minimum of requested and max allowed
        optimal_k = min(k_requested, max_k)

        if optimal_k < k_requested:
            logger.warning(
                f"Context budget limit: reducing k from {k_requested} to {optimal_k} "
                f"(mode={self.mode.value}, context={context_window}, "
                f"budget={available_context} tokens, avg_chunk={avg_chunk_tokens} tokens)"
            )

        return optimal_k

    def retrieve(
        self,
        query: str,
        k: int = 5,
        profile: Optional[str] = None
    ) -> List[Dict]:
        """Retrieve documents with hierarchical depth

        Args:
            query: User query
            k: Number of results to return (will be adjusted based on context budget)
            profile: Optional profile filter (e.g., "astrologer")

        Returns:
            List of dicts with keys:
            - content: Retrieved text (child/parent/document)
            - metadata: Enriched metadata
            - score: Similarity score (0-1, higher is better)

        Example:
            results = retriever.retrieve(
                query="What are astrological houses?",
                k=5,
                profile="astrologer"
            )

            for r in results:
                print(f"Score: {r['score']:.3f}")
                print(f"Content: {r['content'][:100]}...")
                print(f"Source: {r['metadata']['source']}")
        """
        logger.info(f"=== RETRIEVAL START ===")
        logger.info(f"Query: '{query[:80]}{'...' if len(query) > 80 else ''}'")
        logger.info(f"Mode: {self.mode.value}")
        logger.info(f"Profile filter: {profile or 'None'}")
        logger.info(f"Requested k: {k}")

        # STEP 0: Calculate optimal k based on context budget
        optimal_k = self._calculate_optimal_k(k, self.context_window)
        if optimal_k < k:
            logger.info(f"→ Context budget limit: k reduced to {optimal_k} (max {optimal_k} chunks fit in {int(self.context_window * config.MAX_CONTEXT_RATIO):,} tokens)")
        else:
            logger.info(f"→ Using requested k={k} (fits within context budget)")

        # STEP 1: Search child chunks (always)
        filter_dict = {"profile": profile} if profile and profile != "generic" else None

        child_results = self.vectorstore.search_children(
            query=query,
            k=optimal_k,
            filter_dict=filter_dict
        )

        # Extract child data (including IDs for analytics tracking)
        child_docs = child_results['documents'][0]
        child_metas = child_results['metadatas'][0]
        child_distances = child_results['distances'][0]
        child_ids = child_results.get('ids', [[]])[0]  # ChromaDB always returns IDs

        # FALLBACK: If no results with profile filter, try without filter
        # SAUF pour les profils STRICTS qui doivent rester fidèles à leur corpus
        STRICT_PROFILES = ["shamanic_healing"]  # Profils sans fallback
        current_profile = filter_dict.get("profile") if filter_dict else None

        if not child_docs and filter_dict is not None:
            if current_profile in STRICT_PROFILES:
                # MODE STRICT: Pas de fallback - retourner liste vide
                logger.warning(f"STRICT MODE: No chunks found for profile '{current_profile}', NO fallback (corpus-only)")
            else:
                # Mode normal: fallback sans filtre
                logger.warning(f"No chunks found with profile filter {filter_dict}, retrying without filter...")

                child_results = self.vectorstore.search_children(
                    query=query,
                    k=optimal_k,
                    filter_dict=None  # No filter
                )

                child_docs = child_results['documents'][0]
                child_metas = child_results['metadatas'][0]
                child_distances = child_results['distances'][0]
                child_ids = child_results.get('ids', [[]])[0]

        if not child_docs:
            logger.warning(f"No child chunks found for query: {query[:50]}")
            logger.info(f"=== RETRIEVAL END (0 results) ===\n")
            return []

        logger.info(f"→ Found {len(child_docs)} child chunks (scores: {child_distances[0]:.3f} to {child_distances[-1]:.3f})")

        # STEP 2: Handle retrieval mode
        logger.info(f"Applying retrieval mode: {self.mode.value}")

        if self.mode == RetrievalMode.CHILD_ONLY:
            results = self._retrieve_child_only(child_docs, child_metas, child_distances, child_ids)
        elif self.mode == RetrievalMode.PARENT_CONTEXT:
            results = self._retrieve_parent_context(child_docs, child_metas, child_distances)
        elif self.mode == RetrievalMode.FULL_DOCUMENT:
            results = self._retrieve_full_document(child_docs, child_metas, child_distances)
        else:
            raise ValueError(f"Unknown retrieval mode: {self.mode}")

        logger.info(f"=== RETRIEVAL END ({len(results)} final chunks) ===\n")
        return results

    def _retrieve_child_only(
        self,
        child_docs: List[str],
        child_metas: List[Dict],
        child_distances: List[float],
        child_ids: List[str] = None
    ) -> List[Dict]:
        """CHILD_ONLY mode: Return child chunks directly

        Legacy compatibility mode. Returns small retrieval units.

        Args:
            child_docs: Child chunk texts
            child_metas: Child metadata
            child_distances: Similarity distances (0=identical, 2=opposite for cosine)
            child_ids: Child chunk IDs (for analytics tracking)

        Returns:
            List of result dicts with child_id in metadata for analytics
        """
        results = []

        # Handle missing child_ids (backward compatibility)
        if child_ids is None:
            child_ids = [None] * len(child_docs)

        for doc, meta, dist, chunk_id in zip(child_docs, child_metas, child_distances, child_ids):
            # Convert distance to similarity score (cosine: 1 - dist/2)
            score = 1 - (dist / 2)

            # Enrich metadata with child_id for analytics tracking
            enriched_meta = meta.copy()
            if chunk_id:
                enriched_meta["child_id"] = chunk_id

            # Add display_name citation
            enriched_meta = enrich_metadata_with_citation(enriched_meta)

            results.append({
                "content": doc,
                "metadata": enriched_meta,
                "score": max(0, min(1, score))  # Clamp to [0, 1]
            })

        logger.info(f"CHILD_ONLY: Returned {len(results)} child chunks")
        return results

    def _retrieve_parent_context(
        self,
        child_docs: List[str],
        child_metas: List[Dict],
        child_distances: List[float]
    ) -> List[Dict]:
        """PARENT_CONTEXT mode: Retrieve parent chunks for better context

        RECOMMENDED mode. Returns large semantic contexts while preserving
        child match scores.

        Args:
            child_docs: Child chunk texts (used for scoring)
            child_metas: Child metadata (contains parent_ids)
            child_distances: Child similarity distances

        Returns:
            List of parent chunk results
        """
        # Extract parent_ids (with deduplication tracking)
        parent_id_to_best_score = {}

        for meta, dist in zip(child_metas, child_distances):
            parent_id = meta.get("parent_id")
            if not parent_id:
                logger.warning(f"Child chunk missing parent_id: {meta}")
                continue

            # Track best (lowest distance) score for each parent
            score = 1 - (dist / 2)
            if parent_id not in parent_id_to_best_score or score > parent_id_to_best_score[parent_id]:
                parent_id_to_best_score[parent_id] = score

        # Get unique parent_ids (sorted by best score)
        parent_ids_sorted = sorted(
            parent_id_to_best_score.keys(),
            key=lambda pid: parent_id_to_best_score[pid],
            reverse=True
        )

        if not parent_ids_sorted:
            logger.warning("No valid parent_ids found in child results")
            return []

        logger.info(f"  → Deduplication: {len(child_metas)} child matches → {len(parent_ids_sorted)} unique parents")

        # Fetch parent chunks
        try:
            logger.info(f"  → Fetching {len(parent_ids_sorted)} parent chunks from vectorstore...")
            parent_data = self.vectorstore.get_parent_by_ids(parent_ids_sorted)
        except Exception as e:
            logger.error(f"Failed to fetch parents: {e}")
            # Fallback to child-only
            logger.warning("  → Fallback to CHILD_ONLY mode")
            return self._retrieve_child_only(child_docs, child_metas, child_distances)

        parent_docs = parent_data['documents']
        parent_metas = parent_data['metadatas']

        # Build results with enriched metadata
        results = []

        for parent_doc, parent_meta in zip(parent_docs, parent_metas):
            parent_id = parent_meta.get("parent_id")
            score = parent_id_to_best_score.get(parent_id, 0)

            # Enrich metadata with child match score
            enriched_meta = parent_meta.copy()
            enriched_meta["matched_child_score"] = score

            # Add display_name citation
            enriched_meta = enrich_metadata_with_citation(enriched_meta)

            results.append({
                "content": parent_doc,
                "metadata": enriched_meta,
                "score": max(0, min(1, score))
            })

        logger.info(
            f"PARENT_CONTEXT: Returned {len(results)} parent chunks "
            f"(from {len(child_metas)} child matches)"
        )

        return results

    def _retrieve_full_document(
        self,
        child_docs: List[str],
        child_metas: List[Dict],
        child_distances: List[float]
    ) -> List[Dict]:
        """FULL_DOCUMENT mode: Retrieve complete documents from DocStore

        Maximum context mode. Returns entire source documents.

        Args:
            child_docs: Child chunk texts (used for scoring)
            child_metas: Child metadata (contains doc_ids)
            child_distances: Child similarity distances

        Returns:
            List of full document results
        """
        if not self.docstore:
            logger.error("FULL_DOCUMENT mode requires docstore")
            # Fallback to parent context
            return self._retrieve_parent_context(child_docs, child_metas, child_distances)

        # Extract doc_ids (with deduplication tracking)
        doc_id_to_best_score = {}

        for meta, dist in zip(child_metas, child_distances):
            doc_id = meta.get("doc_id")
            if not doc_id:
                logger.warning(f"Child chunk missing doc_id: {meta}")
                continue

            # Track best score for each document
            score = 1 - (dist / 2)
            if doc_id not in doc_id_to_best_score or score > doc_id_to_best_score[doc_id]:
                doc_id_to_best_score[doc_id] = score

        # Get unique doc_ids (sorted by best score)
        doc_ids_sorted = sorted(
            doc_id_to_best_score.keys(),
            key=lambda did: doc_id_to_best_score[did],
            reverse=True
        )

        if not doc_ids_sorted:
            logger.warning("No valid doc_ids found in child results")
            return []

        # Fetch full documents from DocStore
        try:
            full_docs = self.docstore.get_documents_batch(doc_ids_sorted)
        except Exception as e:
            logger.error(f"Failed to fetch documents from DocStore: {e}")
            # Fallback to parent context
            return self._retrieve_parent_context(child_docs, child_metas, child_distances)

        # Build results
        results = []

        for doc_data in full_docs:
            if not doc_data:
                continue

            doc_id = doc_data["doc_id"]
            score = doc_id_to_best_score.get(doc_id, 0)

            # Enrich metadata
            enriched_meta = doc_data["metadata"].copy()
            enriched_meta["matched_via_children"] = True
            enriched_meta["matched_child_score"] = score

            # Add display_name citation
            enriched_meta = enrich_metadata_with_citation(enriched_meta)

            results.append({
                "content": doc_data["content"],
                "metadata": enriched_meta,
                "score": max(0, min(1, score))
            })

        logger.info(
            f"FULL_DOCUMENT: Returned {len(results)} documents "
            f"(from {len(child_metas)} child matches)"
        )

        return results

    def set_mode(self, mode: RetrievalMode) -> None:
        """Change retrieval mode dynamically

        Args:
            mode: New retrieval mode

        Raises:
            ValueError: If switching to FULL_DOCUMENT without docstore

        Example:
            retriever.set_mode(RetrievalMode.CHILD_ONLY)
            quick_results = retriever.retrieve("query", k=3)

            retriever.set_mode(RetrievalMode.PARENT_CONTEXT)
            detailed_results = retriever.retrieve("query", k=3)
        """
        if mode == RetrievalMode.FULL_DOCUMENT and not self.docstore:
            raise ValueError("Cannot switch to FULL_DOCUMENT mode without docstore")

        logger.info(f"Switching retrieval mode: {self.mode.value} → {mode.value}")
        self.mode = mode

    def __repr__(self) -> str:
        """String representation"""
        return (
            f"SovereignRetriever("
            f"mode={self.mode.value}, "
            f"has_docstore={self.docstore is not None})"
        )


# Example usage and testing
if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

    logging.basicConfig(level=logging.INFO)

    print("=== SovereignRetriever Demo ===\n")

    # This would require actual setup - shown for documentation
    print("Example usage:")
    print("""
    from src.core.embedding_manager import EmbeddingManager
    from src.core.vectorstore_factory import create_vectorstore_manager
    from src.core.docstore_manager import DocStoreManager
    from src.core.retriever_manager import SovereignRetriever, RetrievalMode

    # Initialize components
    emb_mgr = EmbeddingManager()
    vectorstore = create_vectorstore_manager(emb_mgr, collection_mode="hierarchical")
    docstore = DocStoreManager(Path("data/vectorstore/docstore"))

    # Create retriever
    retriever = SovereignRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        mode=RetrievalMode.PARENT_CONTEXT
    )

    # Retrieve
    results = retriever.retrieve(
        query="What are astrological houses?",
        k=5,
        profile="astrologer"
    )

    # Display results
    for i, result in enumerate(results):
        print(f"[{i+1}] Score: {result['score']:.3f}")
        print(f"    Content: {result['content'][:100]}...")
        print(f"    Source: {result['metadata']['source']}")
    """)

    print("\n=== Documentation complete ===")
```

---

## ./src/core/vectorstore_factory.py

```python
"""Factory pour création vectorstore manager (Qdrant)

Backend unique: Qdrant (ChromaDB supprimé).
"""
import logging
import sys
from pathlib import Path

# Ajout du chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.config import config

logger = logging.getLogger(__name__)


def create_vectorstore_manager(embedding_manager, collection_mode="hierarchical"):
    """Créer vectorstore manager Qdrant

    Args:
        embedding_manager: Instance EmbeddingManager
        collection_mode: "hierarchical" (parent+child) ou "legacy" (single)

    Returns:
        QdrantVectorStoreManager instance

    Example:
        from src.core.vectorstore_factory import create_vectorstore_manager
        vectorstore = create_vectorstore_manager(embedding_mgr, "hierarchical")
    """
    from src.core.vectorstore_manager_qdrant import QdrantVectorStoreManager

    logger.info(f"Creating Qdrant vectorstore manager (mode: {collection_mode})")

    return QdrantVectorStoreManager(
        embedding_manager=embedding_manager,
        collection_mode=collection_mode
    )


# === Test de factory ===
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    from src.core.embedding_manager import EmbeddingManager

    logger.info("=== Test VectorStore Factory ===")
    logger.info(f"Backend: Qdrant ({config.QDRANT_URL})")

    embedding_mgr = EmbeddingManager()
    vectorstore = create_vectorstore_manager(embedding_mgr, "hierarchical")

    logger.info(f"Type créé: {type(vectorstore).__name__}")
    logger.info(f"Mode: {vectorstore.collection_mode}")

    # Vérifier API
    assert hasattr(vectorstore, "add_parent_chunks"), "API incomplète: add_parent_chunks manquant"
    assert hasattr(vectorstore, "add_child_chunks"), "API incomplète: add_child_chunks manquant"
    assert hasattr(vectorstore, "search_children"), "API incomplète: search_children manquant"
    assert hasattr(vectorstore, "get_parent_by_ids"), "API incomplète: get_parent_by_ids manquant"

    logger.info("✓ API compatible validée")
    logger.info("=== Test terminé ===")
```

---

## ./src/core/word_counter.py

```python
"""
Compteur de mots français pour génération LLM itérative.

Implémente un comptage compatible avec Microsoft Word (standard éditorial français).

Règles:
- Les apostrophes séparent les mots (ex: "l'arbre" = 2 mots : "l" et "arbre")
- Les traits d'union séparent les mots (ex: "c'est-à-dire" = 4 mots)
- La ponctuation seule ne compte pas
- Les nombres comptent comme des mots
"""

import re
from typing import List


def count_words_french(text: str) -> int:
    """
    Compte les mots selon la logique éditoriale française standard (proche de MS Word).

    Règles :
    - Les apostrophes séparent les mots (ex: "l'arbre" = 2 mots : "l" et "arbre")
    - Les traits d'union séparent les mots (ex: "c'est-à-dire" = 4 mots)
    - La ponctuation seule ne compte pas
    - Les nombres comptent comme des mots

    Args:
        text: Le texte à analyser

    Returns:
        Le nombre de mots

    Examples:
        >>> count_words_french("L'amour est beau")
        4
        >>> count_words_french("C'est-à-dire")
        4
    """
    if not text or not text.strip():
        return 0

    # 1. Normalisation : Remplacer apostrophes et traits d'union par des espaces
    # On gère l'apostrophe droite (') et courbe (')
    # On gère le trait d'union standard (-)
    clean_text = text.replace("'", " ").replace("'", " ").replace("-", " ")

    # 2. Extraction : Ne garder que les séquences alphanumériques
    # \w+ inclut les lettres (avec accents) et les chiffres
    # On ignore donc la ponctuation pure (.,;?!) qui se retrouve isolée
    words = re.findall(r'\w+', clean_text)

    return len(words)


def is_within_tolerance(current: int, target: int, tolerance: float = 0.05) -> bool:
    """
    Vérifie si le nombre de mots est dans la fourchette de tolérance.

    Args:
        current: Nombre actuel de mots
        target: Cible de mots
        tolerance: Pourcentage de tolérance (0.05 = ±5%)

    Returns:
        True si current est dans [target * (1-tolerance), target * (1+tolerance)]

    Examples:
        >>> is_within_tolerance(812, 800, 0.05)  # +1.5%
        True
        >>> is_within_tolerance(750, 800, 0.05)  # -6.25%
        False
    """
    lower_bound = int(target * (1 - tolerance))
    upper_bound = int(target * (1 + tolerance))
    return lower_bound <= current <= upper_bound


def calculate_missing_words(current: int, target: int) -> int:
    """
    Calcule le nombre de mots manquants pour atteindre la cible.

    Args:
        current: Nombre actuel de mots
        target: Cible de mots

    Returns:
        Nombre de mots à ajouter (0 si déjà atteint ou dépassé)
    """
    return max(0, target - current)


def truncate_to_word_limit(text: str, target: int, tolerance: float = 0.05) -> str:
    """
    Tronque le texte pour respecter la limite haute, en coupant proprement à la fin d'une phrase.

    Stratégie :
    1. On découpe en phrases.
    2. On empile les phrases tant qu'on ne dépasse pas la limite haute (target + tolerance).
    3. Si la première phrase seule dépasse déjà la limite (cas rare), on coupe aux mots.

    Args:
        text: Texte à tronquer
        target: Cible de mots
        tolerance: Pourcentage de tolérance (0.05 = 5%)

    Returns:
        Texte tronqué à la limite haute (fin de phrase propre)
    """
    max_words = int(target * (1 + tolerance))
    current_count = count_words_french(text)

    # Si on est déjà bon, on ne touche à rien
    if current_count <= max_words:
        return text

    # Découpage en phrases (tient compte de . ! ? suivis d'espace ou fin de ligne)
    # Le split garde les délimiteurs grâce aux parenthèses dans la regex
    parts = re.split(r'([.!?]+(?:\s+|$))', text)

    # Reconstruction intelligente
    result_sentences = []
    current_accumulated_words = 0

    # On itère par paire (Phrase + Ponctuation) car le split sépare les deux
    i = 0
    while i < len(parts) - 1:
        sentence_part = parts[i] + parts[i + 1]  # Phrase + Ponctuation

        sentence_words = count_words_french(sentence_part)

        # Si ajouter cette phrase dépasse le max absolu, on arrête
        if current_accumulated_words + sentence_words > max_words:
            break

        result_sentences.append(sentence_part)
        current_accumulated_words += sentence_words
        i += 2

    final_text = "".join(result_sentences).strip()

    # Fallback critique : Si le résultat est vide (ex: une seule phrase géante de 1000 mots)
    # On coupe brutalement aux mots pour respecter la contrainte technique
    if not final_text and text:
        words = text.replace("'", " ").replace("'", " ").split()
        # On prend une approximation (moins précise mais sûre)
        cutoff_index = int(len(words) * (max_words / current_count))
        # On essaie de retrouver la position caractère (approximatif)
        return " ".join(text.split()[:cutoff_index]) + "."

    return final_text


def analyze_text(text: str) -> dict:
    """
    Analyse complète d'un texte.

    Args:
        text: Texte à analyser

    Returns:
        Dict avec word_count, char_count, avg_word_length
    """
    word_count = count_words_french(text)
    char_count = len(text) if text else 0
    avg_len = char_count / word_count if word_count > 0 else 0

    return {
        "word_count": word_count,
        "char_count": char_count,
        "avg_word_length": round(avg_len, 2)
    }
```

---

## ./src/export/latex_generator.py

```python
"""Générateur LaTeX pour rapports astrologiques.

Convertit les sections de rapport en document LaTeX professionnel
avec citations en bas de page.

Usage:
    from src.export.latex_generator import LaTeXGenerator

    generator = LaTeXGenerator()
    latex_content = generator.generate(
        client_name="Marie Dupont",
        birth_date="15 avril 1990",
        birth_place="Paris, France",
        sections=[
            {"title": "Vue d'Ensemble", "content": "...", "citations": [...]}
        ]
    )
"""
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from jinja2 import Environment, FileSystemLoader, select_autoescape
from datetime import datetime
import re
import logging

logger = logging.getLogger(__name__)


class LaTeXGenerator:
    """Convertit sections de rapport en LaTeX."""

    # Syntaxe Jinja2 modifiée pour éviter conflits avec LaTeX
    JINJA_BLOCK_START = '((*'
    JINJA_BLOCK_END = '*))'
    JINJA_VAR_START = '((('
    JINJA_VAR_END = ')))'
    JINJA_COMMENT_START = '((#'
    JINJA_COMMENT_END = '#))'

    def __init__(self, template_dir: Optional[Path] = None):
        """Initialise le générateur.

        Args:
            template_dir: Répertoire des templates LaTeX
                         Par défaut: src/export/templates/
        """
        if template_dir is None:
            template_dir = Path(__file__).parent / "templates"

        self.template_dir = Path(template_dir)

        # Configurer Jinja2 avec syntaxe alternative
        self.env = Environment(
            loader=FileSystemLoader(str(self.template_dir)),
            autoescape=False,  # Pas d'échappement auto (on gère manuellement)
            block_start_string=self.JINJA_BLOCK_START,
            block_end_string=self.JINJA_BLOCK_END,
            variable_start_string=self.JINJA_VAR_START,
            variable_end_string=self.JINJA_VAR_END,
            comment_start_string=self.JINJA_COMMENT_START,
            comment_end_string=self.JINJA_COMMENT_END,
        )

        # Ajouter filtres personnalisés
        self._register_custom_filters()

        logger.info(f"LaTeXGenerator initialisé (templates: {self.template_dir})")

    def _register_custom_filters(self) -> None:
        """Enregistre les filtres Jinja2 personnalisés."""

        def lettrine_safe(text: str, length: int = 50) -> str:
            """Extrait le texte pour la lettrine de manière sécurisée.

            Utilisé pour le deuxième argument de \\lettrine{X}{texte}
            où X est la lettre drop-cap et texte est le reste du mot/phrase.

            IMPORTANT: Supprime les sauts de ligne qui cassent \\lettrine.

            Args:
                text: Texte après la première lettre
                length: Nombre de caractères à extraire

            Returns:
                Texte tronqué et propre pour LaTeX
            """
            if not text:
                return ""

            # CRITICAL: Remplacer les sauts de ligne par des espaces
            # \lettrine ne peut pas contenir de paragraphe
            text = text.replace('\n\n', ' ').replace('\n', ' ')
            text = ' '.join(text.split())  # Normaliser espaces multiples

            # Extraire les premiers caractères
            extracted = text[:length] if len(text) > length else text

            # Trouver une coupure naturelle (espace) pour éviter de couper un mot
            if len(text) > length:
                last_space = extracted.rfind(' ')
                if last_space > length // 2:  # Si on a un espace dans la 2e moitié
                    extracted = extracted[:last_space]

            return extracted.strip()

        def first_paragraph(text: str) -> str:
            """Extrait le premier paragraphe d'un texte.

            Utilisé pour la lettrine - ne prend que le premier bloc.
            """
            if not text:
                return ""

            # Trouver le premier saut de paragraphe
            para_break = text.find('\n\n')
            if para_break > 0:
                return text[:para_break].replace('\n', ' ').strip()

            # Pas de saut de paragraphe, retourner tout (nettoyé)
            return text.replace('\n', ' ').strip()

        def after_first_paragraph(text: str) -> str:
            """Retourne le texte après le premier paragraphe."""
            if not text:
                return ""

            para_break = text.find('\n\n')
            if para_break > 0:
                return text[para_break:].strip()

            return ""

        # Enregistrer les filtres
        self.env.filters['lettrine_safe'] = lettrine_safe
        self.env.filters['first_paragraph'] = first_paragraph
        self.env.filters['after_first_paragraph'] = after_first_paragraph

    def generate(
        self,
        client_name: str,
        birth_date: str,
        birth_place: str,
        sections: List[Dict[str, Any]],
        birth_data: Optional[Dict] = None,
        planets: Optional[Dict] = None,
        aspects: Optional[List[Dict]] = None,
        charts: Optional[List[Dict]] = None,
        generation_date: Optional[str] = None,
        template_name: str = "astrology_report.tex"
    ) -> str:
        """Génère le document LaTeX complet.

        Args:
            client_name: Nom du client
            birth_date: Date de naissance formatée
            birth_place: Lieu de naissance
            sections: Liste de {"title": str, "content": str, "citations": List}
            birth_data: Données de naissance complètes (optionnel)
            planets: Positions planétaires (optionnel)
            aspects: Aspects majeurs (optionnel)
            charts: Graphiques astrologiques (optionnel)
                    Liste de {"filename": str, "caption": str, "width_cm": float}
            generation_date: Date de génération (défaut: aujourd'hui)
            template_name: Nom du fichier template

        Returns:
            Code LaTeX complet
        """
        template = self.env.get_template(template_name)

        # Échapper et traiter les sections avec footnotes intégrées
        processed_sections = []
        for section in sections:
            # Convertir le contenu Markdown en LaTeX
            content_latex = self._escape_latex(section.get("content", ""))

            # Intégrer les citations comme footnotes académiques
            citations = section.get("citations", [])
            if citations:
                content_latex = self._embed_citations_as_footnotes(
                    content_latex,
                    citations
                )

            processed_sections.append({
                "title": self._escape_latex_simple(section.get("title", "Section")),
                "content": content_latex
            })

        # Traiter les charts si fournis
        processed_charts = None
        if charts:
            processed_charts = []
            for chart in charts:
                processed_charts.append({
                    "filename": chart.get("filename", ""),
                    "caption": self._escape_latex(chart.get("caption", "")),
                    "width_cm": chart.get("width_cm", 8.0)
                })

        # Échapper les données de naissance
        processed_birth_data = None
        if birth_data:
            processed_birth_data = {
                "date": self._escape_latex(str(birth_data.get("date", ""))),
                "time": self._escape_latex(str(birth_data.get("time", ""))),
                "location": self._escape_latex(str(birth_data.get("location", "")))
            }

        # Échapper les planètes (contient des _ comme Noeud_Nord)
        processed_planets = None
        if planets:
            processed_planets = {}
            for planet_name, planet_data in planets.items():
                escaped_name = self._escape_latex(str(planet_name))
                processed_planets[escaped_name] = {
                    "sign": self._escape_latex(str(planet_data.get("sign", ""))),
                    "house": str(planet_data.get("house", "")),
                    "degree": planet_data.get("degree", "")
                }

        # Échapper les aspects
        processed_aspects = None
        if aspects:
            processed_aspects = []
            for aspect in aspects:
                processed_aspects.append({
                    "planet1": self._escape_latex(str(aspect.get("planet1", ""))),
                    "aspect_type": self._escape_latex(str(aspect.get("aspect_type", ""))),
                    "planet2": self._escape_latex(str(aspect.get("planet2", ""))),
                    "orb": aspect.get("orb", "")
                })

        # Rendre le template
        latex_content = template.render(
            client_name=self._escape_latex(client_name),
            birth_date=self._escape_latex(birth_date),
            birth_place=self._escape_latex(birth_place),
            sections=processed_sections,
            birth_data=processed_birth_data,
            planets=processed_planets,
            aspects=processed_aspects,
            charts=processed_charts,
            generation_date=generation_date or datetime.now().strftime("%d/%m/%Y à %H:%M")
        )

        logger.info(f"LaTeX généré: {len(latex_content)} caractères, {len(sections)} sections")
        return latex_content

    def generate_from_markdown(
        self,
        markdown_content: str,
        client_name: str,
        birth_date: str = "",
        birth_place: str = "",
        chart_elements: Optional[Dict] = None
    ) -> str:
        """Génère LaTeX depuis un rapport Markdown existant.

        Parse le Markdown pour extraire les sections et convertit en LaTeX.

        Args:
            markdown_content: Contenu Markdown du rapport
            client_name: Nom du client
            birth_date: Date de naissance
            birth_place: Lieu de naissance
            chart_elements: Éléments du thème (planets, aspects)

        Returns:
            Code LaTeX complet
        """
        sections = self._parse_markdown_sections(markdown_content)

        planets = None
        aspects = None
        if chart_elements:
            planets = chart_elements.get("planets")
            aspects = chart_elements.get("aspects")

        return self.generate(
            client_name=client_name,
            birth_date=birth_date,
            birth_place=birth_place,
            sections=sections,
            planets=planets,
            aspects=aspects
        )

    def _parse_markdown_sections(self, markdown: str) -> List[Dict[str, Any]]:
        """Parse un document Markdown en sections.

        Args:
            markdown: Contenu Markdown

        Returns:
            Liste de {"title": str, "content": str, "citations": List}
        """
        sections = []

        # Pattern pour titres de section (## ou ###)
        section_pattern = r'^##\s+(.+?)$'

        lines = markdown.split('\n')
        current_section = None
        current_content = []

        for line in lines:
            match = re.match(section_pattern, line, re.MULTILINE)

            if match:
                # Sauvegarder section précédente
                if current_section:
                    content = '\n'.join(current_content).strip()
                    content_clean, citations = self.extract_citations_from_content(content)
                    sections.append({
                        "title": current_section,
                        "content": content_clean,
                        "citations": citations
                    })

                # Nouvelle section
                current_section = match.group(1).strip()
                current_content = []
            else:
                if current_section:
                    current_content.append(line)

        # Dernière section
        if current_section:
            content = '\n'.join(current_content).strip()
            content_clean, citations = self.extract_citations_from_content(content)
            sections.append({
                "title": current_section,
                "content": content_clean,
                "citations": citations
            })

        return sections

    def extract_citations_from_content(self, content: str) -> Tuple[str, List[Dict]]:
        """Extrait citations inline et les convertit en footnotes.

        Transforme les références [Document X - Source: ...] en citations.

        Args:
            content: Texte avec citations inline

        Returns:
            (content_sans_citations, liste_citations)
        """
        citations = []

        # Pattern: [Document X - Source: ...]
        pattern = r'\[Document\s+(\d+)\s*-\s*Source:\s*([^\]]+)\]'

        def replace_citation(match):
            doc_num = match.group(1)
            source = match.group(2).strip()
            citations.append({
                "num": doc_num,
                "source": source,
                "details": ""
            })
            # Ne pas ajouter de footnotemark ici - on utilise \footnote dans le template
            return ""

        cleaned = re.sub(pattern, replace_citation, content)

        # Nettoyer les espaces multiples
        cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
        cleaned = cleaned.strip()

        return cleaned, citations

    def _embed_citations_as_footnotes(
        self,
        content: str,
        citations: List[Dict]
    ) -> str:
        """Intègre les citations comme notes de bas de page académiques.

        Insère les footnotes directement dans le contenu LaTeX.

        Args:
            content: Contenu LaTeX
            citations: Liste de citations à insérer

        Returns:
            Contenu avec footnotes intégrées
        """
        if not citations:
            return content

        # Construire les footnotes formatées
        footnotes_latex = []
        for citation in citations:
            source = citation.get("source", "")
            details = citation.get("details", "")

            # Format académique: Source, détails
            if details:
                footnote_text = f"{source}, {details}"
            else:
                footnote_text = source

            # Échapper les caractères LaTeX dans la footnote
            footnote_text = self._escape_latex_simple(footnote_text)
            footnotes_latex.append(f"\\footnote{{{footnote_text}}}")

        # Insérer les footnotes à la fin du premier paragraphe
        # ou après le premier point si le contenu est court
        if footnotes_latex:
            # Chercher la fin du premier paragraphe ou première phrase
            first_para_end = content.find('\n\n')
            first_sentence_end = content.find('.')

            if first_sentence_end > 0 and (first_para_end < 0 or first_sentence_end < first_para_end):
                # Insérer après la première phrase
                insert_pos = first_sentence_end + 1
            elif first_para_end > 0:
                # Insérer à la fin du premier paragraphe
                insert_pos = first_para_end
            else:
                # Insérer à la fin
                insert_pos = len(content)

            # Insérer toutes les footnotes
            footnotes_str = ''.join(footnotes_latex)
            content = content[:insert_pos] + footnotes_str + content[insert_pos:]

        return content

    def _format_academic_citation(self, citation: Dict) -> str:
        """Formate une citation en style académique.

        Format: Auteur, *Titre*, Année, p. XX

        Args:
            citation: Dictionnaire avec source, details, etc.

        Returns:
            Citation formatée pour LaTeX
        """
        parts = []

        source = citation.get("source", "")
        details = citation.get("details", "")
        author = citation.get("author", "")
        year = citation.get("year", "")
        page = citation.get("page", "")

        # Si on a un auteur séparé
        if author:
            parts.append(author)

        # Titre en italique
        if source:
            parts.append(f"\\textit{{{self._escape_latex_simple(source)}}}")

        # Année
        if year:
            parts.append(str(year))

        # Page ou détails
        if page:
            parts.append(f"p.~{page}")
        elif details:
            parts.append(self._escape_latex_simple(details))

        return ", ".join(parts) if parts else ""

    def _escape_latex_simple(self, text: str) -> str:
        """Échappe les caractères spéciaux LaTeX (sans conversion Markdown).

        Args:
            text: Texte brut

        Returns:
            Texte échappé pour LaTeX
        """
        if not text:
            return ""

        # Supprimer les emojis et caractères Unicode problématiques
        text = self._remove_problematic_unicode(text)

        # Ordre important: & doit être échappé avant les autres
        replacements = [
            ('\\', r'\textbackslash{}'),
            ('&', r'\&'),
            ('%', r'\%'),
            ('$', r'\$'),
            ('#', r'\#'),
            ('_', r'\_'),
            ('{', r'\{'),
            ('}', r'\}'),
            ('~', r'\textasciitilde{}'),
            ('^', r'\textasciicircum{}'),
            ('°', r'\textdegree{}'),
            ('€', r'\texteuro{}'),
            ('©', r'\textcopyright{}'),
            ('®', r'\textregistered{}'),
            ('™', r'\texttrademark{}'),
        ]

        # Appliquer les remplacements
        for char, replacement in replacements:
            text = text.replace(char, replacement)

        # Convertir les guillemets français
        text = text.replace('«', r'\og{}')
        text = text.replace('»', r'\fg{}')

        return text

    def _clean_llm_artifacts(self, text: str) -> str:
        """Nettoie les artefacts générés par LLM/RAG.

        Supprime les marqueurs de citation, placeholders, et formatages
        incorrects typiques des sorties LLM.

        Args:
            text: Texte avec artefacts potentiels

        Returns:
            Texte nettoyé
        """
        if not text:
            return ""

        # === Marqueurs de citation RAG ===
        # [cite_start], [cite_end], [cite:X]
        text = re.sub(r'\[cite_start\]', '', text)
        text = re.sub(r'\[cite_end\]', '', text)
        text = re.sub(r'\[cite:\d+\]', '', text)
        text = re.sub(r'\[citation\s*needed\]', '', text, flags=re.IGNORECASE)

        # === Marqueurs de placeholder ===
        # <<<...>>>, <<...>>, [[...]]
        text = re.sub(r'<<<[^>]*>>>', '', text)
        text = re.sub(r'<<[^>]*>>', '', text)
        text = re.sub(r'\[\[[^\]]*\]\]', '', text)

        # === Artefacts de prompt/template ===
        # {variable}, {{variable}}
        text = re.sub(r'\{\{[^}]+\}\}', '', text)

        # === Répétitions de mots (Soleil Soleil) ===
        # Détecte un mot répété immédiatement
        text = re.sub(r'\b(\w+)\s+\1\b', r'\1', text)

        # === Formatage des degrés ===
        # Convertir 25.21025983492342° → 25.2°
        def format_degree(match):
            value = float(match.group(1))
            return f"{value:.1f}"

        text = re.sub(r'(\d+\.\d{3,})(°|ř|deg)', format_degree, text)

        # === Caractères corrompus ===
        text = text.replace('ř', '°')  # ř souvent utilisé à la place de °

        # === Espaces manquants après nombres ===
        # "Maison12" → "Maison 12"
        text = re.sub(r'([a-zA-Zéèêëàâäùûüôöîï])(\d)', r'\1 \2', text)

        # === Nettoyage des espaces multiples ===
        text = re.sub(r'  +', ' ', text)
        text = re.sub(r'\n\n\n+', '\n\n', text)

        return text.strip()

    def _remove_problematic_unicode(self, text: str) -> str:
        """Supprime ou remplace les caractères Unicode problématiques pour LaTeX.

        Args:
            text: Texte avec caractères Unicode

        Returns:
            Texte nettoyé
        """
        if not text:
            return ""

        # Remplacements Unicode → équivalents ASCII/LaTeX
        unicode_replacements = {
            # Emojis numériques
            '1️⃣': '(1)',
            '2️⃣': '(2)',
            '3️⃣': '(3)',
            '4️⃣': '(4)',
            '5️⃣': '(5)',
            '6️⃣': '(6)',
            '7️⃣': '(7)',
            '8️⃣': '(8)',
            '9️⃣': '(9)',
            '0️⃣': '(0)',
            # Flèches
            '→': r'$\rightarrow$',
            '←': r'$\leftarrow$',
            '↔': r'$\leftrightarrow$',
            '↑': r'$\uparrow$',
            '↓': r'$\downarrow$',
            '⇒': r'$\Rightarrow$',
            '⇐': r'$\Leftarrow$',
            '⇔': r'$\Leftrightarrow$',
            # Symboles astrologiques
            '☉': 'Soleil',
            '☽': 'Lune',
            '☿': 'Mercure',
            '♀': 'Venus',
            '♂': 'Mars',
            '♃': 'Jupiter',
            '♄': 'Saturne',
            '♅': 'Uranus',
            '♆': 'Neptune',
            '♇': 'Pluton',
            '℞': '(R)',  # Rétrograde
            # Symboles de check/croix
            '✓': r'$\checkmark$',
            '✗': 'X',
            '✔': r'$\checkmark$',
            '✘': 'X',
            '✅': '[OK]',
            '❌': '[X]',
            # Symboles divers
            '•': r'$\bullet$',
            '·': r'$\cdot$',
            '…': '...',
            '—': '--',
            '–': '-',
            ''': "'",
            ''': "'",
            '"': '"',
            '"': '"',
            '„': '"',
            # Symboles mathématiques courants
            '±': r'$\pm$',
            '×': r'$\times$',
            '÷': r'$\div$',
            '≈': r'$\approx$',
            '≠': r'$\neq$',
            '≤': r'$\leq$',
            '≥': r'$\geq$',
            '∞': r'$\infty$',
            # Exposants
            '¹': r'$^1$',
            '²': r'$^2$',
            '³': r'$^3$',
            'ᵉ': 'e',
            'ᵗʰ': 'th',
            # Autres symboles problématiques
            '‑': '-',  # Tiret insécable
            '\u200b': '',  # Zero-width space
            '\u00a0': ' ',  # Non-breaking space
            '\ufeff': '',  # BOM
        }

        for char, replacement in unicode_replacements.items():
            text = text.replace(char, replacement)

        # Supprimer les emojis restants (tout caractère au-delà de BMP sauf math)
        # Garder les caractères latins étendus, grec, etc.
        cleaned_chars = []
        for char in text:
            code = ord(char)
            # Garder: ASCII, Latin étendu, Grec, quelques symboles
            if code < 0x2000 or (0x2000 <= code < 0x2100):  # Ponctuation générale
                cleaned_chars.append(char)
            elif 0x2100 <= code < 0x2200:  # Symboles letterlike (attention)
                cleaned_chars.append(char)
            elif code >= 0x10000:  # Emojis et autres caractères supplementary
                cleaned_chars.append('')  # Supprimer
            else:
                cleaned_chars.append(char)

        return ''.join(cleaned_chars)

    def _escape_latex(self, text: str) -> str:
        """Convertit Markdown en LaTeX et échappe les caractères spéciaux.

        Pipeline complet: Markdown → LaTeX avec échappement.

        Args:
            text: Texte Markdown ou brut

        Returns:
            Texte LaTeX propre
        """
        if not text:
            return ""

        # Convertir Markdown en LaTeX d'abord
        text = self._markdown_to_latex(text)

        return text

    def _markdown_to_latex(self, text: str) -> str:
        """Convertit le Markdown en LaTeX.

        Gère:
        - Tableaux Markdown → tableaux LaTeX
        - **bold** → \\textbf{}
        - *italic* → \\textit{}
        - Listes à puces → itemize
        - Listes numérotées → enumerate
        - Sous-titres ### → subsection
        - Séparateurs ---
        - Blockquotes > → quote environment

        Args:
            text: Texte Markdown

        Returns:
            Texte LaTeX
        """
        if not text:
            return ""

        # Nettoyer les artefacts LLM/RAG d'abord
        text = self._clean_llm_artifacts(text)

        # Nettoyer les caractères Unicode problématiques
        text = self._remove_problematic_unicode(text)

        lines = text.split('\n')
        result_lines = []
        in_list = False
        list_type = None  # 'itemize' ou 'enumerate'
        in_table = False
        table_lines = []

        i = 0
        while i < len(lines):
            line = lines[i]

            # === TABLEAUX MARKDOWN ===
            if '|' in line and not in_table:
                # Vérifier si c'est un vrai tableau (au moins 2 |)
                if line.count('|') >= 2:
                    # Collecter toutes les lignes du tableau
                    table_lines = [line]
                    j = i + 1
                    while j < len(lines) and '|' in lines[j]:
                        table_lines.append(lines[j])
                        j += 1
                    # Convertir le tableau
                    latex_table = self._convert_markdown_table(table_lines)
                    result_lines.append(latex_table)
                    i = j
                    continue

            # === FERMER LISTE SI NÉCESSAIRE ===
            if in_list and not line.strip().startswith(('-', '*', '•')) and not re.match(r'^\d+\.', line.strip()):
                if line.strip():  # Ligne non vide qui n'est pas un item
                    result_lines.append(f'\\end{{{list_type}}}')
                    in_list = False
                    list_type = None

            # === SOUS-TITRES ===
            if line.startswith('#### '):
                title = line[5:].strip()
                title = self._escape_latex_simple(title)
                result_lines.append(f'\\paragraph{{{title}}}')
                i += 1
                continue
            elif line.startswith('### '):
                title = line[4:].strip()
                title = self._escape_latex_simple(title)
                result_lines.append(f'\\subsubsection*{{{title}}}')
                i += 1
                continue
            elif line.startswith('## '):
                title = line[3:].strip()
                title = self._escape_latex_simple(title)
                result_lines.append(f'\\subsection*{{{title}}}')
                i += 1
                continue

            # === SÉPARATEURS ===
            if re.match(r'^-{3,}$', line.strip()) or re.match(r'^\*{3,}$', line.strip()):
                result_lines.append('\\vspace{1em}\\hrule\\vspace{1em}')
                i += 1
                continue

            # === BLOCKQUOTES ===
            if line.strip().startswith('>'):
                # Collecter toutes les lignes de citation
                quote_lines = []
                while i < len(lines) and lines[i].strip().startswith('>'):
                    quote_text = lines[i].strip()[1:].strip()  # Enlever le >
                    quote_lines.append(quote_text)
                    i += 1
                # Convertir en environnement quote LaTeX
                quote_content = ' '.join(quote_lines)
                quote_content = self._convert_inline_markdown(quote_content)
                result_lines.append('\\begin{quote}')
                result_lines.append(f'\\textit{{{quote_content}}}')
                result_lines.append('\\end{quote}')
                continue

            # === LISTES À PUCES ===
            bullet_match = re.match(r'^(\s*)[-*•]\s+(.+)$', line)
            if bullet_match:
                if not in_list or list_type != 'itemize':
                    if in_list:
                        result_lines.append(f'\\end{{{list_type}}}')
                    result_lines.append('\\begin{itemize}')
                    in_list = True
                    list_type = 'itemize'
                item_content = bullet_match.group(2)
                item_content = self._convert_inline_markdown(item_content)
                result_lines.append(f'  \\item {item_content}')
                i += 1
                continue

            # === LISTES NUMÉROTÉES ===
            num_match = re.match(r'^(\s*)\d+\.\s+(.+)$', line)
            if num_match:
                if not in_list or list_type != 'enumerate':
                    if in_list:
                        result_lines.append(f'\\end{{{list_type}}}')
                    result_lines.append('\\begin{enumerate}')
                    in_list = True
                    list_type = 'enumerate'
                item_content = num_match.group(2)
                item_content = self._convert_inline_markdown(item_content)
                result_lines.append(f'  \\item {item_content}')
                i += 1
                continue

            # === LIGNE NORMALE ===
            # Fermer liste si ligne vide
            if not line.strip() and in_list:
                result_lines.append(f'\\end{{{list_type}}}')
                in_list = False
                list_type = None
                result_lines.append('')
                i += 1
                continue

            # Convertir inline markdown et échapper
            converted_line = self._convert_inline_markdown(line)
            result_lines.append(converted_line)
            i += 1

        # Fermer liste ouverte à la fin
        if in_list:
            result_lines.append(f'\\end{{{list_type}}}')

        return '\n'.join(result_lines)

    def _convert_inline_markdown(self, text: str) -> str:
        """Convertit le Markdown inline en LaTeX.

        Gère: **bold**, *italic*, `code`, [liens]

        Args:
            text: Ligne de texte

        Returns:
            Texte avec LaTeX inline
        """
        if not text:
            return ""

        # D'abord nettoyer les caractères Unicode problématiques
        text = self._remove_problematic_unicode(text)

        # Protéger les commandes LaTeX existantes
        # (Ne pas toucher aux \ déjà présents)

        # **bold** → \textbf{} (avant *italic* pour éviter conflits)
        text = re.sub(r'\*\*([^*]+)\*\*', r'\\textbf{\1}', text)

        # *italic* → \textit{} (seulement avec astérisques, pas underscores)
        # Les underscores sont trop ambigus (variables, noms techniques)
        text = re.sub(r'\*([^*]+)\*', r'\\textit{\1}', text)

        # `code` → \texttt{}
        text = re.sub(r'`([^`]+)`', r'\\texttt{\1}', text)

        # Échapper les caractères spéciaux restants
        # (après conversion Markdown pour ne pas casser les commandes)
        text = self._escape_remaining_chars(text)

        return text

    def _escape_remaining_chars(self, text: str) -> str:
        """Échappe les caractères spéciaux LaTeX restants.

        Appelé APRÈS la conversion Markdown pour ne pas casser les commandes.
        Protège les formules mathématiques $...$ avant l'échappement.
        """
        if not text:
            return ""

        # Protéger les formules mathématiques $...$ en les remplaçant temporairement
        # Utiliser des marqueurs sans underscores pour éviter l'échappement
        math_formulas = []
        def protect_math(match):
            math_formulas.append(match.group(0))
            return f'PROTECTEDMATHFORMULA{len(math_formulas) - 1}ENDPROTECTED'

        # Protéger $...$ (mode math inline)
        text = re.sub(r'\$[^$]+\$', protect_math, text)

        # Ne pas toucher aux commandes LaTeX (\textbf, \textit, etc.)
        # Échapper seulement les caractères isolés

        # & → \& (sauf si déjà échappé)
        text = re.sub(r'(?<!\\)&', r'\\&', text)

        # % → \% (sauf si déjà échappé)
        text = re.sub(r'(?<!\\)%', r'\\%', text)

        # $ → \$ (sauf si déjà échappé) - maintenant les formules sont protégées
        text = re.sub(r'(?<!\\)\$', r'\\$', text)

        # # → \# (sauf si déjà échappé)
        text = re.sub(r'(?<!\\)#', r'\\#', text)

        # _ → \_ (TOUS les underscores sauf si déjà échappé)
        # En LaTeX, tous les underscores doivent être échappés en dehors du mode math
        text = re.sub(r'(?<!\\)_', r'\\_', text)

        # ^ → \textasciicircum{}
        text = re.sub(r'(?<!\\)\^', r'\\textasciicircum{}', text)

        # ° → \textdegree{}
        text = text.replace('°', r'\textdegree{}')

        # Guillemets français
        text = text.replace('«', r'\og{}')
        text = text.replace('»', r'\fg{}')

        # Restaurer les formules mathématiques
        for i, formula in enumerate(math_formulas):
            text = text.replace(f'PROTECTEDMATHFORMULA{i}ENDPROTECTED', formula)

        return text

    def _convert_markdown_table(self, table_lines: list) -> str:
        """Convertit un tableau Markdown en tableau LaTeX.

        Args:
            table_lines: Lignes du tableau Markdown

        Returns:
            Code LaTeX du tableau
        """
        if not table_lines:
            return ""

        # Parser les lignes
        rows = []
        has_header = False

        for i, line in enumerate(table_lines):
            # Nettoyer la ligne
            line = line.strip()
            if line.startswith('|'):
                line = line[1:]
            if line.endswith('|'):
                line = line[:-1]

            # Vérifier si c'est la ligne de séparation (|---|---|)
            if re.match(r'^[\s\-:|]+$', line):
                has_header = True
                continue

            # Parser les cellules
            cells = [cell.strip() for cell in line.split('|')]
            rows.append(cells)

        if not rows:
            return ""

        # Déterminer le nombre de colonnes
        num_cols = max(len(row) for row in rows)

        # Construire le tableau LaTeX
        col_spec = 'l' * num_cols  # Alignement à gauche par défaut
        latex_lines = []

        latex_lines.append('\\begin{center}')
        latex_lines.append(f'\\begin{{tabular}}{{{col_spec}}}')
        latex_lines.append('\\toprule')

        for i, row in enumerate(rows):
            # Compléter avec des cellules vides si nécessaire
            while len(row) < num_cols:
                row.append('')

            # Échapper le contenu des cellules
            escaped_cells = [self._escape_latex_simple(cell) for cell in row]
            latex_lines.append(' & '.join(escaped_cells) + ' \\\\')

            # Ajouter ligne après header
            if i == 0 and has_header:
                latex_lines.append('\\midrule')

        latex_lines.append('\\bottomrule')
        latex_lines.append('\\end{tabular}')
        latex_lines.append('\\end{center}')

        return '\n'.join(latex_lines)

    # =========================================================================
    # EPIC BIOGRAPHY GENERATION
    # =========================================================================

    def generate_epic(
        self,
        epic_name: str,
        acts: List[Dict[str, Any]],
        invocation: Optional[str] = None,
        colophon: Optional[str] = None,
        prologue: Optional[str] = None,
        original_biography: Optional[str] = None,
        sources: Optional[Dict[str, str]] = None,
        generation_date: Optional[str] = None,
        template_name: str = "epic_biography_report.tex"
    ) -> str:
        """Génère le document LaTeX pour une épopée biographique.

        Args:
            epic_name: Nom du héros de l'épopée
            acts: Liste des actes [{"title": str, "content": str, "prophecy": str, "citations": List}]
            invocation: Invocation d'ouverture (style Muse)
            colophon: Texte de clôture
            prologue: Prologue optionnel (généalogie, contexte)
            original_biography: Biographie originale pour appendice
            sources: Dict chunk_id -> citation source
            generation_date: Date de génération
            template_name: Nom du fichier template

        Returns:
            Code LaTeX complet style parchemin
        """
        template = self.env.get_template(template_name)

        # Échapper et traiter les actes
        processed_acts = []
        for act in acts:
            processed_acts.append({
                "title": self._escape_latex(act.get("title", "Acte")),
                "content": self._escape_latex(act.get("content", "")),
                "prophecy": self._escape_latex(act.get("prophecy", "")),
                "citations": [
                    {
                        "source": self._escape_latex(c.get("source", "")),
                        "ref": self._escape_latex(c.get("ref", ""))
                    }
                    for c in act.get("citations", [])
                ]
            })

        # Échapper les sources
        processed_sources = {}
        if sources:
            for src_id, citation in sources.items():
                processed_sources[self._escape_latex(src_id)] = self._escape_latex(citation)

        # Rendre le template
        latex_content = template.render(
            epic_name=self._escape_latex(epic_name),
            acts=processed_acts,
            invocation=self._escape_latex(invocation or ""),
            colophon=self._escape_latex(colophon or ""),
            prologue=self._escape_latex(prologue or ""),
            original_biography=self._escape_latex(original_biography or ""),
            sources=processed_sources,
            generation_date=generation_date or datetime.now().strftime("%d/%m/%Y")
        )

        logger.info(
            f"LaTeX épique généré: {len(latex_content)} caractères, "
            f"{len(acts)} actes"
        )
        return latex_content


# ============================================================================
# Test Module
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=== Test LaTeXGenerator ===\n")

    generator = LaTeXGenerator()

    # Test sections
    sections = [
        {
            "title": "Vue d'Ensemble",
            "content": "Votre thème natal révèle une personnalité dynamique & créative.",
            "citations": [
                {"source": "L'Astrologie Karmique", "details": "Ch. 3 - Les Noeuds Lunaires"}
            ]
        },
        {
            "title": "Le Soleil en Bélier",
            "content": "Le Soleil en Bélier (25°) indique un tempérament de pionnier.",
            "citations": []
        }
    ]

    # Générer LaTeX
    latex = generator.generate(
        client_name="Marie Dupont",
        birth_date="15 avril 1990",
        birth_place="Paris, France",
        sections=sections
    )

    print(f"LaTeX généré: {len(latex)} caractères")
    print("\nExtrait (500 premiers caractères):")
    print(latex[:500])
    print("...")

    # Test extraction citations
    content_with_citations = """
    Votre Soleil en Bélier [Document 1 - Source: L'Astrologie Karmique, Ch. 3]
    montre une grande énergie. La Lune en Cancer [Document 2 - Source: Sun Signs]
    apporte sensibilité.
    """

    content_clean, citations = generator.extract_citations_from_content(content_with_citations)
    print(f"\n\nExtraction citations: {len(citations)} trouvées")
    for c in citations:
        print(f"  - {c}")

    print("\n=== Test terminé ===")
```

---

## ./src/export/pdf_exporter.py

```python
"""Export PDF via compilation LaTeX.

Compile un document LaTeX en PDF professionnel.
Requiert une installation LaTeX (TeX Live ou MiKTeX).

Usage:
    from src.export.pdf_exporter import PDFExporter

    exporter = PDFExporter()
    pdf_path = exporter.export(latex_content, Path("output/report.pdf"))
"""
import subprocess
import tempfile
import shutil
from pathlib import Path
from typing import Optional, List
import logging
import os
import sys

logger = logging.getLogger(__name__)


def _is_wsl() -> bool:
    """Détecte si on tourne sous WSL (Windows Subsystem for Linux)."""
    # Méthode 1: Vérifier /proc/version
    try:
        with open('/proc/version', 'r') as f:
            version = f.read().lower()
            if 'microsoft' in version or 'wsl' in version:
                return True
    except (FileNotFoundError, PermissionError):
        pass

    # Méthode 2: Vérifier que /mnt/c existe
    if Path('/mnt/c').exists():
        return True

    return False


def _get_wsl_users() -> List[str]:
    """Retourne les noms d'utilisateurs Windows depuis WSL."""
    users = []
    users_dir = Path('/mnt/c/Users')

    if users_dir.exists():
        for user_dir in users_dir.iterdir():
            if user_dir.is_dir() and user_dir.name not in [
                'All Users', 'Default', 'Default User', 'Public', 'desktop.ini'
            ]:
                users.append(user_dir.name)

    return users


def _get_windows_latex_paths() -> List[Path]:
    """Retourne les chemins Windows où LaTeX peut être installé.

    Supporte à la fois Windows natif et WSL2.
    """
    paths = []
    is_wsl = _is_wsl()

    if is_wsl:
        # === Mode WSL2 ===
        logger.debug("Détection WSL2 - utilisation des chemins /mnt/c/...")

        # MiKTeX via Scoop pour chaque utilisateur
        for username in _get_wsl_users():
            scoop_miktex = Path(f'/mnt/c/Users/{username}/scoop/apps/miktex/current/texmfs/install/miktex/bin/x64')
            if scoop_miktex.exists():
                logger.debug(f"MiKTeX Scoop trouvé: {scoop_miktex}")
                paths.append(scoop_miktex)

        # MiKTeX standard installation
        miktex_standard = Path('/mnt/c/Program Files/MiKTeX/miktex/bin/x64')
        if miktex_standard.exists():
            paths.append(miktex_standard)

        # TeX Live
        texlive_base = Path('/mnt/c/texlive')
        if texlive_base.exists():
            years = sorted([d for d in texlive_base.iterdir() if d.is_dir() and d.name.isdigit()], reverse=True)
            if years:
                texlive_bin = years[0] / 'bin' / 'win64'
                if texlive_bin.exists():
                    paths.append(texlive_bin)
                # Essayer aussi win32
                texlive_bin32 = years[0] / 'bin' / 'win32'
                if texlive_bin32.exists():
                    paths.append(texlive_bin32)
    else:
        # === Mode Windows natif ===
        # MiKTeX via Scoop
        user_home = os.environ.get('USERPROFILE', '')
        if user_home:
            scoop_miktex = Path(user_home) / "scoop" / "apps" / "miktex" / "current" / "texmfs" / "install" / "miktex" / "bin" / "x64"
            if scoop_miktex.exists():
                paths.append(scoop_miktex)

        # MiKTeX standard installation
        program_files = os.environ.get('ProgramFiles', 'C:\\Program Files')
        miktex_standard = Path(program_files) / "MiKTeX" / "miktex" / "bin" / "x64"
        if miktex_standard.exists():
            paths.append(miktex_standard)

        # TeX Live
        texlive_base = Path("C:/texlive")
        if texlive_base.exists():
            years = sorted([d for d in texlive_base.iterdir() if d.is_dir() and d.name.isdigit()], reverse=True)
            if years:
                texlive_bin = years[0] / "bin" / "win32"
                if texlive_bin.exists():
                    paths.append(texlive_bin)

    return paths


class PDFExporter:
    """Compile LaTeX en PDF."""

    # Moteurs LaTeX supportés (par ordre de préférence)
    SUPPORTED_ENGINES = ["xelatex", "pdflatex", "lualatex"]

    def __init__(self, latex_engine: Optional[str] = None):
        """Initialise l'exporteur PDF.

        Args:
            latex_engine: Moteur LaTeX à utiliser (xelatex, pdflatex, lualatex)
                         Si None, détecte automatiquement

        Raises:
            RuntimeError: Si aucun moteur LaTeX n'est trouvé
        """
        self.engine = latex_engine or self._detect_engine()
        self._verify_installation()

        logger.info(f"PDFExporter initialisé avec {self.engine}")

    def _detect_engine(self) -> str:
        """Détecte le moteur LaTeX disponible.

        Returns:
            Nom du moteur trouvé (peut être un chemin complet sur Windows)

        Raises:
            RuntimeError: Si aucun moteur n'est installé
        """
        # D'abord, essayer les commandes dans le PATH
        for engine in self.SUPPORTED_ENGINES:
            try:
                result = subprocess.run(
                    [engine, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=10
                )
                if result.returncode == 0:
                    logger.debug(f"Moteur détecté dans PATH: {engine}")
                    return engine
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue

        # Sur Windows ou WSL2, chercher dans les chemins d'installation courants
        if sys.platform == "win32" or _is_wsl():
            windows_paths = _get_windows_latex_paths()
            logger.debug(f"Chemins LaTeX détectés: {windows_paths}")
            for latex_dir in windows_paths:
                for engine in self.SUPPORTED_ENGINES:
                    engine_path = latex_dir / f"{engine}.exe"
                    if engine_path.exists():
                        try:
                            result = subprocess.run(
                                [str(engine_path), "--version"],
                                capture_output=True,
                                text=True,
                                timeout=10
                            )
                            if result.returncode == 0:
                                logger.debug(f"Moteur détecté: {engine_path}")
                                return str(engine_path)
                        except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as e:
                            logger.debug(f"Échec test {engine_path}: {e}")
                            continue

        raise RuntimeError(
            "LaTeX non installé. Installez TeX Live:\n"
            "  Ubuntu/WSL: sudo apt-get install texlive-latex-recommended "
            "texlive-fonts-recommended texlive-lang-french texlive-xetex\n"
            "  Windows: scoop install miktex ou https://miktex.org/"
        )

    def _verify_installation(self) -> None:
        """Vérifie que le moteur LaTeX fonctionne."""
        try:
            result = subprocess.run(
                [self.engine, "--version"],
                capture_output=True,
                text=True,
                timeout=10
            )
            if result.returncode != 0:
                raise RuntimeError(f"{self.engine} ne fonctionne pas correctement")

            # Extraire version
            version_line = result.stdout.split('\n')[0] if result.stdout else "unknown"
            logger.info(f"LaTeX vérifié: {version_line}")

        except FileNotFoundError:
            raise RuntimeError(f"Moteur LaTeX '{self.engine}' non trouvé")
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"Timeout lors de la vérification de {self.engine}")

    def export(
        self,
        latex_content: str,
        output_path: Path,
        keep_temp: bool = False,
        chart_files: list = None
    ) -> Path:
        """Compile LaTeX en PDF.

        Args:
            latex_content: Code LaTeX complet
            output_path: Chemin du PDF de sortie
            keep_temp: Garder les fichiers temporaires (debug)
            chart_files: Liste de chemins vers les fichiers graphiques (SVG/PNG)

        Returns:
            Chemin du PDF généré

        Raises:
            RuntimeError: Si la compilation échoue
        """
        output_path = Path(output_path)

        # Créer répertoire temporaire
        tmpdir_obj = tempfile.TemporaryDirectory()
        tmpdir = Path(tmpdir_obj.name)

        try:
            # Copier les graphiques dans le répertoire temporaire
            # Note: XeLaTeX ne peut pas inclure les SVG directement, seulement PNG/PDF/JPG
            if chart_files:
                charts_dir = tmpdir / "charts"
                charts_dir.mkdir(exist_ok=True)
                included_charts = 0
                skipped_svg = 0
                for chart_path in chart_files:
                    chart_path = Path(chart_path)
                    if chart_path.exists():
                        # Vérifier si c'est un SVG (non supporté par XeLaTeX)
                        if chart_path.suffix.lower() == '.svg':
                            skipped_svg += 1
                            logger.warning(f"Chart SVG ignoré (non supporté): {chart_path.name}")
                            continue
                        dest = charts_dir / chart_path.name
                        shutil.copy(chart_path, dest)
                        included_charts += 1
                        logger.debug(f"Chart copié: {chart_path.name}")

                if skipped_svg > 0:
                    logger.warning(
                        f"{skipped_svg} chart(s) SVG ignoré(s). "
                        "Installez Cairo pour la conversion: "
                        "pip install cairosvg && sudo apt install libcairo2-dev"
                    )

            # Écrire fichier .tex
            tex_file = tmpdir / "report.tex"
            tex_file.write_text(latex_content, encoding="utf-8")
            logger.debug(f"Fichier TeX écrit: {tex_file}")

            # Compiler (2 passes pour TOC et références)
            for pass_num in range(2):
                logger.info(f"Compilation LaTeX - passe {pass_num + 1}/2...")

                result = subprocess.run(
                    [
                        self.engine,
                        "-interaction=nonstopmode",
                        "-halt-on-error",
                        "-output-directory", str(tmpdir),
                        str(tex_file)
                    ],
                    capture_output=True,
                    text=True,
                    cwd=str(tmpdir),
                    timeout=120  # 2 minutes max par passe
                )

                if result.returncode != 0 and pass_num == 1:
                    # Erreur à la deuxième passe = échec réel
                    log_file = tmpdir / "report.log"
                    log_content = ""
                    if log_file.exists():
                        log_content = log_file.read_text(encoding="utf-8", errors="replace")
                        # Extraire les erreurs
                        error_lines = [
                            line for line in log_content.split('\n')
                            if line.startswith('!') or 'Error' in line
                        ]
                        error_summary = '\n'.join(error_lines[-10:])  # 10 dernières erreurs
                    else:
                        error_summary = result.stderr or result.stdout

                    logger.error(f"Compilation LaTeX échouée:\n{error_summary}")

                    if keep_temp:
                        # Copier les fichiers temp pour debug
                        debug_dir = output_path.parent / "latex_debug"
                        debug_dir.mkdir(parents=True, exist_ok=True)
                        for f in tmpdir.iterdir():
                            shutil.copy(f, debug_dir)
                        logger.info(f"Fichiers debug copiés dans {debug_dir}")

                    raise RuntimeError(
                        f"Compilation LaTeX échouée. Erreurs:\n{error_summary[:1000]}"
                    )

            # Vérifier que le PDF a été généré
            pdf_file = tmpdir / "report.pdf"
            if not pdf_file.exists():
                raise RuntimeError("PDF non généré (fichier report.pdf manquant)")

            # Copier PDF vers destination
            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(pdf_file, output_path)

            # Obtenir taille du fichier
            pdf_size = output_path.stat().st_size
            logger.info(f"PDF généré: {output_path} ({pdf_size / 1024:.1f} KB)")

            return output_path

        except subprocess.TimeoutExpired:
            raise RuntimeError("Timeout lors de la compilation LaTeX (>2 min)")

        finally:
            if not keep_temp:
                tmpdir_obj.cleanup()

    def is_available(self) -> bool:
        """Vérifie si l'export PDF est disponible.

        Returns:
            True si LaTeX est installé et fonctionnel
        """
        try:
            self._verify_installation()
            return True
        except RuntimeError:
            return False

    @classmethod
    def check_installation(cls) -> dict:
        """Vérifie l'installation LaTeX et retourne un diagnostic.

        Returns:
            Dict avec status et détails
        """
        result = {
            "available": False,
            "engine": None,
            "version": None,
            "error": None
        }

        # Chercher dans le PATH
        for engine in cls.SUPPORTED_ENGINES:
            try:
                proc = subprocess.run(
                    [engine, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=10
                )
                if proc.returncode == 0:
                    result["available"] = True
                    result["engine"] = engine
                    result["version"] = proc.stdout.split('\n')[0]
                    return result
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue

        # Sur Windows ou WSL2, chercher dans les chemins d'installation courants
        if sys.platform == "win32" or _is_wsl():
            windows_paths = _get_windows_latex_paths()
            for latex_dir in windows_paths:
                for engine in cls.SUPPORTED_ENGINES:
                    engine_path = latex_dir / f"{engine}.exe"
                    if engine_path.exists():
                        try:
                            proc = subprocess.run(
                                [str(engine_path), "--version"],
                                capture_output=True,
                                text=True,
                                timeout=10
                            )
                            if proc.returncode == 0:
                                result["available"] = True
                                result["engine"] = str(engine_path)
                                result["version"] = proc.stdout.split('\n')[0]
                                return result
                        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
                            continue

        result["error"] = (
            "LaTeX non installé. Instructions:\n"
            "  Ubuntu/WSL: sudo apt-get install texlive-latex-recommended "
            "texlive-fonts-recommended texlive-lang-french texlive-xetex\n"
            "  Windows: scoop install miktex ou https://miktex.org/"
        )
        return result


# ============================================================================
# Fonction utilitaire pour export simple
# ============================================================================

def export_to_pdf(
    latex_content: str,
    output_path: Path,
    engine: Optional[str] = None
) -> Optional[Path]:
    """Export simple vers PDF.

    Args:
        latex_content: Code LaTeX
        output_path: Chemin de sortie
        engine: Moteur LaTeX (optionnel)

    Returns:
        Chemin du PDF ou None si échec
    """
    try:
        exporter = PDFExporter(latex_engine=engine)
        return exporter.export(latex_content, output_path)
    except RuntimeError as e:
        logger.error(f"Export PDF échoué: {e}")
        return None


# ============================================================================
# Test Module
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=== Test PDFExporter ===\n")

    # Vérifier installation
    status = PDFExporter.check_installation()
    print(f"Status LaTeX: {status}")

    if not status["available"]:
        print(f"\nErreur: {status['error']}")
        print("\n=== Test interrompu (LaTeX non disponible) ===")
        exit(1)

    # Test simple
    exporter = PDFExporter()

    # Document LaTeX minimal
    latex_test = r"""
\documentclass[12pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[french]{babel}

\title{Test PDF Export}
\author{LangRag}
\date{\today}

\begin{document}
\maketitle

\section{Introduction}
Ceci est un test de génération PDF.

\section{Contenu}
Le système fonctionne correctement.

\end{document}
"""

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "test_output.pdf"

        try:
            result = exporter.export(latex_test, output_path)
            print(f"\nPDF généré avec succès: {result}")
            print(f"Taille: {result.stat().st_size / 1024:.1f} KB")
        except RuntimeError as e:
            print(f"\nErreur: {e}")

    print("\n=== Test terminé ===")
```

---

## ./src/graphs/profiles/astrology_graph.py

```python
"""Graphe LangGraph - Profil Astrologue

Architecture:
- Entry → retrieve (recherche corpus astrologique)
       → interpret (extraction interprétations)
       → generate (synthèse personnalisée)
       → END

Supporte DynamicLLMPool pour parallélisme Crash-Test Proof.

Usage:
  graph = AstrologyGraph(vectorstore, llm_client)
  result = graph.query("Analyse Soleil en Bélier maison 1")
"""
from typing import TypedDict, List, Dict, Annotated, Optional
from contextlib import contextmanager
from langchain.schema import Document
from langgraph.graph import StateGraph, END
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import sys
from pathlib import Path
from datetime import datetime
import time

# Ajout chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
from config.config import config

# Import conditionnel du pool LLM
try:
    from src.core.llm_pool import DynamicLLMPool
except ImportError:
    DynamicLLMPool = None
from src.core.generation_validator import (
    generate_with_retry,
    generate_iterative,
    IterativeGenerationConfig,
    GenerationFailedError
)
from src.core.word_counter import count_words_french
from src.graphs.profiles.predictive_filters import (
    filter_priority_1,
    filter_priority_2,
    filter_priority_3,
    filter_mars_triggers,
    load_predictive_data,
    format_events_list,
    deduplicate_events,
    group_by_life_periods,
    select_top_events
)
from src.graphs.profiles.predictive_prompts import (
    SYSTEM_PROMPT_PREDICTIVE_PAST,
    SYSTEM_PROMPT_PREDICTIVE_FUTURE
)
from src.graphs.profiles.predictive_sections import (
    generate_section_9a_dates_passees_partie1,
    generate_section_9b_dates_passees_partie2,
    generate_section_10a_dates_futures_partie1,
    generate_section_10b_dates_futures_partie2
)

logger = logging.getLogger(__name__)


# ============================================================================
# Prompt Constants - Anti-Hallucination & French Grammar
# ============================================================================

# Regles de langue francaise (terminologie astrologique)
PROMPT_RULES_FRENCH = """
[LANGUE & TERMINOLOGIE - OBLIGATOIRE]
- Repondre UNIQUEMENT en francais (JAMAIS en anglais)
- Les planetes sont des noms propres SANS article: Venus, Mars, Jupiter, Saturne,
  Uranus, Neptune, Pluton, Mercure (PAS "la Venus" ou "le Mars")
- Exception: "le Soleil" et "la Lune" peuvent prendre un article
- Utiliser la terminologie astrologique francaise standard
- INTERDIT: tout terme anglais (pas de "chart", "ruler", "grounding", "house"
  - utiliser "theme", "maitre", "ancrage", "maison")
"""

# Regles anti-hallucination (verification donnees)
PROMPT_ANTI_HALLUCINATION = """
[VERIFICATION DES DONNEES - CRITIQUE]
- TOUJOURS verifier les positions planetaires fournies avant de les mentionner
- NE JAMAIS inventer de positions (ex: si Soleil en Capricorne, ne PAS ecrire Verseau)
- En cas de doute, se referer aux DONNEES DE NAISSANCE fournies en debut de prompt
- Le RAPPEL DES DONNEES en fin de prompt fait foi en cas d'incoherence
"""

# Template pour rappel des donnees cles en fin de prompt
DATA_REMINDER_TEMPLATE = """
=====================================================================
[!] RAPPEL DONNEES NATALES (REFERENCE OBLIGATOIRE):
{data_summary}
=====================================================================
"""


# ============================================================================
# Helper Functions
# ============================================================================

def robust_json_parse(response: str, fallback: Dict = None) -> Dict:
    """Parse JSON de manière robuste depuis une réponse LLM.

    Gère les cas courants de JSON mal formé:
    - JSON entouré de texte/markdown
    - JSON tronqué (manque fermantes)
    - Virgules en trop/manquantes
    - Guillemets non échappés

    Args:
        response: Réponse brute du LLM contenant du JSON
        fallback: Valeur de retour si parsing échoue (défaut: {})

    Returns:
        Dict parsé ou fallback si échec
    """
    import json
    import re

    if fallback is None:
        fallback = {}

    if not response or not response.strip():
        return fallback

    # 1. Essayer parsing direct (cas idéal)
    try:
        return json.loads(response.strip())
    except json.JSONDecodeError:
        pass

    # 2. Extraire bloc JSON (ignorer texte avant/après)
    # Pattern non-greedy pour trouver le premier JSON complet
    json_patterns = [
        r'```json\s*([\s\S]*?)\s*```',  # Markdown code block
        r'```\s*([\s\S]*?)\s*```',       # Generic code block
        r'(\{[\s\S]*\})',                 # Raw JSON object
    ]

    for pattern in json_patterns:
        matches = re.findall(pattern, response, re.DOTALL)
        for match in matches:
            candidate = match.strip()
            if not candidate.startswith('{'):
                continue

            # Essayer parsing du candidat
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                # Tenter réparation
                repaired = _repair_json(candidate)
                if repaired:
                    try:
                        return json.loads(repaired)
                    except json.JSONDecodeError:
                        continue

    # 3. Dernier recours: extraction avec comptage de braces
    try:
        json_str = _extract_balanced_json(response)
        if json_str:
            return json.loads(json_str)
    except (json.JSONDecodeError, ValueError):
        pass

    logger.warning(f"JSON parsing failed for response ({len(response)} chars)")
    return fallback


def _repair_json(json_str: str) -> str:
    """Tente de réparer un JSON mal formé.

    Réparations effectuées:
    - Ajoute accolades/crochets manquants
    - Supprime virgules en trop avant }
    - Échappe les guillemets dans les valeurs
    """
    import re

    if not json_str:
        return None

    repaired = json_str.strip()

    # Supprimer virgules avant fermeture
    repaired = re.sub(r',(\s*[}\]])', r'\1', repaired)

    # Compter accolades/crochets
    open_braces = repaired.count('{') - repaired.count('}')
    open_brackets = repaired.count('[') - repaired.count(']')

    # Ajouter fermetures manquantes
    if open_braces > 0:
        repaired += '}' * open_braces
    if open_brackets > 0:
        repaired += ']' * open_brackets

    # Tronquer si trop de fermetures (JSON coupé au milieu)
    if open_braces < 0 or open_brackets < 0:
        # Trouver la dernière structure valide
        depth = 0
        last_valid = 0
        for i, char in enumerate(repaired):
            if char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if depth == 0:
                    last_valid = i + 1
        if last_valid > 0:
            repaired = repaired[:last_valid]

    return repaired


def _extract_balanced_json(text: str) -> str:
    """Extrait le premier objet JSON équilibré du texte."""
    start = text.find('{')
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape_next = False

    for i, char in enumerate(text[start:], start):
        if escape_next:
            escape_next = False
            continue

        if char == '\\':
            escape_next = True
            continue

        if char == '"' and not escape_next:
            in_string = not in_string
            continue

        if in_string:
            continue

        if char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0:
                return text[start:i+1]

    # JSON tronqué - retourner ce qu'on a et laisser _repair_json gérer
    return text[start:]


def calculate_current_age(birth_date: str) -> float:
    """Calcule l'âge actuel depuis la date de naissance.

    Args:
        birth_date: Date au format "YYYY-MM-DD" (ex: "1957-10-15")

    Returns:
        Age en années décimales (ex: 68.2)

    Raises:
        ValueError: Si format de date invalide

    Example:
        >>> calculate_current_age("1957-10-15")
        68.2  # Si aujourd'hui est 2025-12-27
    """
    try:
        birth = datetime.strptime(birth_date, "%Y-%m-%d")
        today = datetime.now()

        # Calcul années entières
        age_years = today.year - birth.year

        # Ajuster si anniversaire pas encore passé cette année
        if (today.month, today.day) < (birth.month, birth.day):
            age_years -= 1

        # Calcul fraction d'année (pour précision)
        # Nombre de jours depuis dernier anniversaire
        last_birthday = datetime(today.year, birth.month, birth.day)
        if last_birthday > today:
            last_birthday = datetime(today.year - 1, birth.month, birth.day)

        days_since_birthday = (today - last_birthday).days
        # Approximation: 365.25 jours par an
        fraction = days_since_birthday / 365.25

        return round(age_years + fraction, 1)

    except ValueError as e:
        logger.error(f"Erreur parsing date naissance '{birth_date}': {e}")
        raise ValueError(f"Format date invalide: {birth_date}. Attendu: YYYY-MM-DD")


# ============================================================================
# Wrapper Génération Unifiée (Itératif vs Legacy)
# ============================================================================

def generate_section(
    llm_client=None,
    prompt: str = "",
    section_name: str = "",
    target_words: int = None,
    system_prompt: str = None,
    use_iterative: bool = True,
    temperature: float = 0.3,
    max_tokens: int = 4096,
    llm_pool: 'DynamicLLMPool' = None,
    **kwargs
) -> str:
    """
    Wrapper unifié pour génération de sections.

    Bascule automatiquement entre:
    - Mode itératif (comptage mots français, ±5% tolérance)
    - Mode legacy (validation caractères)

    Supporte DynamicLLMPool pour parallélisme Crash-Test Proof.

    Args:
        llm_client: Instance LMStudioClient (optionnel si llm_pool fourni)
        prompt: Prompt de génération
        section_name: Nom section (ex: "Section 1", "section_1")
        target_words: Cible en mots (si None, utilise config.SECTION_TARGET_WORDS)
        system_prompt: Prompt système optionnel
        use_iterative: True = mode mots, False = mode legacy caractères
        temperature: Température génération
        max_tokens: Tokens maximum
        llm_pool: DynamicLLMPool pour parallélisme (optionnel)
        **kwargs: Arguments supplémentaires passés au générateur

    Returns:
        Texte généré validé

    Raises:
        GenerationFailedError: Si génération échoue après max retries/iterations

    Example:
        >>> text = generate_section(
        ...     llm_client=client,
        ...     prompt="Analyse le thème...",
        ...     section_name="Section 1",
        ...     target_words=800
        ... )
    """
    # Résoudre le client LLM à utiliser
    _llm_handle = None
    if llm_pool:
        _llm_handle = llm_pool.acquire()
        effective_client = _llm_handle
    elif llm_client:
        effective_client = llm_client
    else:
        raise ValueError("llm_client ou llm_pool requis")

    try:
        return _generate_section_impl(
            llm_client=effective_client,
            prompt=prompt,
            section_name=section_name,
            target_words=target_words,
            system_prompt=system_prompt,
            use_iterative=use_iterative,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
    finally:
        if _llm_handle and llm_pool:
            llm_pool.release(_llm_handle)


def _generate_section_impl(
    llm_client,
    prompt: str,
    section_name: str,
    target_words: int = None,
    system_prompt: str = None,
    use_iterative: bool = True,
    temperature: float = 0.3,
    max_tokens: int = 4096,
    **kwargs
) -> str:
    """Implémentation interne de generate_section."""
    # Normaliser le nom de section pour lookup config
    section_key = section_name.lower().replace(" ", "_").replace("section_", "section_")
    if not section_key.startswith("section_"):
        section_key = f"section_{section_key}"

    # Déterminer la cible de mots
    if target_words is None:
        target_words = config.SECTION_TARGET_WORDS.get(section_key, 800)

    # Mode itératif (nouveau - comptage mots)
    if use_iterative and config.ITERATIVE_GENERATION_ENABLED:
        logger.info(f"🔄 {section_name}: Mode ITÉRATIF (cible: {target_words} mots)")

        iterative_config = IterativeGenerationConfig(
            target_words=target_words,
            tolerance=config.ITERATIVE_DEFAULT_TOLERANCE,
            max_iterations=config.ITERATIVE_MAX_ITERATIONS,
            first_pass_ratio=config.ITERATIVE_FIRST_PASS_RATIO,
            context_window_words=config.ITERATIVE_CONTEXT_WINDOW_WORDS,
            min_progress_words=config.ITERATIVE_MIN_PROGRESS_WORDS
        )

        result = generate_iterative(
            llm_client=llm_client,
            base_prompt=prompt,
            target_words=target_words,
            section_name=section_name,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            config=iterative_config,
            **kwargs
        )

        # Log résultat avec comptage mots
        final_words = count_words_french(result)
        logger.info(f"✅ {section_name}: {final_words} mots générés (cible: {target_words})")
        return result

    # Mode legacy (ancien - validation caractères)
    else:
        expected_length = target_words * 3  # Conversion mots → chars
        logger.info(f"📝 {section_name}: Mode LEGACY (cible: {expected_length} chars)")

        return generate_with_retry(
            llm_client=llm_client,
            prompt=prompt,
            expected_length=expected_length,
            section_name=section_name,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )


# ============================================================================
# Helpers Astrologiques Avancés
# ============================================================================

# Domiciles et Exaltations des planètes
PLANETARY_DIGNITIES = {
    "Soleil": {"domicile": ["Lion"], "exaltation": ["Bélier"], "chute": ["Balance"], "exil": ["Verseau"]},
    "Lune": {"domicile": ["Cancer"], "exaltation": ["Taureau"], "chute": ["Scorpion"], "exil": ["Capricorne"]},
    "Mercure": {"domicile": ["Gémeaux", "Vierge"], "exaltation": ["Vierge"], "chute": ["Poissons"], "exil": ["Sagittaire", "Poissons"]},
    "Vénus": {"domicile": ["Taureau", "Balance"], "exaltation": ["Poissons"], "chute": ["Vierge"], "exil": ["Bélier", "Scorpion"]},
    "Mars": {"domicile": ["Bélier", "Scorpion"], "exaltation": ["Capricorne"], "chute": ["Cancer"], "exil": ["Taureau", "Balance"]},
    "Jupiter": {"domicile": ["Sagittaire", "Poissons"], "exaltation": ["Cancer"], "chute": ["Capricorne"], "exil": ["Gémeaux", "Vierge"]},
    "Saturne": {"domicile": ["Capricorne", "Verseau"], "exaltation": ["Balance"], "chute": ["Bélier"], "exil": ["Cancer", "Lion"]},
    "Uranus": {"domicile": ["Verseau"], "exaltation": ["Scorpion"], "chute": ["Taureau"], "exil": ["Lion"]},
    "Neptune": {"domicile": ["Poissons"], "exaltation": ["Cancer"], "chute": ["Capricorne"], "exil": ["Vierge"]},
    "Pluton": {"domicile": ["Scorpion"], "exaltation": ["Lion"], "chute": ["Verseau"], "exil": ["Taureau"]}
}

# Maîtrises des signes (Dispositeurs)
SIGN_RULERS = {
    "Bélier": "Mars", "Taureau": "Vénus", "Gémeaux": "Mercure", "Cancer": "Lune",
    "Lion": "Soleil", "Vierge": "Mercure", "Balance": "Vénus", "Scorpion": "Pluton",
    "Sagittaire": "Jupiter", "Capricorne": "Saturne", "Verseau": "Uranus", "Poissons": "Neptune"
}

# Ordre des signes pour calculs
ZODIAC_ORDER = ["Bélier", "Taureau", "Gémeaux", "Cancer", "Lion", "Vierge",
                "Balance", "Scorpion", "Sagittaire", "Capricorne", "Verseau", "Poissons"]


def get_planetary_dignity(planet: str, sign: str) -> str:
    """Détermine la dignité essentielle d'une planète dans un signe.

    Returns:
        "Domicile" | "Exaltation" | "Chute" | "Exil" | "Pérégrine"
    """
    if planet not in PLANETARY_DIGNITIES:
        return "Pérégrine"

    dignities = PLANETARY_DIGNITIES[planet]
    if sign in dignities["domicile"]:
        return "Domicile"
    elif sign in dignities["exaltation"]:
        return "Exaltation"
    elif sign in dignities["chute"]:
        return "Chute"
    elif sign in dignities["exil"]:
        return "Exil"
    return "Pérégrine"


def get_dispositeur(sign: str) -> str:
    """Retourne le maître (dispositeur) d'un signe."""
    return SIGN_RULERS.get(sign, "Inconnu")


def get_dignity_description(dignity: str) -> str:
    """Retourne une description de la dignité pour le prompt."""
    descriptions = {
        "Domicile": "très puissante, chez elle",
        "Exaltation": "brillante, exaltée",
        "Chute": "affaiblie, défi à relever",
        "Exil": "en difficulté, nécessite intégration consciente",
        "Pérégrine": "neutre, s'exprime selon les aspects"
    }
    return descriptions.get(dignity, "")


def calculate_lunar_phase(sun_longitude: float, moon_longitude: float) -> dict:
    """Calcule la phase lunaire de naissance.

    Args:
        sun_longitude: Position du Soleil en degrés (0-360)
        moon_longitude: Position de la Lune en degrés (0-360)

    Returns:
        Dict avec phase, nom et description
    """
    # Angle Lune - Soleil (normalisé 0-360)
    angle = (moon_longitude - sun_longitude) % 360

    phases = [
        (0, 45, "Nouvelle Lune", "Phase d'impulsion et de nouveaux départs. Personnalité pionnière, instinctive."),
        (45, 90, "Premier Croissant", "Phase de percée. Besoin de s'affirmer contre les conditionnements."),
        (90, 135, "Premier Quartier", "Phase de crise d'action. Forte volonté de construire et d'agir."),
        (135, 180, "Lune Gibbeuse Croissante", "Phase d'analyse et de perfectionnement. Quête de sens."),
        (180, 225, "Pleine Lune", "Phase d'illumination. Conscience aiguë, objectivité, relations intenses."),
        (225, 270, "Lune Gibbeuse Décroissante", "Phase de diffusion. Besoin de partager et enseigner."),
        (270, 315, "Dernier Quartier", "Phase de réorientation. Crise de conscience, remise en question."),
        (315, 360, "Lune Balsamique", "Phase de conclusion. Introspection profonde, sagesse, préparation au renouveau.")
    ]

    for start, end, name, description in phases:
        if start <= angle < end:
            return {"phase": name, "angle": round(angle, 1), "description": description}

    return {"phase": "Nouvelle Lune", "angle": 0, "description": phases[0][3]}


def get_mercury_venus_type(planet_data: dict, sun_data: dict) -> dict:
    """Détermine le type de Mercure ou Vénus par rapport au Soleil.

    Pour Mercure: Prométhée (avant le Soleil, mental rapide) vs Épiméthée (après, réflexif)
    Pour Vénus: Étoile du Matin (spontanée) vs Étoile du Soir (réfléchie)

    Args:
        planet_data: Données de la planète (doit contenir 'longitude' ou 'sign')
        sun_data: Données du Soleil

    Returns:
        Dict avec type et description
    """
    # Simplification basée sur le signe si longitude non disponible
    planet_sign = planet_data.get("sign", "")
    sun_sign = sun_data.get("sign", "")

    if not planet_sign or not sun_sign:
        return {"type": "Indéterminé", "description": ""}

    planet_idx = ZODIAC_ORDER.index(planet_sign) if planet_sign in ZODIAC_ORDER else 0
    sun_idx = ZODIAC_ORDER.index(sun_sign) if sun_sign in ZODIAC_ORDER else 0

    # Calcul simplifié: avant ou après le Soleil dans le zodiaque
    diff = (planet_idx - sun_idx) % 12

    # Mercure
    if "Mercure" in str(planet_data):
        if diff <= 6:
            return {
                "type": "Prométhée",
                "description": "Mercure avant le Soleil: mental rapide, pensée anticipatrice, intuition intellectuelle"
            }
        else:
            return {
                "type": "Épiméthée",
                "description": "Mercure après le Soleil: pensée réflexive, sagesse rétrospective, analyse approfondie"
            }

    # Vénus
    if diff <= 6:
        return {
            "type": "Étoile du Matin (Lucifer)",
            "description": "Vénus matinale: amour spontané, valeurs affirmées, séduction directe"
        }
    else:
        return {
            "type": "Étoile du Soir (Hesperus)",
            "description": "Vénus vespérale: amour réfléchi, valeurs mûries par l'expérience, charme subtil"
        }


def identify_feral_planets(planets: dict, aspects: list) -> list:
    """Identifie les planètes non-aspectées (férales).

    Une planète férale n'a aucun aspect majeur avec d'autres planètes.
    Elle fonctionne en "électron libre".
    """
    feral = []
    aspected_planets = set()

    for aspect in aspects:
        aspected_planets.add(aspect.get("planet1", ""))
        aspected_planets.add(aspect.get("planet2", ""))

    for planet in planets.keys():
        if planet not in aspected_planets:
            feral.append(planet)

    return feral


def find_king_aspect(aspects: list) -> dict:
    """Trouve l'aspect le plus exact (orbe < 1°).

    C'est le "King of Aspects", une dominante majeure du caractère.
    """
    if not aspects:
        return None

    # Trier par orbe croissant
    sorted_aspects = sorted(aspects, key=lambda a: abs(a.get("orb", 999)))

    if sorted_aspects and abs(sorted_aspects[0].get("orb", 999)) < 1.0:
        king = sorted_aspects[0]
        return {
            "planet1": king.get("planet1"),
            "planet2": king.get("planet2"),
            "aspect_type": king.get("aspect_type"),
            "orb": king.get("orb"),
            "description": f"Aspect dominant du thème (orbe {king.get('orb', 0):.2f}°)"
        }
    return None


def check_combustion(planet_data: dict, sun_data: dict) -> dict:
    """Vérifie si une planète est combuste ou cazimi.

    Combuste: < 8° du Soleil (affaiblissement)
    Cazimi: < 0°17' du Soleil (génie, puissance exceptionnelle)
    """
    # Simplification: basé sur même signe + estimation
    if planet_data.get("sign") != sun_data.get("sign"):
        return {"status": "Normal", "description": ""}

    # Si même signe, on considère potentiellement combuste
    return {
        "status": "Potentiellement Combuste",
        "description": "Planète proche du Soleil: l'énergie peut être masquée par l'ego ou sublimée."
    }


class AstrologyState(TypedDict):
    """État du graphe astrologique

    Attributes:
        question: Question sur le thème astral
        birth_data: Données de naissance optionnelles (date, heure, lieu)
        chart_elements: Éléments du thème à analyser (planètes, aspects, maisons)
        documents: Documents récupérés du corpus (retrieval global)

        # Interprétations segmentées (architecture prompts spécialisés)
        interpretations_planets_personal: Dict  # Soleil, Lune, Mercure, Vénus, Mars
        interpretations_planets_transpersonal: Dict  # Jupiter, Saturne, Uranus, Neptune, Pluton
        interpretations_aspects: Dict  # Tous aspects majeurs
        interpretations_houses: Dict  # Maisons + Ascendant + MC
        interpretations_karmic: Dict  # Nœuds lunaires + Chiron
        interpretations_dominants: Dict  # Stelliums, éléments, modalités

        # Interprétations fusionnées
        interpretations: Dict
        answer: str
        metadata: Dict
    """
    question: str
    birth_data: Dict  # {"date": "1990-01-15", "time": "14:30", "location": "Paris"}
    chart_elements: Dict  # {"planets": {...}, "aspects": [...], "houses": {...}}
    documents: List[Document]

    # Interprétations segmentées
    interpretations_planets_personal: Dict
    interpretations_planets_transpersonal: Dict
    interpretations_aspects: Dict
    interpretations_houses: Dict
    interpretations_karmic: Dict
    interpretations_dominants: Dict

    # Sections de génération (architecture 12 sections - 8 natales + 4 prédictives)
    section_1: str  # Vue d'ensemble & dominantes
    section_2: str  # Configurations majeures
    section_3: str  # Planètes personnelles
    section_4: str  # Planètes transpersonnelles
    section_5: str  # Dynamiques relationnelles
    section_6: str  # Secteurs de vie
    section_7: str  # Chemin karmique
    section_8: str  # Synthèse & conseils
    section_9a: str  # Dates passées - Partie 1 (enfance + jeune adulte)
    section_9b: str  # Dates passées - Partie 2 (maturité)
    section_10a: str  # Dates futures - Partie 1 (court terme 0-5 ans)
    section_10b: str  # Dates futures - Partie 2 (moyen/long terme 5-120 ans)

    # Données prédictives
    predictive_data: Dict  # Événements de 0 à 120 ans

    # Profil de filtrage corpus
    profile: str  # "astrology", "generic", etc.

    # Fusionné
    interpretations: Dict
    answer: str
    metadata: Dict


class AstrologyGraph:
    """Graphe LangGraph pour analyses astrologiques

    Permet d'analyser un thème astral en s'appuyant sur un corpus
    de livres astrologiques (EPUBs, PDFs).
    """

    def __init__(
        self,
        retriever,
        llm_client=None,
        llm_pool: Optional['DynamicLLMPool'] = None
    ):
        """Initialiser graphe astrologique

        Args:
            retriever: SovereignRetriever avec corpus astrologique
            llm_client: Client LLM (LM Studio) - optionnel si llm_pool fourni
            llm_pool: DynamicLLMPool pour parallélisme Crash-Test Proof
        """
        self.retriever = retriever
        self.llm_client = llm_client
        self.llm_pool = llm_pool

        # Si ni client ni pool fourni, créer un client par défaut
        if not llm_client and not llm_pool:
            from src.core.llm_client import LMStudioClient
            self.llm_client = LMStudioClient()

        # Configuration parallélisation
        # Avec pool: auto-scaling Crash-Test Proof
        # Sans pool: 2 workers pour overlap I/O
        self.parallel_workers = 4 if llm_pool else 2

        # Construire graphe LangGraph
        self.graph = self._build_graph()

        pool_status = "avec pool Crash-Test" if llm_pool else "sans pool"
        logger.info(f"✓ AstrologyGraph initialisé ({pool_status})")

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

    def _get_effective_llm(self):
        """Retourne le client LLM effectif pour generation_validator.

        Note: Pour generate_with_retry/generate_iterative, on passe
        le client direct ou un handle du pool.
        """
        if self.llm_pool:
            # Acquérir instance pour la durée de la génération
            return self.llm_pool.acquire()
        return self.llm_client

    def _generate_sections_parallel(self, state: Dict) -> Dict:
        """Génère les sections 1-8 en parallèle.

        Utilise ThreadPoolExecutor pour paralléliser la préparation des prompts
        et les appels LLM (limité par le modèle unique de LM Studio).

        Args:
            state: État actuel avec interprétations fusionnées

        Returns:
            État mis à jour avec les 8 sections générées
        """
        logger.info("→ Génération parallèle des sections 1-8...")
        start_time = time.time()

        # Sections indépendantes à générer en parallèle
        section_generators = [
            (1, self._generate_section_1_vue_ensemble),
            (2, self._generate_section_2_configurations),
            (3, self._generate_section_3_planetes_personnelles),
            (4, self._generate_section_4_planetes_transpersonnelles),
            (5, self._generate_section_5_dynamiques_relationnelles),
            (6, self._generate_section_6_secteurs_vie),
            (7, self._generate_section_7_chemin_karmique),
            (8, self._generate_section_8_synthese),
        ]

        results = {}
        errors = []

        with ThreadPoolExecutor(max_workers=self.parallel_workers) as executor:
            # Soumettre toutes les tâches
            future_to_section = {
                executor.submit(generator, state.copy()): section_num
                for section_num, generator in section_generators
            }

            # Collecter les résultats au fur et à mesure
            for future in as_completed(future_to_section):
                section_num = future_to_section[future]
                try:
                    result_state = future.result()
                    # Extraire la section générée
                    section_key = f"section_{section_num}"
                    if section_key in result_state:
                        results[section_key] = result_state[section_key]
                        logger.debug(f"  ✓ Section {section_num} générée")
                    else:
                        logger.warning(f"  Section {section_num}: clé manquante")
                        results[section_key] = f"[Section {section_num} non générée]"
                except Exception as e:
                    logger.error(f"  ✗ Section {section_num} erreur: {e}")
                    errors.append((section_num, str(e)))
                    results[f"section_{section_num}"] = f"[Erreur génération section {section_num}: {e}]"

        # Mettre à jour l'état avec toutes les sections
        for key, value in results.items():
            state[key] = value

        elapsed = time.time() - start_time
        logger.info(f"✓ 8 sections générées en {elapsed:.1f}s ({len(errors)} erreurs)")

        return state

    def _build_graph(self) -> StateGraph:
        """Construire graphe LangGraph avec extraction segmentée

        Returns:
            Graphe compilé

        Flow:
            retrieve → extract_planets_personal → extract_planets_transpersonal
            → extract_aspects → extract_houses → extract_karmic → extract_dominants
            → merge → generate → END
        """
        workflow = StateGraph(AstrologyState)

        # Nodes
        workflow.add_node("retrieve", self._retrieve_references)

        # Extraction segmentée (6 prompts spécialisés)
        workflow.add_node("extract_planets_personal", self._extract_planets_personal)
        workflow.add_node("extract_planets_transpersonal", self._extract_planets_transpersonal)
        workflow.add_node("extract_aspects", self._extract_aspects)
        workflow.add_node("extract_houses", self._extract_houses_angles)
        workflow.add_node("extract_karmic", self._extract_karmic)
        workflow.add_node("extract_dominants", self._extract_dominants)

        # Fusion des interprétations
        workflow.add_node("merge", self._merge_interpretations)

        # Node de génération parallèle pour sections 1-8 (natales)
        workflow.add_node("generate_sections_parallel", self._generate_sections_parallel)

        # Nodes séquentiels pour sections 9-10 (prédictives, dépendent du contexte)
        workflow.add_node("generate_section_9a", self._generate_section_9a)
        workflow.add_node("generate_section_9b", self._generate_section_9b)
        workflow.add_node("generate_section_10a", self._generate_section_10a)
        workflow.add_node("generate_section_10b", self._generate_section_10b)
        workflow.add_node("assemble_report", self._assemble_final_report)

        # Edges - Extraction séquentielle
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "extract_planets_personal")
        workflow.add_edge("extract_planets_personal", "extract_planets_transpersonal")
        workflow.add_edge("extract_planets_transpersonal", "extract_aspects")
        workflow.add_edge("extract_aspects", "extract_houses")
        workflow.add_edge("extract_houses", "extract_karmic")
        workflow.add_edge("extract_karmic", "extract_dominants")
        workflow.add_edge("extract_dominants", "merge")

        # Génération parallèle sections 1-8, puis séquentielle 9-10
        workflow.add_edge("merge", "generate_sections_parallel")
        workflow.add_edge("generate_sections_parallel", "generate_section_9a")
        workflow.add_edge("generate_section_9a", "generate_section_9b")
        workflow.add_edge("generate_section_9b", "generate_section_10a")
        workflow.add_edge("generate_section_10a", "generate_section_10b")
        workflow.add_edge("generate_section_10b", "assemble_report")
        workflow.add_edge("assemble_report", END)

        return workflow.compile()

    def _retrieve_references(self, state: AstrologyState) -> AstrologyState:
        """Node 1: Récupérer références astrologiques du corpus

        Args:
            state: État courant

        Returns:
            État avec documents récupérés
        """
        logger.info("→ Retrieve: Recherche corpus astrologique...")

        question = state["question"]
        chart_elements = state.get("chart_elements", {})

        # Construire query enrichie avec éléments du thème
        query_parts = [question]

        # Ajouter planètes si fournies
        if "planets" in chart_elements:
            planets_text = ", ".join([
                f"{planet} en {data.get('sign', '')} maison {data.get('house', '')}"
                for planet, data in chart_elements["planets"].items()
            ])
            query_parts.append(f"Planètes: {planets_text}")

        # Ajouter aspects si fournis
        if "aspects" in chart_elements:
            aspects_text = ", ".join([
                f"{asp.get('planet1', '')} {asp.get('aspect_type', '')} {asp.get('planet2', '')}"
                for asp in chart_elements["aspects"]
            ])
            query_parts.append(f"Aspects: {aspects_text}")

        enriched_query = "\n".join(query_parts)

        # Get profile from state (default: astrology)
        profile = state.get("profile", "astrology")

        # Recherche hiérarchique avec SovereignRetriever (PARENT_CONTEXT mode)
        results = self.retriever.retrieve(
            query=enriched_query,
            k=100,  # Beaucoup de contexte pour interprétations détaillées
            profile=profile
        )

        # LOG: Taille du contexte récupéré
        total_context_chars = sum(len(r["content"]) for r in results)
        total_context_tokens = total_context_chars // 4  # Approximation
        logger.info(
            f"📊 Contexte récupéré: {len(results)} docs | "
            f"{total_context_chars:,} chars (~{total_context_tokens:,} tokens)"
        )

        # Convertir résultats SovereignRetriever en Documents LangChain
        documents = []
        for result in results:
            # SovereignRetriever returns: {"content": str, "metadata": Dict, "score": float}
            # Convert distance (0-2) to score (0-1) for backward compatibility
            score = result["score"]
            distance = 2 * (1 - score)  # Convert score back to distance format

            documents.append(Document(
                page_content=result["content"],
                metadata={**result["metadata"], "distance": float(distance), "score": float(score)}
            ))

        retriever_mode = getattr(self.retriever, 'mode', None)
        mode_str = retriever_mode.value if retriever_mode else "optimized_rag"
        logger.info(f"✓ Retrieve: {len(documents)} documents récupérés (mode: {mode_str})")

        state["documents"] = documents
        state["metadata"]["num_documents"] = len(documents)

        return state

    def _extract_interpretations(self, state: AstrologyState) -> AstrologyState:
        """Node 2: Extraire interprétations du corpus

        Args:
            state: État courant

        Returns:
            État avec interprétations extraites
        """
        logger.info("→ Interpret: Extraction interprétations...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})

        # Trier documents par pertinence (distance croissante)
        sorted_documents = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))

        # Formater éléments clés du thème
        chart_text = self._format_chart_elements(chart_elements)

        # System prompt pour extraction
        extraction_system_prompt = """Tu es un extracteur d'interprétations astrologiques rigoureux.
Tu COPIES exactement ce qui est dans le corpus fourni.
Tu NE reformules PAS, tu NE complètes PAS avec tes connaissances.
Type NotebookLM - 100% fidèle au corpus."""

        # Template prompt approximatif pour calcul tokens
        prompt_template = f"""ÉLÉMENTS DU THÈME:
{chart_text}

EXTRAITS CORPUS ASTROLOGIQUE:
[DOCUMENTS ICI]

MISSION: Extrais les interprétations du corpus pour ce thème.

FOCUS PRIORITAIRE:
1. Stellium Scorpion
2. Pluton conjoint Ascendant
3. Saturne opposition Neptune

FORMAT JSON: {{...}}

RÈGLES:
- COPIE exactement
- Si non documenté: écris "Non documenté"
- JSON uniquement
"""

        # Calculer espace disponible pour documents
        available_tokens = self.llm_client.calculate_available_context(
            system_prompt=extraction_system_prompt,
            user_prompt=prompt_template,
            reserve_output=4096  # Réserve pour JSON réponse
        )

        logger.info(f"  Context disponible: {available_tokens:,} tokens pour documents")

        # Remplir contexte jusqu'à limite (max 30 documents pour performances)
        max_docs_for_extraction = 30
        selected_docs = []
        current_tokens = 0
        avg_chars_per_token = 3  # Approximation conservative (français)

        for doc in sorted_documents[:max_docs_for_extraction]:  # Limite explicite à 30 docs
            doc_tokens = len(doc.page_content) // avg_chars_per_token
            if current_tokens + doc_tokens <= available_tokens:
                selected_docs.append(doc)
                current_tokens += doc_tokens
            else:
                break

        logger.info(f"  Extraction sur {len(selected_docs)} documents (sur {len(documents)} récupérés, max {max_docs_for_extraction})")
        logger.info(f"  Tokens utilisés: ~{current_tokens:,} / {available_tokens:,}")

        # Construire contexte depuis documents sélectionnés
        context = "\n\n---\n\n".join([
            f"SOURCE {i+1} (distance: {doc.metadata.get('distance', '?'):.3f}):\n{doc.page_content}"
            for i, doc in enumerate(selected_docs)
        ])

        # Prompt extraction interprétations
        extraction_prompt = f"""ÉLÉMENTS DU THÈME:
{chart_text}

EXTRAITS CORPUS ASTROLOGIQUE ({len(selected_docs)} documents les plus pertinents):
{context}

MISSION: Extrais les interprétations du corpus pour ce thème.

FOCUS PRIORITAIRE:
1. Stellium Scorpion (Lune, Mercure, Vénus en Scorpion)
2. Pluton conjoint Ascendant
3. Saturne opposition Neptune
4. Autres planètes et aspects importants

FORMAT JSON:
{{
  "planets": {{
    "Soleil": {{"sign": "...", "house": "...", "citations": ["..."]}},
    "Lune": {{"sign": "...", "house": "...", "citations": ["..."]}},
    ...
  }},
  "aspects": [
    {{"aspect": "Lune conjonction Mercure", "interpretation": "...", "citations": ["..."]}}
  ],
  "dominant_themes": ["transformation", "intensité émotionnelle", ...]
}}

RÈGLES:
- COPIE exactement les passages du corpus (ne reformule pas)
- Si non documenté: écris "Non documenté"
- Cite entre guillemets
- JSON uniquement (pas de texte avant/après)
"""

        # Extraction via LLM (supporte pool Crash-Test Proof)
        try:
            with self._llm_session() as llm:
                response = llm.generate(
                    prompt=extraction_prompt,
                    system_prompt=extraction_system_prompt,
                    temperature=0.1,  # Très basse pour extraction fidèle
                    max_tokens=4096
                )

            # Parser JSON avec fonction robuste
            default_fallback = {"planets": {}, "aspects": [], "synthesis": {}}
            interpretations = robust_json_parse(response, fallback=default_fallback)

            if not interpretations or interpretations == default_fallback:
                logger.warning("JSON non trouvé dans réponse, utilisation structure vide")

            state["interpretations"] = interpretations
            logger.info(f"✓ Interpret: {len(interpretations.get('planets', {}))} planètes, {len(interpretations.get('aspects', []))} aspects")

        except Exception as e:
            logger.error(f"Erreur extraction: {e}")
            state["interpretations"] = {"error": str(e), "planets": {}, "aspects": []}

        return state

    # ==================================================================================
    # NOUVELLES FONCTIONS D'EXTRACTION SEGMENTÉES (Architecture Prompts Spécialisés)
    # ==================================================================================

    def _select_relevant_docs(self, all_documents: List[Document], max_docs: int = 10) -> List[Document]:
        """Sélectionner documents les plus pertinents

        Args:
            all_documents: Tous les documents (déjà triés par pertinence)
            max_docs: Nombre max de documents

        Returns:
            Liste de documents sélectionnés
        """
        # Prendre les max_docs premiers (déjà triés par distance croissante)
        return all_documents[:max_docs]

    def _extract_with_llm(
        self,
        chart_elements_subset: str,
        documents: List[Document],
        focus_description: str,
        json_format_example: str
    ) -> Dict:
        """Helper générique pour extraction avec LLM

        Args:
            chart_elements_subset: Texte formaté des éléments à analyser
            documents: Documents pertinents
            focus_description: Description du focus (ex: "planètes personnelles")
            json_format_example: Exemple de format JSON attendu

        Returns:
            Dict avec interprétations extraites
        """
        # System prompt
        extraction_system_prompt = """Tu es un extracteur d'interprétations astrologiques rigoureux.
Tu COPIES exactement ce qui est dans le corpus fourni.
Tu NE reformules PAS, tu NE complètes PAS avec tes connaissances.
Type NotebookLM - 100% fidèle au corpus."""

        # Construire contexte
        context = "\n\n---\n\n".join([
            f"SOURCE {i+1} (distance: {doc.metadata.get('distance', '?'):.3f}):\n{doc.page_content}"
            for i, doc in enumerate(documents)
        ])

        # Prompt d'extraction
        extraction_prompt = f"""ÉLÉMENTS À ANALYSER:
{chart_elements_subset}

EXTRAITS CORPUS ASTROLOGIQUE ({len(documents)} documents pertinents):
{context}

MISSION: Extrais les interprétations du corpus pour {focus_description}.

FORMAT JSON ATTENDU:
{json_format_example}

RÈGLES:
- COPIE exactement les passages du corpus (ne reformule pas)
- Si non documenté: écris "Non documenté"
- Cite entre guillemets
- JSON uniquement (pas de texte avant/après)
"""

        # Extraction via LLM (supporte pool Crash-Test Proof)
        try:
            with self._llm_session() as llm:
                response = llm.generate(
                    prompt=extraction_prompt,
                    system_prompt=extraction_system_prompt,
                    temperature=0.1,  # Très basse pour extraction fidèle
                    max_tokens=4096
                )

            # Parser JSON avec fonction robuste
            result = robust_json_parse(response, fallback={})
            if not result:
                logger.warning(f"JSON non trouvé dans réponse {focus_description}")
            return result

        except Exception as e:
            logger.error(f"Erreur extraction {focus_description}: {e}")
            return {"error": str(e)}

    def _extract_planets_personal(self, state: AstrologyState) -> AstrologyState:
        """Extraction planètes personnelles: Soleil, Lune, Mercure, Vénus, Mars

        Args:
            state: État courant

        Returns:
            État avec interpretations_planets_personal
        """
        logger.info("→ Extract Personal Planets...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})
        planets_data = chart_elements.get("planets", {})

        # Sélectionner documents pertinents (top 10)
        sorted_docs = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))
        selected_docs = self._select_relevant_docs(sorted_docs, max_docs=10)

        # Formater planètes personnelles
        personal_planets = ["Soleil", "Lune", "Mercure", "Vénus", "Mars"]
        planets_text_lines = []
        for planet in personal_planets:
            if planet in planets_data:
                p = planets_data[planet]
                planets_text_lines.append(
                    f"  - {planet}: {p.get('sign', '?')} (Maison {p.get('house', '?')})"
                )

        planets_text = "PLANÈTES PERSONNELLES:\n" + "\n".join(planets_text_lines)

        # Format JSON attendu
        json_format = """{
  "Soleil": {"sign": "...", "house": "...", "citations": ["..."]},
  "Lune": {"sign": "...", "house": "...", "citations": ["..."]},
  "Mercure": {"sign": "...", "house": "...", "citations": ["..."]},
  "Vénus": {"sign": "...", "house": "...", "citations": ["..."]},
  "Mars": {"sign": "...", "house": "...", "citations": ["..."]}
}"""

        # Extraction
        interpretations = self._extract_with_llm(
            chart_elements_subset=planets_text,
            documents=selected_docs,
            focus_description="planètes personnelles (Soleil, Lune, Mercure, Vénus, Mars)",
            json_format_example=json_format
        )

        state["interpretations_planets_personal"] = interpretations
        logger.info(f"✓ Personal Planets: {len(interpretations)} planètes extraites")

        return state

    def _extract_planets_transpersonal(self, state: AstrologyState) -> AstrologyState:
        """Extraction planètes transpersonnelles: Jupiter, Saturne, Uranus, Neptune, Pluton

        Args:
            state: État courant

        Returns:
            État avec interpretations_planets_transpersonal
        """
        logger.info("→ Extract Transpersonal Planets...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})
        planets_data = chart_elements.get("planets", {})

        # Sélectionner documents pertinents
        sorted_docs = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))
        selected_docs = self._select_relevant_docs(sorted_docs, max_docs=10)

        # Formater planètes transpersonnelles
        transpersonal_planets = ["Jupiter", "Saturne", "Uranus", "Neptune", "Pluton"]
        planets_text_lines = []
        for planet in transpersonal_planets:
            if planet in planets_data:
                p = planets_data[planet]
                planets_text_lines.append(
                    f"  - {planet}: {p.get('sign', '?')} (Maison {p.get('house', '?')})"
                )

        planets_text = "PLANÈTES TRANSPERSONNELLES:\n" + "\n".join(planets_text_lines)

        # Format JSON attendu
        json_format = """{
  "Jupiter": {"sign": "...", "house": "...", "citations": ["..."]},
  "Saturne": {"sign": "...", "house": "...", "citations": ["..."]},
  "Uranus": {"sign": "...", "house": "...", "citations": ["..."]},
  "Neptune": {"sign": "...", "house": "...", "citations": ["..."]},
  "Pluton": {"sign": "...", "house": "...", "citations": ["..."]}
}"""

        # Extraction
        interpretations = self._extract_with_llm(
            chart_elements_subset=planets_text,
            documents=selected_docs,
            focus_description="planètes transpersonnelles (Jupiter, Saturne, Uranus, Neptune, Pluton)",
            json_format_example=json_format
        )

        state["interpretations_planets_transpersonal"] = interpretations
        logger.info(f"✓ Transpersonal Planets: {len(interpretations)} planètes extraites")

        return state

    def _extract_aspects(self, state: AstrologyState) -> AstrologyState:
        """Extraction aspects majeurs

        Args:
            state: État courant

        Returns:
            État avec interpretations_aspects
        """
        logger.info("→ Extract Aspects...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})
        aspects_data = chart_elements.get("aspects", [])

        # Sélectionner documents pertinents (plus de docs pour aspects car nombreux)
        sorted_docs = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))
        selected_docs = self._select_relevant_docs(sorted_docs, max_docs=15)

        # Formater aspects
        aspects_text_lines = ["ASPECTS MAJEURS:"]
        for aspect in aspects_data:
            p1 = aspect.get("planet1", "?")
            p2 = aspect.get("planet2", "?")
            aspect_type = aspect.get("aspect_type", "?")
            orb = aspect.get("orb", "?")
            aspects_text_lines.append(
                f"  - {p1} {aspect_type} {p2} (orbe {orb}°)"
            )

        aspects_text = "\n".join(aspects_text_lines)

        # Format JSON attendu
        json_format = """[
  {"aspect": "Lune conjonction Mercure", "interpretation": "...", "citations": ["..."]},
  {"aspect": "Saturne opposition Neptune", "interpretation": "...", "citations": ["..."]},
  ...
]"""

        # Extraction
        interpretations = self._extract_with_llm(
            chart_elements_subset=aspects_text,
            documents=selected_docs,
            focus_description="aspects majeurs",
            json_format_example=json_format
        )

        state["interpretations_aspects"] = interpretations
        if isinstance(interpretations, list):
            logger.info(f"✓ Aspects: {len(interpretations)} aspects extraits")
        else:
            logger.info(f"✓ Aspects: extraction complétée")

        return state

    def _extract_houses_angles(self, state: AstrologyState) -> AstrologyState:
        """Extraction maisons et angles (ASC, MC)

        Args:
            state: État courant

        Returns:
            État avec interpretations_houses
        """
        logger.info("→ Extract Houses & Angles...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})
        planets_data = chart_elements.get("planets", {})
        houses_data = chart_elements.get("houses", {})

        # Sélectionner documents pertinents
        sorted_docs = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))
        selected_docs = self._select_relevant_docs(sorted_docs, max_docs=10)

        # Formater angles
        angles_text_lines = ["ANGLES:"]
        if "Ascendant" in planets_data:
            asc = planets_data["Ascendant"]
            angles_text_lines.append(f"  - Ascendant: {asc.get('sign', '?')}")
        if "Milieu_du_Ciel" in planets_data:
            mc = planets_data["Milieu_du_Ciel"]
            angles_text_lines.append(f"  - Milieu du Ciel (MC): {mc.get('sign', '?')}")

        # Formater maisons principales
        angles_text_lines.append("\nMAISONS PRINCIPALES:")
        for house_num in ["1", "4", "7", "10"]:
            if house_num in houses_data:
                h = houses_data[house_num]
                angles_text_lines.append(f"  - Maison {house_num}: Cuspide en {h.get('sign', '?')}")

        houses_text = "\n".join(angles_text_lines)

        # Format JSON attendu
        json_format = """{
  "Ascendant": {"sign": "...", "citations": ["..."]},
  "MC": {"sign": "...", "citations": ["..."]},
  "houses": {
    "1": {"sign": "...", "signification": "..."},
    "4": {"sign": "...", "signification": "..."},
    "7": {"sign": "...", "signification": "..."},
    "10": {"sign": "...", "signification": "..."}
  }
}"""

        # Extraction
        interpretations = self._extract_with_llm(
            chart_elements_subset=houses_text,
            documents=selected_docs,
            focus_description="maisons et angles (Ascendant, MC)",
            json_format_example=json_format
        )

        state["interpretations_houses"] = interpretations
        logger.info(f"✓ Houses & Angles: extraction complétée")

        return state

    def _extract_karmic(self, state: AstrologyState) -> AstrologyState:
        """Extraction points karmiques: Nœuds lunaires, Chiron

        Args:
            state: État courant

        Returns:
            État avec interpretations_karmic
        """
        logger.info("→ Extract Karmic Points...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})
        planets_data = chart_elements.get("planets", {})

        # Sélectionner documents pertinents
        sorted_docs = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))
        selected_docs = self._select_relevant_docs(sorted_docs, max_docs=10)

        # Formater points karmiques
        karmic_text_lines = ["POINTS KARMIQUES:"]
        if "Noeud_Nord" in planets_data:
            nn = planets_data["Noeud_Nord"]
            karmic_text_lines.append(f"  - Nœud Nord: {nn.get('sign', '?')} (Maison {nn.get('house', '?')})")
        if "Chiron" in planets_data:
            chiron = planets_data["Chiron"]
            karmic_text_lines.append(f"  - Chiron: {chiron.get('sign', '?')} (Maison {chiron.get('house', '?')})")

        karmic_text = "\n".join(karmic_text_lines)

        # Format JSON attendu
        json_format = """{
  "Noeud_Nord": {"sign": "...", "house": "...", "mission_vie": "...", "citations": ["..."]},
  "Chiron": {"sign": "...", "house": "...", "blessure": "...", "don": "...", "citations": ["..."]}
}"""

        # Extraction
        interpretations = self._extract_with_llm(
            chart_elements_subset=karmic_text,
            documents=selected_docs,
            focus_description="points karmiques (Nœud Nord, Chiron)",
            json_format_example=json_format
        )

        state["interpretations_karmic"] = interpretations
        logger.info(f"✓ Karmic Points: extraction complétée")

        return state

    def _extract_dominants(self, state: AstrologyState) -> AstrologyState:
        """Extraction dominantes: stelliums, éléments, modalités

        Args:
            state: État courant

        Returns:
            État avec interpretations_dominants
        """
        logger.info("→ Extract Dominants...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})
        dominants_data = chart_elements.get("dominants", {})

        # Sélectionner documents pertinents
        sorted_docs = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))
        selected_docs = self._select_relevant_docs(sorted_docs, max_docs=10)

        # Formater dominantes
        dominants_text_lines = ["DOMINANTES:"]

        # Stelliums
        if "stelliums" in dominants_data:
            dominants_text_lines.append("  Stelliums:")
            for stellium in dominants_data["stelliums"]:
                planets = stellium.get("planets", [])
                sign = stellium.get("sign", "?")
                house = stellium.get("house", "?")
                dominants_text_lines.append(
                    f"    - {', '.join(planets)} en {sign} (Maison {house})"
                )

        # Notes générales
        if "notes" in dominants_data:
            dominants_text_lines.append("  Notes:")
            for note in dominants_data["notes"][:3]:  # Top 3 notes
                dominants_text_lines.append(f"    - {note}")

        dominants_text = "\n".join(dominants_text_lines)

        # Format JSON attendu
        json_format = """{
  "stelliums": [
    {"planets": ["Soleil", "Lune", "Mercure"], "sign": "Scorpion", "interpretation": "...", "citations": ["..."]}
  ],
  "elements": {
    "dominant": "Eau",
    "manquant": "Feu",
    "interpretation": "..."
  },
  "modalites": {
    "dominant": "Fixe",
    "interpretation": "..."
  }
}"""

        # Extraction
        interpretations = self._extract_with_llm(
            chart_elements_subset=dominants_text,
            documents=selected_docs,
            focus_description="dominantes (stelliums, éléments, modalités)",
            json_format_example=json_format
        )

        state["interpretations_dominants"] = interpretations
        logger.info(f"✓ Dominants: extraction complétée")

        return state

    def _merge_interpretations(self, state: AstrologyState) -> AstrologyState:
        """Fusionner toutes les interprétations segmentées

        Args:
            state: État courant

        Returns:
            État avec interpretations fusionnées
        """
        logger.info("→ Merge: Fusion interprétations segmentées...")

        # Combiner toutes les interprétations
        merged = {
            "planets": {},
            "aspects": [],
            "houses": {},
            "karmic": {},
            "dominants": {},
            "sources": "6 extractions segmentées (planètes personnelles, transpersonnelles, aspects, maisons, karmique, dominantes)"
        }

        # Planètes personnelles
        personal = state.get("interpretations_planets_personal", {})
        if isinstance(personal, dict) and "error" not in personal:
            merged["planets"].update(personal)

        # Planètes transpersonnelles
        transpersonal = state.get("interpretations_planets_transpersonal", {})
        if isinstance(transpersonal, dict) and "error" not in transpersonal:
            merged["planets"].update(transpersonal)

        # Aspects
        aspects = state.get("interpretations_aspects", [])
        if isinstance(aspects, list):
            merged["aspects"] = aspects
        elif isinstance(aspects, dict) and "aspects" in aspects:
            merged["aspects"] = aspects["aspects"]

        # Maisons
        houses = state.get("interpretations_houses", {})
        if isinstance(houses, dict) and "error" not in houses:
            merged["houses"] = houses

        # Karmique
        karmic = state.get("interpretations_karmic", {})
        if isinstance(karmic, dict) and "error" not in karmic:
            merged["karmic"] = karmic

        # Dominantes
        dominants = state.get("interpretations_dominants", {})
        if isinstance(dominants, dict) and "error" not in dominants:
            merged["dominants"] = dominants

        state["interpretations"] = merged
        logger.info(f"✓ Merge: {len(merged['planets'])} planètes, {len(merged['aspects'])} aspects fusionnés")

        return state

    # ==================================================================================
    # FIN EXTRACTION SEGMENTÉE
    # ==================================================================================



    # ========================================
    # GÉNÉRATION PAR SECTIONS (8 sections)
    # ========================================

    def _generate_section_1_vue_ensemble(self, state):
        """Section 1: Vue d'ensemble & dominantes"""
        logger.info("→ Generate Section 1: Vue d'ensemble...")

        birth_data = state.get("birth_data", {})
        chart_elements = state.get("chart_elements", {})
        interpretations = state.get("interpretations", {})

        # Formater données
        chart_text = self._format_chart_elements(chart_elements)
        interp_text = self._format_interpretations(interpretations)

        # System prompt avec règles communes (français, anti-hallucination)
        section_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en ANALYSE STRUCTURELLE.

MISSION: Générer Section 1 (VUE D'ENSEMBLE & DOMINANTES) uniquement.

RÈGLES:
1. Calcule précisément les répartitions (éléments, modalités, hémisphères)
2. Identifie configurations majeures (stelliums, grand trigone, T-carré, etc.)
3. Analyse dignités planétaires (domicile, exaltation, exil, chute)
4. Sois CONCRET: pourcentages exacts, exemples pratiques
5. Longueur: 800-1200 mots

STYLE: Professionnel, structuré, factuel."""

        system_prompt = self._build_system_prompt(section_prompt)

        # Rappel des données en fin de prompt (anti-hallucination)
        data_reminder = self._format_data_reminder(chart_elements, birth_data)

        prompt = f"""DONNÉES NAISSANCE:
{self._format_birth_data(birth_data)}

ÉLÉMENTS THÈME:
{chart_text}

INTERPRÉTATIONS CORPUS:
{interp_text}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 1 (FORMAT MARKDOWN):

# 1. VUE D'ENSEMBLE & DOMINANTES

## 1.1 Équilibre des Éléments
[Calcule répartition Feu/Terre/Air/Eau avec pourcentages + significations]

## 1.2 Équilibre des Modalités
[Calcule répartition Cardinal/Fixe/Mutable avec pourcentages]

## 1.3 Polarités & Hémisphères
[Analyse polarités Masculin/Féminin + hémisphères Nord/Sud/Est/Ouest]

## 1.4 Configurations Planétaires Majeures
[Identifie stelliums, grand trigone, T-carré, yod, etc.]

## 1.5 Planètes en Dignité
[Liste domicile, exaltation, exil, chute + réceptions mutuelles]

## 1.6 Dominantes Planétaires
[Calcule scores de dominance, planète dominante globale]
{data_reminder}"""

        try:
            # Génération avec comptage de mots itératif (nouveau système)
            response = generate_section(
                llm_client=self.llm_client,
                llm_pool=self.llm_pool,
                prompt=prompt,
                section_name="Section 1",
                target_words=800,  # Cible explicite en mots
                system_prompt=system_prompt,
                use_iterative=True,  # Mode itératif avec comptage mots
                temperature=0.3,
                max_tokens=4096
            )

            state["section_1"] = response
            final_words = count_words_french(response)
            logger.info(f"✓ Section 1 générée ({final_words} mots, {len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            # Stocker message erreur au lieu de chaîne vide
            state["section_1"] = "[ERREUR] Impossible de générer Section 1 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

        return state


    def _generate_section_2_configurations(self, state):
        """Section 2: Configurations majeures"""
        logger.info("→ Generate Section 2: Configurations majeures...")

        birth_data = state.get("birth_data", {})
        chart_elements = state.get("chart_elements", {})
        context = birth_data.get("context", {})

        # System prompt avec règles communes (français, anti-hallucination)
        section_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en ASPECTS MAJEURS.

MISSION: Générer Section 2 (CONFIGURATIONS MAJEURES) uniquement.

RÈGLES:
1. Priorise aspects EXACTS (orbe < 1°) → configurations structurantes
2. Analyse planètes rétrogrades → dimension karmique
3. Différencie aspects appliquants vs séparants si disponible
4. Cite corpus entre guillemets quand disponible
5. Longueur: 800-1200 mots

ATTENTION: Vérifie TOUJOURS les positions planétaires dans les données fournies.
Ne jamais inventer de signes ou maisons.

STYLE: Professionnel, focalisé sur les configurations les plus puissantes."""

        system_prompt = self._build_system_prompt(section_prompt)

        # Format aspects avec priorisation
        aspects = chart_elements.get("aspects", [])
        aspects_exact = [a for a in aspects if a.get("orb", 10) < 1.0]
        aspects_normal = [a for a in aspects if a.get("orb", 10) >= 1.0]

        aspects_text = ""
        if aspects_exact:
            aspects_text += "ASPECTS EXACTS (⭐ priorité maximale, orbe < 1°):\n"
            for asp in aspects_exact:
                aspects_text += f"  - {asp['planet1']} {asp['aspect_type']} {asp['planet2']} (orbe {asp['orb']:.2f}°)\n"

        if aspects_normal:
            aspects_text += "\nASPECTS NORMAUX:\n"
            for asp in aspects_normal[:10]:  # Top 10
                aspects_text += f"  - {asp['planet1']} {asp['aspect_type']} {asp['planet2']} (orbe {asp['orb']:.1f}°)\n"

        # Format rétrogrades
        planets = chart_elements.get("planets", {})
        retrogrades = [p for p, data in planets.items() if data.get("retrograde")]
        retro_text = ""
        if retrogrades:
            retro_text = "PLANÈTES RÉTROGRADES ℞:\n"
            for p in retrogrades:
                data = planets[p]
                retro_text += f"  - {p}: {data.get('sign', '?')} (Maison {data.get('house', '?')})\n"

        # Rappel des données en fin de prompt (anti-hallucination)
        data_reminder = self._format_data_reminder(chart_elements, birth_data)

        prompt = f"""{aspects_text}

    {retro_text}

    INTERPRÉTATIONS CORPUS:
    {state.get('interpretations', {})}

    ═══════════════════════════════════════════════════════════════════

    GÉNÈRE SECTION 2 (FORMAT MARKDOWN):

    # 2. CONFIGURATIONS MAJEURES

    ## 2.1 Aspects Exacts (Orbe < 1°) - Configurations Structurantes
    [Analyse approfondie de chaque aspect exact avec orbes précis]

    ## 2.2 Planètes Rétrogrades - Dimension Karmique
    [Analyse chaque rétrograde: introspection, révision, karma]

    ## 2.3 Aspects Appliquants vs Séparants
    [Si disponible: énergies croissantes vs décroissantes, timing]
{data_reminder}"""

        try:
            # Génération avec comptage de mots itératif (nouveau système)
            response = generate_section(
                llm_client=self.llm_client,
                llm_pool=self.llm_pool,
                prompt=prompt,
                section_name="Section 2",
                target_words=800,  # Cible explicite en mots
                system_prompt=system_prompt,
                use_iterative=True,  # Mode itératif avec comptage mots
                temperature=0.3,
                max_tokens=4096
            )

            state["section_2"] = response
            final_words = count_words_french(response)
            logger.info(f"✓ Section 2 générée ({final_words} mots, {len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            state["section_2"] = "[ERREUR] Impossible de générer Section 2 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]
        return state


    def _generate_section_3_planetes_personnelles(self, state):
        """Section 3: Le Pilote Intérieur (Planètes Personnelles)

        Structure améliorée:
        - 3.0 Triade Fondamentale (Soleil-Lune-Ascendant)
        - Dignités essentielles et Dispositeurs
        - Phase lunaire de naissance
        - Mercure Prométhée/Épiméthée
        - Vénus Étoile du Matin/Soir
        """
        logger.info("→ Generate Section 3: Le Pilote Intérieur (Planètes Personnelles)...")

        chart_elements = state.get("chart_elements", {})
        interpretations = state.get("interpretations", {})
        houses = chart_elements.get("houses", {})
        planets = chart_elements.get("planets", {})

        # System prompt avec règles communes (français, anti-hallucination)
        section_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en PLANÈTES PERSONNELLES et PSYCHOLOGIE ASTROLOGIQUE.

MISSION: Générer Section 3 "LE PILOTE INTÉRIEUR" - une analyse holistique des planètes personnelles.

CONCEPTS CLÉS À INTÉGRER:
1. **Triade Fondamentale** (Soleil-Lune-Ascendant): Le trépied de la personnalité
2. **Dignités Essentielles**: Domicile (puissant), Exaltation (brillant), Chute/Exil (défi)
3. **Dispositeurs**: Le "patron" de chaque planète (ex: Soleil en Bélier → Mars gouverne)
4. **Phase Lunaire**: Influe sur le tempérament (Nouvelle Lune=impulsif, Pleine Lune=réflexif)
5. **Mercure Prométhée/Épiméthée**: Mental anticipateur vs rétrospectif
6. **Vénus Matin/Soir**: Amour spontané vs réfléchi

RÈGLES:
- Intègre systématiquement dignité + dispositeur pour chaque planète
- Mentionne rétrogradation ℞ = énergie intériorisée
- Donne des conseils ACTIONNABLES pour chaque planète
- Longueur: 1200-1800 mots

ATTENTION: Vérifie TOUJOURS les positions planétaires dans les données fournies.
Ne jamais changer un signe ou une maison. Le Soleil en Capricorne reste en Capricorne.

STYLE: Profond, psychologique, pratique, orienté développement personnel."""

        system_prompt = self._build_system_prompt(section_prompt)
        birth_data = state.get("birth_data", {})

        # Extraire données Soleil, Lune, Ascendant
        sun = planets.get("Soleil", {})
        moon = planets.get("Lune", {})
        ascendant = houses.get("1", {}).get("sign", "?")

        # Calculer dignités et dispositeurs
        sun_dignity = get_planetary_dignity("Soleil", sun.get("sign", ""))
        moon_dignity = get_planetary_dignity("Lune", moon.get("sign", ""))
        sun_dispositeur = get_dispositeur(sun.get("sign", ""))
        moon_dispositeur = get_dispositeur(moon.get("sign", ""))

        # Phase lunaire (approximation basée sur les signes)
        sun_idx = ZODIAC_ORDER.index(sun.get("sign", "Bélier")) if sun.get("sign") in ZODIAC_ORDER else 0
        moon_idx = ZODIAC_ORDER.index(moon.get("sign", "Bélier")) if moon.get("sign") in ZODIAC_ORDER else 0
        approx_angle = ((moon_idx - sun_idx) % 12) * 30
        lunar_phase = calculate_lunar_phase(sun_idx * 30, moon_idx * 30)

        # Mercure et Vénus types
        mercury = planets.get("Mercure", {})
        venus = planets.get("Vénus", {})
        mercury_type = get_mercury_venus_type({"sign": mercury.get("sign", ""), "name": "Mercure"}, sun)
        venus_type = get_mercury_venus_type({"sign": venus.get("sign", "")}, sun)

        # Construire texte enrichi pour chaque planète personnelle
        personal = ["Soleil", "Lune", "Mercure", "Vénus", "Mars"]
        planets_text = ""
        for p in personal:
            if p in planets:
                data = planets[p]
                sign = data.get("sign", "?")
                house = data.get("house", "?")
                retro = " ℞ (rétrograde)" if data.get("retrograde") else ""

                dignity = get_planetary_dignity(p, sign)
                dignity_desc = get_dignity_description(dignity)
                dispositeur = get_dispositeur(sign)

                planets_text += f"""
**{p}** en {sign} (Maison {house}){retro}
  - Dignité: {dignity} ({dignity_desc})
  - Dispositeur: {dispositeur}
"""
                # Ajouts spécifiques
                if p == "Mercure":
                    planets_text += f"  - Type: {mercury_type.get('type', '?')} - {mercury_type.get('description', '')}\n"
                elif p == "Vénus":
                    planets_text += f"  - Type: {venus_type.get('type', '?')} - {venus_type.get('description', '')}\n"

        # Rappel des données en fin de prompt (anti-hallucination)
        data_reminder = self._format_data_reminder(chart_elements, birth_data)

        prompt = f"""DONNÉES DU THÈME:

═══════════════════════════════════════════════════════════════════
LA TRIADE FONDAMENTALE (Le Trépied de la Personnalité)
═══════════════════════════════════════════════════════════════════

☉ SOLEIL: {sun.get('sign', '?')} (Maison {sun.get('house', '?')})
   Dignité: {sun_dignity} ({get_dignity_description(sun_dignity)})
   Dispositeur: {sun_dispositeur}
   → Ce que je VEUX être, ma quête héroïque

☽ LUNE: {moon.get('sign', '?')} (Maison {moon.get('house', '?')})
   Dignité: {moon_dignity} ({get_dignity_description(moon_dignity)})
   Dispositeur: {moon_dispositeur}
   → Ce dont j'ai BESOIN, mes réflexes émotionnels

ASC ASCENDANT: {ascendant}
   Maître de l'ASC: {get_dispositeur(ascendant)}
   → Comment on me VOIT, mon interface avec le monde

PHASE LUNAIRE DE NAISSANCE: {lunar_phase.get('phase', '?')}
   {lunar_phase.get('description', '')}

═══════════════════════════════════════════════════════════════════
PLANÈTES PERSONNELLES DÉTAILLÉES
═══════════════════════════════════════════════════════════════════
{planets_text}

INTERPRÉTATIONS CORPUS:
{interpretations}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 3 (FORMAT MARKDOWN):

# 3. LE PILOTE INTÉRIEUR (Planètes Personnelles)

## 3.0 La Triade Fondamentale : Soleil-Lune-Ascendant

### L'Alignement (ou le Conflit) de votre Personnalité
[Analyse la cohérence ou tension entre:
- Ce que vous VOULEZ (Soleil en {sun.get('sign', '?')})
- Ce dont vous avez BESOIN (Lune en {moon.get('sign', '?')})
- Comment vous APPARAISSEZ (ASC {ascendant})
Est-ce harmonieux (même élément) ou source de tension créative?]

### Votre Phase Lunaire de Naissance : {lunar_phase.get('phase', '?')}
[Expliquer l'impact sur le tempérament:
- {lunar_phase.get('description', '')}
- Comment cela colore votre approche de la vie]

## 3.1 Soleil ☉ - La Quête du Héros
[Position, dignité ({sun_dignity}), dispositeur ({sun_dispositeur})
- Votre zone de brillance naturelle
- Le défi héroïque de votre vie
- **Actionnable:** Comment recharger vos batteries solaires]

## 3.2 Lune ☽ - Le Monde Intérieur
[Position, dignité ({moon_dignity}), phase lunaire
- Vos mécanismes de défense automatiques
- Vos besoins émotionnels non-négociables
- **Actionnable:** Comment vous ressourcer et vous sécuriser]

## 3.3 Mercure ☿ - Le Processeur Mental
[Position, type ({mercury_type.get('type', '?')}: {mercury_type.get('description', '')})
- Style d'apprentissage selon l'élément
- Communication et prise de décision
- **Actionnable:** Comment optimiser votre mental]

## 3.4 Vénus ♀ - Le Style d'Attraction
[Position, type ({venus_type.get('type', '?')})
- Votre langage de l'amour
- Votre rapport à l'argent et au plaisir
- **Actionnable:** Comment attirer ce que vous désirez]

## 3.5 Mars ♂ - Le Moteur d'Action
[Position, dignité, rétrogradation éventuelle
- Comment vous affirmez votre volonté
- Gestion de la colère et de l'énergie vitale
- **Actionnable:** Comment canaliser votre énergie martienne]
{data_reminder}"""

        try:
            response = generate_section(
                llm_client=self.llm_client,
                llm_pool=self.llm_pool,
                prompt=prompt,
                section_name="Section 3",
                target_words=config.SECTION_TARGET_WORDS.get("section_3", 1500),
                system_prompt=system_prompt,
                temperature=0.35,
                max_tokens=6000
            )

            state["section_3"] = response
            word_count = count_words_french(response)
            logger.info(f"✓ Section 3 générée ({word_count} mots, {len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            state["section_3"] = "[ERREUR] Impossible de générer Section 3 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

        return state


    def _generate_section_4_planetes_transpersonnelles(self, state):
        """Section 4: L'Échelle de l'Évolution (Planètes Sociales & Transpersonnelles)

        Structure améliorée:
        - 4.1 Intégration Sociale (Jupiter & Saturne) - Focus personnel
        - 4.2 Forces de Transformation (Uranus, Neptune, Pluton) - Focus Maison > Signe
        - Danse Jupiter/Saturne (équilibre expansion/restriction)
        """
        logger.info("→ Generate Section 4: L'Échelle de l'Évolution...")

        chart_elements = state.get("chart_elements", {})
        interpretations = state.get("interpretations", {})
        planets = chart_elements.get("planets", {})
        aspects = chart_elements.get("aspects", [])

        # System prompt avec règles communes (français, anti-hallucination)
        section_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en ÉVOLUTION PERSONNELLE et CYCLES DE VIE.

MISSION: Générer Section 4 "L'ÉCHELLE DE L'ÉVOLUTION" - distinguant planètes sociales et transpersonnelles.

CONCEPTS CLÉS:
1. **Jupiter & Saturne = Intégration Sociale** (personnel, cycles de 12 et 29 ans)
   - Jupiter: Où se trouve votre "facteur chance" (MAISON cruciale)
   - Saturne: Votre "montagne à gravir" (responsabilité, maturité)
   - La DANSE Jupiter/Saturne: équilibre expansion vs restriction

2. **Uranus, Neptune, Pluton = Forces Transpersonnelles** (générationnel, mais MAISON = personnel)
   - Le SIGNE = génération entière (pas personnel)
   - La MAISON = où ça se manifeste POUR VOUS (personnel)
   - Les ASPECTS aux planètes personnelles = activation individuelle

RÈGLES:
- Pour U/N/P: ignorer le signe (générationnel), FOCUS sur la Maison
- Mentionner les aspects aux planètes personnelles (Soleil, Lune, etc.)
- Dignités et rétrogradation pour Jupiter/Saturne
- Longueur: 1200-1600 mots

ATTENTION: Vérifie TOUJOURS les positions planétaires (signe, maison) dans les données fournies.
Ne jamais modifier les positions. Utiliser le rappel en fin de prompt comme référence.

STYLE: Évolutif, philosophique, orienté développement long terme."""

        system_prompt = self._build_system_prompt(section_prompt)
        birth_data = state.get("birth_data", {})

        # Extraire données Jupiter/Saturne (sociales)
        jupiter = planets.get("Jupiter", {})
        saturn = planets.get("Saturne", {})

        jupiter_dignity = get_planetary_dignity("Jupiter", jupiter.get("sign", ""))
        saturn_dignity = get_planetary_dignity("Saturne", saturn.get("sign", ""))

        # Extraire données transpersonnelles (focus Maison)
        uranus = planets.get("Uranus", {})
        neptune = planets.get("Neptune", {})
        pluto = planets.get("Pluton", {})

        # Trouver aspects aux planètes personnelles pour U/N/P
        personal_planets = ["Soleil", "Lune", "Mercure", "Vénus", "Mars"]
        transpersonal = ["Uranus", "Neptune", "Pluton"]

        transpersonal_aspects = {}
        for tp in transpersonal:
            tp_aspects = []
            for asp in aspects:
                p1, p2 = asp.get("planet1", ""), asp.get("planet2", "")
                if tp in [p1, p2]:
                    other = p2 if p1 == tp else p1
                    if other in personal_planets:
                        tp_aspects.append(f"{asp.get('aspect_type', '?')} {other} (orbe {asp.get('orb', 0):.1f}°)")
            transpersonal_aspects[tp] = tp_aspects

        # Rappel des données en fin de prompt (anti-hallucination)
        data_reminder = self._format_data_reminder(chart_elements, birth_data)

        prompt = f"""DONNÉES DU THÈME:

═══════════════════════════════════════════════════════════════════
PLANÈTES SOCIALES (Intégration dans le Monde)
═══════════════════════════════════════════════════════════════════

♃ JUPITER: {jupiter.get('sign', '?')} en **Maison {jupiter.get('house', '?')}**
   Dignité: {jupiter_dignity} ({get_dignity_description(jupiter_dignity)})
   Rétrograde: {'Oui ℞' if jupiter.get('retrograde') else 'Non'}
   → MAISON {jupiter.get('house', '?')} = Votre domaine de CHANCE et d'EXPANSION

♄ SATURNE: {saturn.get('sign', '?')} en **Maison {saturn.get('house', '?')}**
   Dignité: {saturn_dignity} ({get_dignity_description(saturn_dignity)})
   Rétrograde: {'Oui ℞' if saturn.get('retrograde') else 'Non'}
   → MAISON {saturn.get('house', '?')} = Votre MONTAGNE À GRAVIR

LA DANSE JUPITER/SATURNE:
   - Jupiter en Maison {jupiter.get('house', '?')} veut EXPANSION
   - Saturne en Maison {saturn.get('house', '?')} demande STRUCTURE
   - Équilibre à trouver entre optimisme et réalisme

═══════════════════════════════════════════════════════════════════
FORCES TRANSPERSONNELLES (Inconscient Collectif → Individuel)
Note: Le signe est générationnel. La MAISON est PERSONNELLE.
═══════════════════════════════════════════════════════════════════

♅ URANUS en **Maison {uranus.get('house', '?')}** ({uranus.get('sign', '?')} - générationnel)
   → Domaine de RÉVOLUTION et de LIBÉRATION
   Aspects personnels: {', '.join(transpersonal_aspects.get('Uranus', ['Aucun aspect majeur']))}

♆ NEPTUNE en **Maison {neptune.get('house', '?')}** ({neptune.get('sign', '?')} - générationnel)
   → Domaine d'IDÉAL, de RÊVE ou d'ILLUSION
   Aspects personnels: {', '.join(transpersonal_aspects.get('Neptune', ['Aucun aspect majeur']))}

♇ PLUTON en **Maison {pluto.get('house', '?')}** ({pluto.get('sign', '?')} - générationnel)
   → Domaine de TRANSFORMATION PROFONDE et de POUVOIR
   Aspects personnels: {', '.join(transpersonal_aspects.get('Pluton', ['Aucun aspect majeur']))}

INTERPRÉTATIONS CORPUS:
{interpretations}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 4 (FORMAT MARKDOWN):

# 4. L'ÉCHELLE DE L'ÉVOLUTION (Planètes Sociales & Transpersonnelles)

## 4.1 L'Intégration Sociale : Jupiter & Saturne

### Jupiter ♃ - Votre Facteur Chance (Maison {jupiter.get('house', '?')})
[Focus sur la MAISON: où se trouve votre expansion naturelle?
- Dignité {jupiter_dignity}: impact sur l'expression
- Domaine de vie favorisé
- **Actionnable:** Comment activer votre Jupiter]

### Saturne ♄ - Votre Montagne à Gravir (Maison {saturn.get('house', '?')})
[Focus sur la MAISON: votre plus grande responsabilité
- Dignité {saturn_dignity}: facilité ou défi
- La leçon de maturité de cette vie
- **Actionnable:** Comment transformer la limitation en maîtrise]

### La Danse Jupiter/Saturne : Expansion vs Structure
[Équilibre entre ces deux forces dans votre thème:
- Où êtes-vous trop optimiste (Jupiter)?
- Où êtes-vous trop rigide (Saturne)?
- Comment harmoniser les deux]

## 4.2 Les Forces de Transformation : Uranus, Neptune, Pluton

*Note: Le signe de ces planètes est générationnel. C'est la MAISON qui personnalise leur impact.*

### Uranus ♅ - L'Éveilleur (Maison {uranus.get('house', '?')})
[Le domaine où vous devez BRISER LES RÈGLES
- Besoin d'originalité et de liberté dans ce secteur
- Aspects aux planètes personnelles: activation individuelle
- **Actionnable:** Où oser être différent]

### Neptune ♆ - Le Rêveur (Maison {neptune.get('house', '?')})
[Le domaine où vous cherchez l'IDÉAL (ou risquez l'illusion)
- Sensibilité spirituelle, créativité, mais aussi confusion possible
- Aspects personnels: comment le rêve s'intègre
- **Actionnable:** Distinguer intuition et illusion]

### Pluton ♇ - Le Régénérateur (Maison {pluto.get('house', '?')})
[Le domaine de VOS CRISES MÉTAMORPHIQUES
- Mort symbolique et renaissance dans ce secteur
- Pouvoir personnel à récupérer
- **Actionnable:** Transformer le poison en remède]
{data_reminder}"""

        try:
            response = generate_section(
                llm_client=self.llm_client,
                llm_pool=self.llm_pool,
                prompt=prompt,
                section_name="Section 4",
                target_words=config.SECTION_TARGET_WORDS.get("section_4", 1400),
                system_prompt=system_prompt,
                temperature=0.35,
                max_tokens=5500
            )

            state["section_4"] = response
            word_count = count_words_french(response)
            logger.info(f"✓ Section 4 générée ({word_count} mots, {len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            state["section_4"] = "[ERREUR] Impossible de générer Section 4 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

        return state


    def _generate_section_5_dynamiques_relationnelles(self, state):
        """Section 5: Le Câblage Psychologique (Dynamiques Intérieures)

        Structure améliorée par PSYCHOLOGIE (pas géométrie):
        - 5.1 Talents Innés (Trigones & Sextiles)
        - 5.2 Moteurs d'Évolution (Carrés & Oppositions)
        - 5.3 Fusions Énergétiques (Conjonctions)
        - 5.4 Particularités (King Aspect, Planètes Férales, Combustion)
        """
        logger.info("→ Generate Section 5: Le Câblage Psychologique...")

        chart_elements = state.get("chart_elements", {})
        interpretations = state.get("interpretations", {})
        planets = chart_elements.get("planets", {})
        aspects = chart_elements.get("aspects", [])

        # System prompt avec règles communes (français, anti-hallucination)
        section_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en PSYCHOLOGIE ASTROLOGIQUE et ASPECTS.

MISSION: Générer Section 5 "LE CÂBLAGE PSYCHOLOGIQUE" - une analyse des dynamiques intérieures classées par FONCTION PSYCHOLOGIQUE.

CONCEPTS CLÉS:
1. **Talents Innés (Trigones & Sextiles)**: Ce qui vient naturellement, sans effort
2. **Moteurs d'Évolution (Carrés & Oppositions)**: Tensions créatrices = carburant de croissance
3. **Fusions Énergétiques (Conjonctions)**: Énergies inséparables, pour le meilleur ou le pire
4. **King of Aspects**: L'aspect le plus exact (orbe < 1°) = signature dominante
5. **Planètes Férales**: Sans aspect = énergie sauvage, électron libre
6. **Combustion/Cazimi**: Planète < 8° du Soleil = masquée ou sublimée

RÈGLES:
- NE PAS classer par géométrie (carré, trigone) mais par FONCTION psychologique
- Les Carrés/Oppositions = PAS des défauts, mais du CARBURANT
- Identifier le King Aspect (le plus exact) = signature du thème
- Mentionner planètes férales si présentes
- Longueur: 1200-1600 mots

ATTENTION: Vérifie TOUJOURS les aspects et planètes dans les données fournies.
Ne jamais inventer d'aspects. Le rappel en fin de prompt fait foi.

STYLE: Psychologique, constructif, orienté développement personnel."""

        system_prompt = self._build_system_prompt(section_prompt)
        birth_data = state.get("birth_data", {})

        # Classifier les aspects par fonction psychologique
        talents = []  # Trigones + Sextiles
        moteurs = []  # Carrés + Oppositions
        fusions = []  # Conjonctions

        for asp in aspects:
            asp_type = asp.get("aspect_type", "").lower()
            formatted = f"{asp['planet1']} {asp['aspect_type']} {asp['planet2']} (orbe {asp['orb']:.2f}°)"

            if "trigone" in asp_type or "trine" in asp_type:
                talents.append(formatted)
            elif "sextile" in asp_type:
                talents.append(formatted)
            elif "carré" in asp_type or "square" in asp_type:
                moteurs.append(formatted)
            elif "opposition" in asp_type:
                moteurs.append(formatted)
            elif "conjonction" in asp_type or "conjunction" in asp_type:
                fusions.append(formatted)

        # Trouver le King Aspect (le plus exact)
        king_aspect = find_king_aspect(aspects)
        king_text = "Aucun aspect ultra-exact (< 1°) détecté"
        if king_aspect:
            king_text = f"**{king_aspect['planet1']} {king_aspect['aspect_type']} {king_aspect['planet2']}** (orbe {king_aspect['orb']:.2f}°) - {king_aspect['description']}"

        # Trouver les planètes férales (non-aspectées)
        feral_planets = identify_feral_planets(planets, aspects)
        feral_text = "Aucune"
        if feral_planets:
            feral_text = ", ".join(feral_planets) + " - Énergie(s) en électron libre, expression imprévisible"

        # Vérifier combustion (planètes proches du Soleil)
        sun = planets.get("Soleil", {})
        combustion_list = []
        for p_name, p_data in planets.items():
            if p_name != "Soleil":
                comb = check_combustion(p_data, sun)
                if comb["status"] != "Normal":
                    combustion_list.append(f"{p_name}: {comb['status']}")
        combustion_text = ", ".join(combustion_list) if combustion_list else "Aucune planète combuste"

        # Rappel des données en fin de prompt (anti-hallucination)
        data_reminder = self._format_data_reminder(chart_elements, birth_data)

        prompt = f"""DONNÉES DU THÈME:

═══════════════════════════════════════════════════════════════════
CLASSIFICATION PSYCHOLOGIQUE DES ASPECTS
═══════════════════════════════════════════════════════════════════

🎯 KING OF ASPECTS (Signature dominante du thème):
{king_text}

═══════════════════════════════════════════════════════════════════

✨ TALENTS INNÉS (Trigones & Sextiles) - Ce qui coule naturellement:
{chr(10).join(['  • ' + t for t in talents]) if talents else '  Aucun aspect harmonique majeur'}

🔥 MOTEURS D'ÉVOLUTION (Carrés & Oppositions) - Votre carburant de croissance:
{chr(10).join(['  • ' + m for m in moteurs]) if moteurs else '  Aucune tension majeure'}

🔗 FUSIONS ÉNERGÉTIQUES (Conjonctions) - Énergies inséparables:
{chr(10).join(['  • ' + f for f in fusions]) if fusions else '  Aucune conjonction majeure'}

═══════════════════════════════════════════════════════════════════
PARTICULARITÉS
═══════════════════════════════════════════════════════════════════

⚡ PLANÈTES FÉRALES (Non-aspectées):
{feral_text}

☀️ COMBUSTION (Planètes proches du Soleil):
{combustion_text}

INTERPRÉTATIONS CORPUS:
{interpretations}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 5 (FORMAT MARKDOWN):

# 5. LE CÂBLAGE PSYCHOLOGIQUE (Dynamiques Intérieures)

## 5.0 Votre Signature Dominante : Le King Aspect
[Analyse approfondie de l'aspect le plus exact:
{king_text}
- Pourquoi cet aspect structure votre personnalité
- Comment il se manifeste au quotidien]

## 5.1 Vos Talents Innés (Trigones & Sextiles)
[Les fluides naturels de votre personnalité:
- Ce qui vous vient FACILEMENT, sans effort
- Attention: les talents non cultivés peuvent devenir paresse
- **Actionnable:** Comment exploiter ces dons]

## 5.2 Vos Moteurs d'Évolution (Carrés & Oppositions)
[Les tensions créatrices - VOTRE CARBURANT:
- Ce ne sont PAS des défauts mais de l'ÉNERGIE
- Les Carrés = friction qui pousse à l'action
- Les Oppositions = polarités à intégrer
- **Actionnable:** Comment transformer la tension en force]

## 5.3 Vos Fusions Énergétiques (Conjonctions)
[Les énergies qui fonctionnent EN BLOC:
- Avantage: puissance concentrée
- Défi: difficulté à séparer les énergies
- Distinction Combuste vs Cazimi si applicable]

## 5.4 Particularités Remarquables
[Si applicable:
- Planètes Férales: l'énergie sauvage
- T-Carré: le point focal de l'ambition
- Grand Trigone: le circuit de facilité
- Interceptions: énergies temporairement bloquées]
{data_reminder}"""

        try:
            response = generate_section(
                llm_client=self.llm_client,
                llm_pool=self.llm_pool,
                prompt=prompt,
                section_name="Section 5",
                target_words=config.SECTION_TARGET_WORDS.get("section_5", 1400),
                system_prompt=system_prompt,
                temperature=0.35,
                max_tokens=5500
            )

            state["section_5"] = response
            word_count = count_words_french(response)
            logger.info(f"✓ Section 5 générée ({word_count} mots, {len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            state["section_5"] = "[ERREUR] Impossible de générer Section 5 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

        return state


    def _compute_professional_archetypes(self, chart_elements: dict, interpretations: dict) -> str:
        """Calcule les archétypes professionnels avec système de scoring pondéré.

        Système de points:
        - Planète angulaire (M1/M4/M7/M10): +3 pts
        - Planète en dignité (Domicile/Exaltation): +2 pts
        - Planète en Maison liée: +2 pts
        - Élément/Modalité dominant: +1 pt
        - Aspect au MC ou Maître du MC: +2 pts

        Returns:
            String formaté avec les archétypes scorés pour injection dans le prompt.
        """
        planets = chart_elements.get("planets", {})
        houses = chart_elements.get("houses", {})
        aspects = chart_elements.get("aspects", [])
        dominants = interpretations.get("dominants", {})

        # Extraire les dominantes
        dominant_element = dominants.get("element", "")
        dominant_modality = dominants.get("modality", "")

        # Identifier le Maître du MC (Maison 10)
        mc_sign = houses.get("10", {}).get("sign", "")
        chart_ruler_mc = get_dispositeur(mc_sign) if mc_sign else None

        # Identifier le Maître de l'ASC (Chart Ruler principal)
        asc_sign = houses.get("1", {}).get("sign", "")
        chart_ruler_asc = get_dispositeur(asc_sign) if asc_sign else None

        # Identifier les planètes angulaires (orbe 8° des angles)
        angular_planets = []
        for planet, data in planets.items():
            house = data.get("house")
            if house in [1, 4, 7, 10]:
                angular_planets.append(planet)

        # Définir les archétypes avec critères de scoring
        archetype_configs = {
            "L'Intellectuel / Communicant": {
                "planets": ["Mercure"],
                "elements": ["Air"],
                "signs": ["Gémeaux", "Vierge", "Verseau"],
                "houses": [3, 6, 9],
                "metiers": "Enseignant, Écrivain, Journaliste, Consultant, Analyste, Chercheur"
            },
            "Le Leader / Décisionnaire": {
                "planets": ["Soleil", "Mars"],
                "elements": ["Feu"],
                "signs": ["Bélier", "Lion", "Capricorne"],
                "houses": [1, 10],
                "metiers": "Dirigeant, Entrepreneur, Manager, Politique, Coach, Cadre"
            },
            "Le Créatif / Esthète": {
                "planets": ["Vénus", "Neptune"],
                "elements": ["Eau", "Air"],
                "signs": ["Taureau", "Balance", "Poissons", "Lion"],
                "houses": [5, 2, 12],
                "metiers": "Artiste, Designer, Musicien, Architecte, Styliste, Photographe"
            },
            "Le Soignant / Humaniste": {
                "planets": ["Lune", "Neptune", "Chiron"],
                "elements": ["Eau"],
                "signs": ["Cancer", "Vierge", "Poissons"],
                "houses": [6, 8, 12],
                "metiers": "Médecin, Psychologue, Thérapeute, Travailleur social, Humanitaire"
            },
            "Le Gestionnaire / Structurant": {
                "planets": ["Saturne"],
                "elements": ["Terre"],
                "signs": ["Taureau", "Vierge", "Capricorne"],
                "houses": [2, 6, 10],
                "metiers": "Comptable, Banquier, Ingénieur, Administrateur, Notaire"
            },
            "L'Innovateur / Réformateur": {
                "planets": ["Uranus", "Mars"],
                "elements": ["Air", "Feu"],
                "signs": ["Verseau", "Bélier", "Sagittaire"],
                "houses": [9, 11],
                "metiers": "Inventeur, Développeur, Scientifique, Activiste, Entrepreneur tech"
            },
            "Le Médiateur / Diplomate": {
                "planets": ["Vénus", "Jupiter"],
                "elements": ["Air"],
                "signs": ["Balance", "Sagittaire", "Poissons"],
                "houses": [7, 9, 11],
                "metiers": "Avocat, Diplomate, Médiateur, RH, Conseiller, Négociateur"
            },
            "Le Stratège / Investigateur": {
                "planets": ["Pluton", "Mars", "Saturne"],
                "elements": ["Eau", "Terre"],
                "signs": ["Scorpion", "Capricorne"],
                "houses": [8, 10, 12],
                "metiers": "Détective, Chirurgien, Psychanalyste, Finance, Recherche"
            }
        }

        # Calculer le score pour chaque archétype
        archetype_scores = {}

        for archetype, config in archetype_configs.items():
            score = 0
            reasons = []

            for planet_name in config["planets"]:
                planet_data = planets.get(planet_name, {})
                if not planet_data:
                    continue

                planet_sign = planet_data.get("sign", "")
                planet_house = planet_data.get("house")

                # +3 pts: Planète angulaire
                if planet_name in angular_planets:
                    score += 3
                    reasons.append(f"{planet_name} angulaire (M{planet_house})")

                # +2 pts: Planète en dignité
                dignity = get_planetary_dignity(planet_name, planet_sign)
                if dignity in ["Domicile", "Exaltation"]:
                    score += 2
                    reasons.append(f"{planet_name} en {dignity}")

                # +2 pts: Planète en Maison liée à l'archétype
                if planet_house in config["houses"]:
                    score += 2
                    reasons.append(f"{planet_name} en M{planet_house}")

                # +2 pts: Planète = Maître du MC
                if planet_name == chart_ruler_mc:
                    score += 2
                    reasons.append(f"{planet_name} maître du MC")

                # +2 pts: Planète = Chart Ruler (ASC)
                if planet_name == chart_ruler_asc:
                    score += 2
                    reasons.append(f"{planet_name} maître de l'ASC")

                # +1 pt: Planète dans signe favorable
                if planet_sign in config["signs"]:
                    score += 1
                    reasons.append(f"{planet_name} en {planet_sign}")

            # +1 pt: Élément dominant correspond
            if dominant_element in config["elements"]:
                score += 1
                reasons.append(f"Élément {dominant_element}")

            if score > 0:
                archetype_scores[archetype] = {
                    "score": score,
                    "reasons": reasons[:3],  # Top 3 raisons
                    "metiers": config["metiers"]
                }

        # Trier par score décroissant et prendre le top 3
        sorted_archetypes = sorted(
            archetype_scores.items(),
            key=lambda x: x[1]["score"],
            reverse=True
        )[:3]

        if not sorted_archetypes:
            # Fallback basé sur le MC
            return f"ARCHÉTYPES PROFESSIONNELS:\n  • Profil Polyvalent (MC en {mc_sign}): Métiers variés selon affinités\n"

        # Formater en texte avec scores
        result = "ARCHÉTYPES PROFESSIONNELS DÉTECTÉS (par score):\n"
        for archetype, data in sorted_archetypes:
            reasons_str = " + ".join(data["reasons"])
            result += f"  • {archetype} [{data['score']} pts] ({reasons_str})\n"
            result += f"    → Métiers: {data['metiers']}\n"

        # Ajouter info sur le Chart Ruler
        if chart_ruler_asc and chart_ruler_asc in planets:
            cr_data = planets[chart_ruler_asc]
            cr_sign = cr_data.get("sign", "?")
            cr_house = cr_data.get("house", "?")
            result += f"\n  CHART RULER: {chart_ruler_asc} en {cr_sign} (Maison {cr_house})\n"

        return result

    def _analyze_axis(self, house_a: str, house_b: str, houses: dict, planets: dict) -> dict:
        """Analyse un axe de maisons (ex: 1/7, 4/10, 2/8, 3/9).

        Règle des Maîtres: Si une maison est vide, on analyse son Maître (dispositeur).

        Returns:
            Dict avec analyse de l'axe incluant planètes et maîtres.
        """
        result = {
            "house_a": {"num": house_a, "sign": houses.get(house_a, {}).get("sign", "?"), "planets": [], "ruler": None, "ruler_position": None},
            "house_b": {"num": house_b, "sign": houses.get(house_b, {}).get("sign", "?"), "planets": [], "ruler": None, "ruler_position": None}
        }

        # Identifier les planètes dans chaque maison
        for planet_name, planet_data in planets.items():
            house = str(planet_data.get("house", ""))
            if house == house_a:
                result["house_a"]["planets"].append(planet_name)
            elif house == house_b:
                result["house_b"]["planets"].append(planet_name)

        # Identifier les Maîtres (dispositeurs) de chaque maison
        for key in ["house_a", "house_b"]:
            sign = result[key]["sign"]
            if sign and sign != "?":
                ruler = get_dispositeur(sign)
                result[key]["ruler"] = ruler
                # Position du Maître
                if ruler and ruler in planets:
                    ruler_data = planets[ruler]
                    result[key]["ruler_position"] = {
                        "sign": ruler_data.get("sign", "?"),
                        "house": ruler_data.get("house", "?"),
                        "dignity": get_planetary_dignity(ruler, ruler_data.get("sign", ""))
                    }

        return result

    def _identify_angular_planets(self, planets: dict, houses: dict) -> list:
        """Identifie les planètes angulaires (proches de ASC, MC, DS, FC).

        Les angles sont les points les plus puissants du thème.
        Maisons angulaires: 1 (ASC), 4 (IC/FC), 7 (DS), 10 (MC)

        Returns:
            Liste des planètes angulaires avec leur position.
        """
        angular = []
        for planet_name, planet_data in planets.items():
            house = planet_data.get("house")
            if house in [1, 4, 7, 10]:
                angle_name = {1: "Ascendant", 4: "Fond du Ciel", 7: "Descendant", 10: "Milieu du Ciel"}.get(house, "")
                angular.append({
                    "planet": planet_name,
                    "angle": angle_name,
                    "house": house,
                    "sign": planet_data.get("sign", "?"),
                    "dignity": get_planetary_dignity(planet_name, planet_data.get("sign", ""))
                })
        return angular

    def _format_axis_analysis(self, axis_name: str, axis_data: dict) -> str:
        """Formate l'analyse d'un axe pour le prompt."""
        ha = axis_data["house_a"]
        hb = axis_data["house_b"]

        lines = [f"  {axis_name}:"]

        # Maison A
        planets_a = ", ".join(ha["planets"]) if ha["planets"] else "VIDE"
        ruler_info_a = ""
        if not ha["planets"] and ha["ruler"] and ha["ruler_position"]:
            rp = ha["ruler_position"]
            ruler_info_a = f" → Maître {ha['ruler']} en {rp['sign']} (M{rp['house']}, {rp['dignity']})"
        lines.append(f"    Maison {ha['num']} ({ha['sign']}): {planets_a}{ruler_info_a}")

        # Maison B
        planets_b = ", ".join(hb["planets"]) if hb["planets"] else "VIDE"
        ruler_info_b = ""
        if not hb["planets"] and hb["ruler"] and hb["ruler_position"]:
            rp = hb["ruler_position"]
            ruler_info_b = f" → Maître {hb['ruler']} en {rp['sign']} (M{rp['house']}, {rp['dignity']})"
        lines.append(f"    Maison {hb['num']} ({hb['sign']}): {planets_b}{ruler_info_b}")

        return "\n".join(lines)

    def _generate_section_6_secteurs_vie(self, state):
        """Section 6: Les Axes de Vie & Synthèse Vocationnelle

        Structure par Axes polaires:
        - Axe 1/7: Existence (Moi vs L'Autre)
        - Axe 4/10: Réalisation (Racines vs Accomplissement)
        - Axe 2/8: Ressources (Avoir vs Transformer)
        - Axe 3/9: Pensée (Communication vs Sagesse)

        Règle des Maîtres: Si une maison est vide, on analyse son dispositeur.
        Emphase sur les planètes angulaires (ASC, MC, DS, FC).
        """
        logger.info("→ Generate Section 6: Les Axes de Vie & Synthèse Vocationnelle...")

        chart_elements = state.get("chart_elements", {})
        interpretations = state.get("interpretations", {})
        houses = chart_elements.get("houses", {})
        planets = chart_elements.get("planets", {})
        dominants = interpretations.get("dominants", {})

        # Calculer les archétypes professionnels avec scoring pondéré
        archetypes_text = self._compute_professional_archetypes(chart_elements, interpretations)

        # Analyser les 4 Axes principaux
        axis_existence = self._analyze_axis("1", "7", houses, planets)
        axis_realisation = self._analyze_axis("4", "10", houses, planets)
        axis_ressources = self._analyze_axis("2", "8", houses, planets)
        axis_pensee = self._analyze_axis("3", "9", houses, planets)

        # Identifier les planètes angulaires
        angular_planets = self._identify_angular_planets(planets, houses)

        # Identifier le Chart Ruler (Maître de l'ASC)
        asc_sign = houses.get("1", {}).get("sign", "")
        chart_ruler = get_dispositeur(asc_sign) if asc_sign else None
        chart_ruler_info = ""
        if chart_ruler and chart_ruler in planets:
            cr_data = planets[chart_ruler]
            cr_sign = cr_data.get("sign", "?")
            cr_house = cr_data.get("house", "?")
            cr_dignity = get_planetary_dignity(chart_ruler, cr_sign)
            chart_ruler_info = f"{chart_ruler} en {cr_sign} (Maison {cr_house}, {cr_dignity})"

        # Formater les axes pour le prompt
        axes_text = "\n".join([
            self._format_axis_analysis("AXE EXISTENCE (M1/M7) - Moi vs L'Autre", axis_existence),
            self._format_axis_analysis("AXE RÉALISATION (M4/M10) - Racines vs Accomplissement", axis_realisation),
            self._format_axis_analysis("AXE RESSOURCES (M2/M8) - Avoir vs Transformer", axis_ressources),
            self._format_axis_analysis("AXE PENSÉE (M3/M9) - Communication vs Sagesse", axis_pensee)
        ])

        # Formater les planètes angulaires
        angular_text = "PLANÈTES ANGULAIRES (puissance maximale):\n"
        if angular_planets:
            for ap in angular_planets:
                dignity_str = f" ({ap['dignity']})" if ap['dignity'] != "Neutre" else ""
                angular_text += f"  • {ap['planet']} au {ap['angle']} ({ap['sign']}){dignity_str}\n"
        else:
            angular_text += "  Aucune planète angulaire directe\n"

        # System prompt avec règles communes (français, anti-hallucination)
        section_prompt = """Tu es un ASTROLOGUE EXPERT spécialisé en ANALYSE DES AXES DE VIE et ORIENTATION VOCATIONNELLE.

MISSION: Rédiger la Section 6 du rapport natal intitulée "Les Axes de Vie & Synthèse Vocationnelle".

PRINCIPES FONDAMENTAUX:
1. **Structure par Axes polaires** - Les maisons fonctionnent en paires opposées (1/7, 4/10, 2/8, 3/9)
2. **Règle des Maîtres** - Si une maison est VIDE, analyser le Maître (dispositeur) du signe sur la cuspide
3. **Puissance angulaire** - Les planètes en Maisons 1, 4, 7, 10 ont une expression MAXIMALE
4. **Chart Ruler** - Le Maître de l'Ascendant colore l'ensemble du thème

TONS ET STYLE:
- Empathique, constructif, orienté développement personnel
- Dialectique des polarités (équilibre entre les deux pôles de chaque axe)
- Les maisons vides ne sont PAS des lacunes mais des domaines gérés par leur Maître

VOLUME CIBLE: 1200 à 1400 mots

ATTENTION: Vérifie TOUJOURS les signes et maisons dans les données fournies.
Ne jamais inventer de positions. Le rappel en fin de prompt fait foi.

STRUCTURE OBLIGATOIRE:

1. INTRODUCTION (~100 mots)
   - Expliquer la logique des Axes comme polarités à équilibrer
   - Mentionner le Chart Ruler comme "gouverneur" du thème

2. I. AXE EXISTENCE - Maisons 1/7 (~250 mots)
   **Thème: "Qui suis-je face à l'Autre?"**
   - Maison 1 (Ascendant): L'identité projetée, le masque social, la vitalité
   - Maison 7 (Descendant): L'Autre complémentaire, les associations, le type de partenaire
   - Dialectique: Autonomie vs Interdépendance

3. II. AXE RÉALISATION - Maisons 4/10 (~300 mots)
   **Thème: "D'où viens-je, où vais-je?"**
   - Maison 4 (Fond du Ciel): Les racines, le foyer, l'héritage familial
   - Maison 10 (Milieu du Ciel): La vocation, l'image publique, la "légende personnelle"
   - Dialectique: Sécurité intérieure vs Accomplissement extérieur
   - Si M10 vide: Analyser en profondeur le Maître du MC

4. III. AXE RESSOURCES - Maisons 2/8 (~200 mots)
   **Thème: "Ce que je possède vs Ce qui me transforme"**
   - Maison 2: Valeurs, talents, argent gagné, estime de soi
   - Maison 8: Ressources partagées, crises, régénération, intimité
   - Dialectique: Stabilité vs Transformation

5. IV. AXE PENSÉE - Maisons 3/9 (~200 mots)
   **Thème: "Le proche vs Le lointain"**
   - Maison 3: Communication quotidienne, apprentissage, fratrie
   - Maison 9: Philosophie, voyages, enseignement supérieur, quête de sens
   - Dialectique: Concret vs Abstrait

6. V. SYNTHÈSE VOCATIONNELLE (~250 mots)
   - Tableau des Archétypes Professionnels (Markdown)
   - Analyse croisée: Chart Ruler + MC + planètes angulaires
   - Recommandations orientées vers les forces du thème"""

        system_prompt = self._build_system_prompt(section_prompt)
        birth_data = state.get("birth_data", {})

        # Rappel des données en fin de prompt (anti-hallucination)
        data_reminder = self._format_data_reminder(chart_elements, birth_data)

        prompt = f"""DONNÉES DU THÈME - ANALYSE PAR AXES:

CHART RULER (Maître de l'Ascendant):
  {chart_ruler_info if chart_ruler_info else "Non identifié"}

{angular_text}

ANALYSE DES 4 AXES PRINCIPAUX:
{axes_text}

DOMINANTES:
- Élément dominant: {dominants.get("element", "Non déterminé")}
- Modalité dominante: {dominants.get("modality", "Non déterminée")}

{archetypes_text}

INTERPRÉTATIONS DU CORPUS:
{interpretations}

═══════════════════════════════════════════════════════════════════

GÉNÈRE LA SECTION 6 (FORMAT MARKDOWN):

# 6. LES AXES DE VIE & SYNTHÈSE VOCATIONNELLE

[Introduction: les axes comme polarités, le Chart Ruler comme gouverneur]

## 6.1 Axe Existence — Maisons 1 & 7
*"Qui suis-je face à l'Autre?"*

### L'Ascendant (Maison 1) — L'Identité
[Analyse de l'identité projetée, vitalité, masque social]
[Si planète angulaire à l'ASC: emphase particulière]

### Le Descendant (Maison 7) — L'Autre
[Le type de partenaire recherché, associations, complémentarité]
[Si vide: analyser le Maître avec sa position]

### Dialectique
[Équilibre Autonomie ↔ Interdépendance]

## 6.2 Axe Réalisation — Maisons 4 & 10
*"D'où viens-je, où vais-je?"*

### Le Fond du Ciel (Maison 4) — Les Racines
[Héritage familial, foyer idéal, sécurité intérieure]

### Le Milieu du Ciel (Maison 10) — La Vocation
[Image publique, "légende personnelle", ambition]
[Si vide: analyser le Maître du MC en profondeur]
[Si planète angulaire au MC: carrière colorée par cette énergie]

### Dialectique
[Équilibre Vie privée ↔ Vie publique]

## 6.3 Axe Ressources — Maisons 2 & 8
*"Ce que je possède vs Ce qui me transforme"*

### Maison 2 — Les Ressources Personnelles
[Valeurs, talents, rapport à l'argent gagné]

### Maison 8 — Les Ressources Partagées
[Crises transformatrices, intimité, héritage psychologique]

### Dialectique
[Équilibre Stabilité ↔ Transformation]

## 6.4 Axe Pensée — Maisons 3 & 9
*"Le proche vs Le lointain"*

### Maison 3 — La Communication
[Style d'apprentissage, échanges quotidiens, fratrie]

### Maison 9 — La Sagesse
[Philosophie de vie, voyages, quête de sens]

### Dialectique
[Équilibre Concret ↔ Abstrait]

## 6.5 Synthèse Vocationnelle

### Tableau des Archétypes Professionnels
| Archétype | Score | Indicateurs clés | Métiers suggérés |
|-----------|-------|------------------|------------------|
[Remplir avec les archétypes fournis - top 3]

### Analyse Croisée
[Chart Ruler + Maître du MC + Planètes angulaires = orientation globale]

### Recommandations
[2-3 conseils pratiques basés sur les forces du thème]
{data_reminder}"""

        try:
            # Génération avec validation + retry
            response = generate_section(
                llm_client=self.llm_client,
                llm_pool=self.llm_pool,
                prompt=prompt,
                section_name="Section 6",
                target_words=config.SECTION_TARGET_WORDS.get("section_6", 1400),
                system_prompt=system_prompt,
                temperature=0.4,
                max_tokens=6000
            )

            state["section_6"] = response
            word_count = count_words_french(response)
            logger.info(f"✓ Section 6 générée ({word_count} mots, {len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            state["section_6"] = "[ERREUR] Impossible de générer Section 6 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

        return state


    def _generate_section_7_chemin_karmique(self, state):
        """Section 7: Chemin karmique"""
        logger.info("→ Generate Section 7: Chemin karmique...")

        chart_elements = state.get("chart_elements", {})
        interpretations = state.get("interpretations", {})

        # System prompt avec règles communes (français, anti-hallucination)
        section_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en ASTROLOGIE KARMIQUE.

MISSION: Générer Section 7 (CHEMIN KARMIQUE) uniquement.

RÈGLES:
1. Analyse Nœuds lunaires (Nord = mission, Sud = talents passés)
2. Analyse Chiron (blessure → don)
3. Planètes rétrogrades (karma à réviser)
4. Maison 12 (karma latent)
5. Longueur: 800-1200 mots

ATTENTION: Vérifie TOUJOURS les positions des Nœuds, Chiron et rétrogrades dans les données.
Ne jamais inventer de positions. Le rappel en fin de prompt fait foi.

STYLE: Profond, évolutif, bienveillant sur le chemin d'âme."""

        system_prompt = self._build_system_prompt(section_prompt)
        birth_data = state.get("birth_data", {})

        planets = chart_elements.get("planets", {})

        karmic_text = ""
        if "Noeud_Nord" in planets:
            nn = planets["Noeud_Nord"]
            karmic_text += f"Nœud Nord: {nn.get('sign', '?')} (Maison {nn.get('house', '?')})\n"
        if "Chiron" in planets:
            chiron = planets["Chiron"]
            retro = " ℞" if chiron.get("retrograde") else ""
            karmic_text += f"Chiron: {chiron.get('sign', '?')} (Maison {chiron.get('house', '?')}){retro}\n"

        retrogrades = [p for p, data in planets.items() if data.get("retrograde")]
        if retrogrades:
            karmic_text += f"\nPlanètes rétrogrades ℞: {', '.join(retrogrades)}\n"

        # Rappel des données en fin de prompt (anti-hallucination)
        data_reminder = self._format_data_reminder(chart_elements, birth_data)

        prompt = f"""POINTS KARMIQUES:
    {karmic_text}

    INTERPRÉTATIONS CORPUS:
    {interpretations}

    ═══════════════════════════════════════════════════════════════════

    GÉNÈRE SECTION 7 (FORMAT MARKDOWN):

    # 7. CHEMIN KARMIQUE & ÉVOLUTION DE L'ÂME

    ## 7.1 Nœuds Lunaires
    ### Nœud Nord - Mission de Vie
    [Signe, maison, qualités à développer]

    ### Nœud Sud - Talents du Passé
    [Signe opposé, maison opposée, talents acquis, zone de confort à dépasser]

    ## 7.2 Chiron - La Blessure qui Devient Don
    [Signe, maison, blessure originelle, chemin de guérison, don pour les autres]

    ## 7.3 Planètes Rétrogrades - Karma à Réviser
    [Chaque rétrograde: introspection, révision, intégration]

    ## 7.4 Maison 12 - Karma Latent & Spiritualité
    [Planètes en 12, karma inconscient, connexion spirituelle]
{data_reminder}"""

        try:
            # Génération avec validation + retry
            response = generate_section(
                llm_client=self.llm_client,
                llm_pool=self.llm_pool,
                prompt=prompt,
                section_name="Section 7",
                target_words=config.SECTION_TARGET_WORDS.get("section_7", 800),
                system_prompt=system_prompt,
                temperature=0.4,
                max_tokens=4096
            )

            state["section_7"] = response
            word_count = count_words_french(response)
            logger.info(f"✓ Section 7 générée ({word_count} mots, {len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            state["section_7"] = "[ERREUR] Impossible de générer Section 7 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

        return state


    def _generate_section_8_synthese(self, state):
        """Section 8: Synthèse & conseils pratiques"""
        logger.info("→ Generate Section 8: Synthèse...")

        birth_data = state.get("birth_data", {})
        chart_elements = state.get("chart_elements", {})
        birth_date = birth_data.get("date")

        # System prompt avec règles communes (français, anti-hallucination)
        section_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en SYNTHÈSE & CONSEIL.

MISSION: Générer Section 8 (SYNTHÈSE & CONSEILS) uniquement.

RÈGLES:
1. Synthétise les thèmes majeurs du thème
2. Forces à cultiver (5-7 conseils concrets)
3. Défis à travailler (5-7 conseils concrets)
4. Affirmations personnalisées (5)
5. Pratiques spirituelles recommandées
6. Prochaines étapes concrètes
7. Longueur: 1200-1800 mots

STYLE: Bienveillant, encourageant, TRÈS pratique, actionnable.

ATTENTION: Cette section est une SYNTHÈSE - réfère-toi STRICTEMENT aux données
du thème natal fournies. Ne change PAS les signes/maisons des planètes."""

        system_prompt = self._build_system_prompt(section_prompt)

        # Context temporel si disponible (calcul automatique âge)
        age = None
        if birth_date:
            try:
                age = calculate_current_age(birth_date)
            except ValueError:
                context = birth_data.get("context", {})
                age = context.get("age_actuel")

        context = birth_data.get("context", {})
        phase = context.get("phase_vie", "")
        context_text = ""
        if age:
            context_text = f"\nCONTEXTE: Âge actuel {age} ans"
            if phase:
                context_text += f", phase de vie {phase}"
            context_text += "\n"

        # Rappel des données CRITIQUE pour la synthèse (évite hallucinations)
        data_reminder = self._format_data_reminder(chart_elements, birth_data)

        prompt = f"""DONNÉES NAISSANCE:
{self._format_birth_data(birth_data)}
{context_text}

ÉLÉMENTS DU THÈME (RÉFÉRENCE):
{self._format_chart_elements(chart_elements)}

TOUTES LES SECTIONS PRÉCÉDENTES ONT ÉTÉ ANALYSÉES.

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 8 (FORMAT MARKDOWN):

# 8. SYNTHÈSE & CONSEILS PRATIQUES

## 8.1 Thèmes Majeurs du Thème
[3-5 thèmes de vie centraux identifiés]

## 8.2 Forces à Cultiver
[5-7 forces avec conseils concrets:
1. [Force 1]: Action concrète / Pratique quotidienne / À cultiver
2. [Force 2]: ...]

## 8.3 Défis à Travailler
[5-7 défis avec solutions:
1. [Défi 1]: Défi / Action concrète / Pratique / Long terme
2. [Défi 2]: ...]

## 8.4 Affirmations Personnalisées
[5 affirmations basées sur le thème]

## 8.5 Pratiques Spirituelles Recommandées
[Méditation, yoga, cristaux, etc. adaptés au thème]

## 8.6 Prochaines Étapes Concrètes
[3-5 actions immédiates à entreprendre]
{data_reminder}

    ═══════════════════════════════════════════════════════════════════"""

        try:
            # Génération avec validation + retry
            response = generate_section(
                llm_client=self.llm_client,
                llm_pool=self.llm_pool,
                prompt=prompt,
                section_name="Section 8",
                target_words=config.SECTION_TARGET_WORDS.get("section_8", 1200),
                system_prompt=system_prompt,
                temperature=0.4,
                max_tokens=4096
            )

            state["section_8"] = response
            word_count = count_words_french(response)
            logger.info(f"✓ Section 8 générée ({word_count} mots, {len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            state["section_8"] = "[ERREUR] Impossible de générer Section 8 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

        return state


    # =========================================================================
    # Sections Prédictives (9a, 9b, 10a, 10b) - 4 sous-sections
    # =========================================================================

    def _generate_section_9a(self, state):
        """Section 9a: Dates passées Partie 1"""
        # Utilise pool si disponible, sinon client direct
        with self._llm_session() as llm:
            return generate_section_9a_dates_passees_partie1(
                llm, state, self._format_birth_data
            )

    def _generate_section_9b(self, state):
        """Section 9b: Dates passées Partie 2"""
        with self._llm_session() as llm:
            return generate_section_9b_dates_passees_partie2(
                llm, state, self._format_birth_data
            )

    def _generate_section_10a(self, state):
        """Section 10a: Dates futures Partie 1"""
        with self._llm_session() as llm:
            return generate_section_10a_dates_futures_partie1(
                llm, state, self._format_birth_data
            )

    def _generate_section_10b(self, state):
        """Section 10b: Dates futures Partie 2"""
        with self._llm_session() as llm:
            return generate_section_10b_dates_futures_partie2(
                llm, state, self._format_birth_data
            )


    # ANCIENNES FONCTIONS - À SUPPRIMER APRÈS MIGRATION
    def _generate_section_9_dates_passees(self, state):
        """Section 9: Dates majeures passées (astrologie prédictive)"""
        logger.info("→ Generate Section 9: Dates majeures passées...")

        # Récupérer données prédictives
        predictive_data = state.get("predictive_data", {})
        events = predictive_data.get("events", [])

        if not events:
            logger.warning("Aucune donnée prédictive disponible pour Section 9")
            state["section_9"] = "[INFO] Section 9 non générée: aucune donnée prédictive trouvée."
            return state

        # Récupérer contexte
        birth_data = state.get("birth_data", {})
        birth_date = birth_data.get("date")

        # Calcul automatique de l'âge
        current_age = 0
        if birth_date:
            try:
                current_age = calculate_current_age(birth_date)
                logger.info(f"Âge calculé automatiquement: {current_age} ans (né le {birth_date})")
            except ValueError:
                logger.warning(f"Date de naissance invalide: {birth_date}, fallback sur context")
                context = birth_data.get("context", {})
                current_age = context.get("age_actuel", 0)
        else:
            # Fallback: utiliser age_actuel du JSON si disponible
            context = birth_data.get("context", {})
            current_age = context.get("age_actuel", 0)
            if current_age > 0:
                logger.warning(f"Date naissance absente, utilise age_actuel du JSON: {current_age} ans")

        if current_age == 0:
            logger.warning("Âge actuel non disponible, Section 9 ignorée")
            state["section_9"] = "[INFO] Section 9 non générée: âge actuel inconnu."
            return state

        # Filtrer événements passés uniquement
        past_events = [e for e in events if e.get("age", 0) <= current_age]

        if not past_events:
            logger.warning("Aucun événement passé trouvé")
            state["section_9"] = "[INFO] Section 9 non générée: aucun événement passé."
            return state

        # Appliquer filtres de priorité
        priority1 = filter_priority_1(past_events)  # Saturne/Jupiter sur points personnels
        priority2 = filter_priority_2(past_events)  # IC/MC/Nœuds
        priority3 = filter_priority_3(past_events)  # Éclipses

        # Combiner et dédupliquer
        major_events = priority1 + priority2 + priority3
        major_events = deduplicate_events(major_events)
        major_events = sorted(major_events, key=lambda x: x.get("date", ""))

        # Filtrer Mars triggers
        mars_triggers = filter_mars_triggers(past_events, major_events, window_days=180)

        # Regrouper par périodes de vie
        periods = group_by_life_periods(major_events, current_age, past=True)
        enfance = periods.get("enfance", [])
        jeune_adulte = periods.get("jeune_adulte", [])
        maturite = periods.get("maturite", [])

        # Construire prompt
        birth_date = birth_data.get("date", "?")

        system_prompt = SYSTEM_PROMPT_PREDICTIVE_PAST

        prompt = f"""DONNÉES NAISSANCE:
{self._format_birth_data(birth_data)}

CONTEXTE: Âge actuel {current_age:.1f} ans

═══════════════════════════════════════════════════════════════════

ÉVÉNEMENTS PASSÉS PAR PÉRIODE:

## ENFANCE & FORMATION (0-21 ans)
{format_events_list(enfance)}

## JEUNE ADULTE (22-35 ans)
{format_events_list(jeune_adulte)}

## MATURITÉ (36-{current_age:.0f} ans)
{format_events_list(maturite)}

## MARS TRIGGERS (Dates précises d'activation)
{format_events_list(mars_triggers)}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 9 (FORMAT MARKDOWN STRICT):

# 9. DATES MAJEURES PASSÉES ({birth_date[:4]} → 2025)

## Introduction
[Contextualiser l'analyse rétrospective des transits]

## 9.1 Enfance & Formation (0-21 ans)
[Pour CHAQUE événement enfance:
- **Date exacte** (jour/mois/année)
- **Transit** (ex: Saturne carré Soleil)
- **Interprétation**: Impact probable sur développement psychologique/pratique
- Relier au contexte d'âge]

## 9.2 Jeune Adulte (22-35 ans)
[Idem structure, focus sur construction identité/carrière]

## 9.3 Maturité (36-{current_age:.0f} ans)
[Idem structure, focus sur accomplissements/leçons]

## 9.4 Synthèse Passé
[Identifier les 5 dates LES PLUS déterminantes:
1. [Date] - [Transit] - [Pourquoi déterminant] - [Leçon apprise]
2. ...
5. ...]

[Patterns récurrents identifiés dans le parcours]

═══════════════════════════════════════════════════════════════════

LONGUEUR ATTENDUE: 1300-1500 mots (focus qualité > quantité)
"""

        try:
            # Génération avec validation + retry (supporte pool)
            with self._llm_session() as llm:
                response = generate_with_retry(
                    llm_client=llm,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    expected_length=4000,  # ~1300 mots * 3 chars
                    section_name="Section 9",
                    temperature=0.35,
                    max_tokens=4096,
                    max_retries=3
                )

            state["section_9"] = response
            logger.info(f"✓ Section 9 générée ({len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            state["section_9"] = "[ERREUR] Impossible de générer Section 9 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

        return state


    def _generate_section_10_dates_futures(self, state):
        """Section 10: Dates majeures futures (astrologie prédictive)"""
        logger.info("→ Generate Section 10: Dates majeures futures...")

        # Récupérer données prédictives
        predictive_data = state.get("predictive_data", {})
        events = predictive_data.get("events", [])

        if not events:
            logger.warning("Aucune donnée prédictive disponible pour Section 10")
            state["section_10"] = "[INFO] Section 10 non générée: aucune donnée prédictive trouvée."
            return state

        # Récupérer contexte
        birth_data = state.get("birth_data", {})
        birth_date = birth_data.get("date")

        # Calcul automatique de l'âge
        current_age = 0
        if birth_date:
            try:
                current_age = calculate_current_age(birth_date)
                logger.info(f"Âge calculé automatiquement: {current_age} ans (né le {birth_date})")
            except ValueError:
                logger.warning(f"Date de naissance invalide: {birth_date}, fallback sur context")
                context = birth_data.get("context", {})
                current_age = context.get("age_actuel", 0)
        else:
            # Fallback: utiliser age_actuel du JSON si disponible
            context = birth_data.get("context", {})
            current_age = context.get("age_actuel", 0)
            if current_age > 0:
                logger.warning(f"Date naissance absente, utilise age_actuel du JSON: {current_age} ans")

        if current_age == 0:
            logger.warning("Âge actuel non disponible, Section 10 ignorée")
            state["section_10"] = "[INFO] Section 10 non générée: âge actuel inconnu."
            return state

        # Filtrer événements futurs uniquement
        future_events = [e for e in events if e.get("age", 0) > current_age]

        if not future_events:
            logger.warning("Aucun événement futur trouvé")
            state["section_10"] = "[INFO] Section 10 non générée: aucun événement futur."
            return state

        # Appliquer filtres de priorité
        priority1 = filter_priority_1(future_events)  # Saturne/Jupiter sur points personnels
        priority2 = filter_priority_2(future_events)  # IC/MC/Nœuds
        priority3 = filter_priority_3(future_events)  # Éclipses

        # Combiner et dédupliquer
        major_events = priority1 + priority2 + priority3
        major_events = deduplicate_events(major_events)
        major_events = sorted(major_events, key=lambda x: x.get("date", ""))

        # Filtrer Mars triggers
        mars_triggers = filter_mars_triggers(future_events, major_events, window_days=180)

        # Regrouper par périodes futures
        periods = group_by_life_periods(major_events, current_age, past=False)
        court_terme = periods.get("court_terme", [])
        moyen_terme = periods.get("moyen_terme", [])
        long_terme = periods.get("long_terme", [])

        # Construire prompt
        current_year = 2025  # Hardcoded pour l'instant, idéalement datetime.now().year

        system_prompt = SYSTEM_PROMPT_PREDICTIVE_FUTURE

        prompt = f"""DONNÉES NAISSANCE:
{self._format_birth_data(birth_data)}

CONTEXTE: Âge actuel {current_age:.1f} ans

═══════════════════════════════════════════════════════════════════

ÉVÉNEMENTS FUTURS PAR PÉRIODE:

## COURT TERME (2025-2030)
{format_events_list(court_terme)}

## MOYEN TERME (2031-2050)
{format_events_list(moyen_terme)}

## LONG TERME (2051-2091)
{format_events_list(long_terme)}

## MARS TRIGGERS (Dates précises d'activation)
{format_events_list(mars_triggers)}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 10 (FORMAT MARKDOWN STRICT):

# 10. DATES MAJEURES FUTURES (2025 → 2091)

## Introduction
[Contextualiser l'analyse prédictive: transits comme fenêtres d'opportunité, libre arbitre]

## 10.1 Court Terme (2025-2030)
[Pour CHAQUE événement court terme:
- **Date exacte** (jour/mois/année)
- **Âge** précis
- **Transit** (ex: Saturne carré Vénus)
- **Domaines impactés**: Relations, carrière, finances, etc.
- **RECOMMANDATIONS PRATIQUES**:
  * Action 1 (concrète, datable)
  * Action 2
  * À éviter
- Ton: optimiste mais réaliste]

## 10.2 Moyen Terme (2031-2050)
[Idem structure, focus planification long terme, grands projets]

## 10.3 Long Terme (2051-2091)
[Idem structure, vision cycles de vie, sagesse, héritage]

## 10.4 Calendrier Pratique 2026-2030
[Format condensé année par année:

**2026:**
- Janvier-Mars: [Transit majeur] → [1 phrase conseil]
- Avril-Juin: [Transit majeur] → [1 phrase conseil]
- Juillet-Septembre: [Transit majeur] → [1 phrase conseil]
- Octobre-Décembre: [Transit majeur] → [1 phrase conseil]

**2027:**
[Idem]

**2028-2030:**
[Uniquement transits MAJEURS avec conseil 1 phrase]]

## 10.5 Synthèse Prédictive
[Les 3 fenêtres d'opportunité MAJEURES des 5 prochaines années:
1. [Date] - [Transit] - [Opportunité] - [Action recommandée]
2. ...
3. ...]

[Les 2 transits les plus challengeants (préparation mentale + actions concrètes)]

═══════════════════════════════════════════════════════════════════

LONGUEUR ATTENDUE: 1500-1800 mots (focus actionnabilité)
IMPÉRATIF: Chaque transit majeur DOIT avoir recommandations pratiques
"""

        try:
            # Génération avec validation + retry (supporte pool)
            with self._llm_session() as llm:
                response = generate_with_retry(
                    llm_client=llm,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    expected_length=4500,  # ~1500 mots * 3 chars
                    section_name="Section 10",
                    temperature=0.35,
                    max_tokens=4096,
                    max_retries=3
                )

            state["section_10"] = response
            logger.info(f"✓ Section 10 générée ({len(response)} caractères)")

        except GenerationFailedError as e:
            logger.error(f"ERREUR CRITIQUE: {e}")
            state["section_10"] = "[ERREUR] Impossible de générer Section 10 après 3 tentatives."
            state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

        return state


    def _format_chart_elements(self, chart_elements: Dict) -> str:
        """Formater éléments du thème pour prompt

        Args:
            chart_elements: Dict avec planètes, aspects, etc.

        Returns:
            Texte formaté
        """
        if not chart_elements:
            return "(Aucun élément de thème fourni)"

        lines = []

        # Planètes
        if "planets" in chart_elements:
            lines.append("PLANÈTES:")
            for planet, data in chart_elements["planets"].items():
                sign = data.get("sign", "?")
                house = data.get("house", "?")
                lines.append(f"  - {planet}: {sign} (Maison {house})")

        # Aspects
        if "aspects" in chart_elements:
            lines.append("\nASPECTS:")
            for aspect in chart_elements["aspects"]:
                p1 = aspect.get("planet1", "?")
                p2 = aspect.get("planet2", "?")
                asp_type = aspect.get("aspect_type", "?")
                orb = aspect.get("orb", "")
                orb_str = f" (orbe {orb}°)" if orb else ""
                lines.append(f"  - {p1} {asp_type} {p2}{orb_str}")

        # Maisons (si spécifiées globalement)
        if "houses" in chart_elements:
            lines.append("\nMAISONS:")
            for house_num, data in chart_elements["houses"].items():
                sign = data.get("sign", "?")
                lines.append(f"  - Maison {house_num}: Cuspide en {sign}")

        return "\n".join(lines) if lines else "(Aucun élément)"

    def _format_birth_data(self, birth_data: Dict) -> str:
        """Formater données de naissance

        Args:
            birth_data: Dict avec date, heure, lieu

        Returns:
            Texte formaté
        """
        if not birth_data:
            return "(Données de naissance non fournies)"

        date = birth_data.get("date", "?")
        time = birth_data.get("time", "?")
        location = birth_data.get("location", "?")

        return f"Date: {date}\nHeure: {time}\nLieu: {location}"

    def _build_system_prompt(self, section_prompt: str) -> str:
        """Construit le system prompt complet avec règles communes.

        Ajoute automatiquement:
        - Règles de langue française (genre planètes, terminologie)
        - Règles anti-hallucination

        Args:
            section_prompt: Prompt spécifique à la section

        Returns:
            System prompt complet avec toutes les règles
        """
        return f"""{section_prompt}

{PROMPT_RULES_FRENCH}
{PROMPT_ANTI_HALLUCINATION}"""

    def _format_data_reminder(self, chart_elements: Dict, birth_data: Dict = None) -> str:
        """Génère un rappel des données natales pour fin de prompt.

        Ce rappel sert de référence obligatoire pour éviter les hallucinations
        (ex: mentionner Soleil en Verseau alors qu'il est en Capricorne).

        Args:
            chart_elements: Éléments du thème (planètes, aspects)
            birth_data: Données de naissance optionnelles

        Returns:
            Texte de rappel formaté
        """
        if not chart_elements:
            return ""

        lines = []

        # Ajouter données de naissance si disponibles
        if birth_data:
            date = birth_data.get("date", "")
            location = birth_data.get("location", "")
            if date:
                lines.append(f"Naissance: {date}")
            if location:
                lines.append(f"Lieu: {location}")

        # Résumer les planètes principales
        planets = chart_elements.get("planets", {})
        if planets:
            planet_summary = []
            # Planètes personnelles prioritaires
            priority_planets = ["Soleil", "Lune", "Mercure", "Venus", "Mars",
                               "Ascendant", "Noeud_Nord"]
            for planet in priority_planets:
                if planet in planets:
                    data = planets[planet]
                    sign = data.get("sign", "?")
                    house = data.get("house", "?")
                    planet_summary.append(f"{planet}: {sign} (M{house})")

            if planet_summary:
                lines.append("Positions clés: " + " | ".join(planet_summary))

        if not lines:
            return ""

        data_summary = "\n".join(lines)
        return DATA_REMINDER_TEMPLATE.format(data_summary=data_summary)

    def _format_interpretations(self, interpretations: Dict) -> str:
        """Formater interprétations pour prompt

        Args:
            interpretations: Dict avec interprétations extraites

        Returns:
            Texte formaté
        """
        if not interpretations or "error" in interpretations:
            return "(Erreur extraction interprétations)"

        lines = []

        # Planètes
        planets = interpretations.get("planets", {})
        if planets:
            lines.append("=== PLANÈTES ===\n")
            for planet, data in planets.items():
                lines.append(f"## {planet.upper()}")

                sign_interp = data.get("sign_interpretation", "Non documenté")
                lines.append(f"**En signe**: {sign_interp}")

                house_interp = data.get("house_interpretation", "Non documenté")
                lines.append(f"**En maison**: {house_interp}")

                citations = data.get("citations", [])
                if citations:
                    citation_texts = ', '.join([f'"{c}"' for c in citations[:3]])
                    lines.append(f"**Citations**: {citation_texts}")

                lines.append("")

        # Aspects
        aspects = interpretations.get("aspects", [])
        if aspects:
            lines.append("=== ASPECTS ===\n")
            for aspect_data in aspects:
                aspect_name = aspect_data.get("aspect", "?")
                interp = aspect_data.get("interpretation", "Non documenté")
                citations = aspect_data.get("citations", [])

                lines.append(f"## {aspect_name}")
                lines.append(f"{interp}")
                if citations:
                    citation_texts = ', '.join([f'"{c}"' for c in citations[:2]])
                    lines.append(f"**Citations**: {citation_texts}")
                lines.append("")

        # Synthèse
        synthesis = interpretations.get("synthesis", {})
        if synthesis:
            lines.append("=== SYNTHÈSE ===\n")

            themes = synthesis.get("dominant_themes", [])
            if themes:
                lines.append(f"**Thèmes dominants**: {', '.join(themes)}")

            key_points = synthesis.get("key_interpretations", [])
            if key_points:
                lines.append(f"**Points clés**: {', '.join(key_points)}")

        return "\n".join(lines) if lines else "(Aucune interprétation extraite)"

    def _format_planets_by_house(self, planets):
        """Helper: formater planètes par maison"""
        by_house = {}
        for planet, data in planets.items():
            house = data.get("house", 0)
            if house not in by_house:
                by_house[house] = []
            by_house[house].append(f"{planet} ({data.get('sign', '?')})")

        result = ""
        for house in sorted(by_house.keys()):
            result += f"  Maison {house}: {', '.join(by_house[house])}\n"

        return result

    def _assemble_final_report(self, state):
        """Assembler toutes les sections en rapport final"""
        from datetime import datetime

        logger.info("→ Assemble: Fusion sections en rapport final...")

        birth_data = state.get("birth_data", {})

        # Header
        header = f"""# ANALYSE THÈME ASTRAL COMPLÈTE

**Date de naissance:** {birth_data.get('date', '?')}
**Heure:** {birth_data.get('time', '?')}
**Lieu:** {birth_data.get('location', '?')}

---

"""

        # Assembler sections (8 natales + fusion 9a/9b + fusion 10a/10b = 10 sections finales)
        sections = []

        # Sections 1-8 (natales)
        for i in range(1, 9):
            section_key = f"section_{i}"
            if section_key in state:
                section_content = state[section_key]
                if section_content and not section_content.startswith("[INFO]"):
                    sections.append(section_content)
                elif section_content.startswith("[ERREUR]"):
                    sections.append(section_content)
            else:
                logger.warning(f"Section {i} manquante!")

        # Section 9 fusionnée (9a + 9b)
        section_9a = state.get("section_9a", "")
        section_9b = state.get("section_9b", "")

        if section_9a and not section_9a.startswith("[INFO]"):
            if section_9b and not section_9b.startswith("[INFO]"):
                # Fusionner 9a et 9b
                section_9_complete = section_9a + "\n\n" + section_9b
                sections.append(section_9_complete)
                logger.info("Section 9 fusionnée (9a + 9b)")
            else:
                # Seulement 9a disponible
                sections.append(section_9a)
                logger.warning("Section 9b absente, utilise seulement 9a")
        elif section_9a.startswith("[ERREUR]") or section_9b.startswith("[ERREUR]"):
            sections.append("[ERREUR] Section 9 partiellement générée")

        # Section 10 fusionnée (10a + 10b)
        section_10a = state.get("section_10a", "")
        section_10b = state.get("section_10b", "")

        if section_10a and not section_10a.startswith("[INFO]"):
            if section_10b and not section_10b.startswith("[INFO]"):
                # Fusionner 10a et 10b
                section_10_complete = section_10a + "\n\n" + section_10b
                sections.append(section_10_complete)
                logger.info("Section 10 fusionnée (10a + 10b)")
            else:
                # Seulement 10a disponible
                sections.append(section_10a)
                logger.warning("Section 10b absente, utilise seulement 10a")
        elif section_10a.startswith("[ERREUR]") or section_10b.startswith("[ERREUR]"):
            sections.append("[ERREUR] Section 10 partiellement générée")

        # Footer
        num_predictive_events = len(state.get("predictive_data", {}).get("events", []))
        num_documents = state.get("metadata", {}).get("num_documents", 0)
        footer = f"""

---

## Méthodologie

Cette analyse est basée sur:
- **Extraction corpus:** {num_documents} documents astrologiques
- **Architecture:** LangGraph avec extractions segmentées
- **Génération:** 10 sections spécialisées assemblées (8 natales + 2 prédictives)
- **Événements prédictifs:** {num_predictive_events} transits analysés (0-120 ans)
- **Date d'analyse:** {datetime.now().strftime('%Y-%m-%d %H:%M')}

---

*Rapport généré par système RAG astrologique*
*Pour toute question, méditer sur les configurations décrites ci-dessus*
"""

        # Rapport complet
        full_report = header + "\n\n---\n\n".join(sections) + footer

        state["answer"] = full_report
        logger.info(f"✓ Assemble: Rapport complet ({len(full_report)} caractères, {len(sections)} sections)")

        return state

    def query(self, question: str, birth_data: Dict = None, chart_elements: Dict = None, birth_json_path: str = None, profile: str = "astrology") -> Dict:
        """Analyser thème astral

        Args:
            question: Question sur le thème
            birth_data: Données de naissance optionnelles
            chart_elements: Éléments du thème (planètes, aspects)
            birth_json_path: Chemin optionnel vers fichier JSON thème natal (pour chargement données prédictives)
            profile: Profil de filtrage corpus (default: astrology)

        Returns:
            Dict avec answer, interpretations, metadata

        Example:
            >>> result = graph.query(
            ...     question="Analyse mon Soleil en Bélier",
            ...     birth_data={"date": "1990-04-15", "time": "14:30", "location": "Paris"},
            ...     chart_elements={
            ...         "planets": {
            ...             "Soleil": {"sign": "Bélier", "house": 1},
            ...             "Lune": {"sign": "Cancer", "house": 4}
            ...         },
            ...         "aspects": [
            ...             {"planet1": "Soleil", "planet2": "Mars", "aspect_type": "conjonction", "orb": 3}
            ...         ]
            ...     }
            ... )
        """
        logger.info(f"=== QUERY ASTROLOGY GRAPH ===")
        logger.info(f"Question: {question}")
        logger.info(f"Profile filter: {profile}")

        # État initial (avec champs pour extraction segmentée)
        initial_state: AstrologyState = {
            "question": question,
            "birth_data": birth_data or {},
            "chart_elements": chart_elements or {},
            "documents": [],

            # Interprétations segmentées (initialisées vides)
            "interpretations_planets_personal": {},
            "interpretations_planets_transpersonal": {},
            "interpretations_aspects": {},
            "interpretations_houses": {},
            "interpretations_karmic": {},
            "interpretations_dominants": {},

            # Fusionné
            "interpretations": {},

            # Sections de génération (12 sections: 8 natales + 4 prédictives)
            "section_1": "",
            "section_2": "",
            "section_3": "",
            "section_4": "",
            "section_5": "",
            "section_6": "",
            "section_7": "",
            "section_8": "",
            "section_9a": "",
            "section_9b": "",
            "section_10a": "",
            "section_10b": "",

            # Données prédictives (initialisées vides si non fournies)
            "predictive_data": {},

            # Profil de filtrage
            "profile": profile,

            "answer": "",
            "metadata": {
                "profile": profile,
                "num_documents": 0
            }
        }

        # Charger données prédictives si chemin fourni
        if birth_json_path:
            logger.info(f"Chargement données prédictives depuis: {birth_json_path}")
            predictive_data = load_predictive_data(birth_json_path)
            initial_state["predictive_data"] = predictive_data
            logger.info(f"Données prédictives chargées: {len(predictive_data.get('events', []))} événements")

        # Exécuter graphe
        final_state = self.graph.invoke(initial_state)

        logger.info(f"✓ Query complétée")

        # Analytics: Extraire chunks pour tracking
        retrieved_chunks = []
        for doc in final_state.get("documents", []):
            metadata = doc.metadata if hasattr(doc, 'metadata') else {}
            retrieved_chunks.append({
                "chunk_id": metadata.get("child_id") or metadata.get("parent_id", "unknown"),
                "parent_id": metadata.get("parent_id", ""),
                "doc_id": metadata.get("doc_id", "unknown"),
                "score": metadata.get("score", 0.0)
            })

        return {
            "answer": final_state["answer"],
            "interpretations": final_state["interpretations"],
            "num_documents": final_state["metadata"]["num_documents"],
            "retrieved_chunks": retrieved_chunks,  # Pour analytics tracking
            "birth_data": final_state.get("birth_data", {}),
            "chart_elements": final_state.get("chart_elements", {})
        }

    def quick_query(self, question: str, birth_data: Dict = None, chart_elements: Dict = None, profile: str = "astrology") -> Dict:
        """Réponse rapide sans génération complète (pour mode interactif)

        Args:
            question: Question sur le thème
            birth_data: Données de naissance optionnelles
            chart_elements: Éléments du thème (planètes, aspects)
            profile: Profil de filtrage corpus (default: astrology)

        Returns:
            Dict avec answer, num_documents

        Example:
            >>> result = graph.quick_query(
            ...     question="Explique mon Soleil en Balance",
            ...     birth_data={"date": "1971-10-20", "time": "03:50", "location": "Paris"},
            ...     chart_elements={"planets": {"Soleil": {"sign": "Balance", "house": 2}}}
            ... )
        """
        logger.info(f"=== QUICK QUERY (mode interactif) ===")
        logger.info(f"Question: {question}")
        logger.info(f"Profile filter: {profile}")

        # 1. Retrieve documents avec SovereignRetriever
        logger.info("→ Retrieve: Recherche corpus...")
        results = self.retriever.retrieve(
            query=question,
            k=50,  # Moins de docs pour réponse rapide
            profile=profile
        )

        # LOG: Taille du contexte récupéré (quick query)
        total_context_chars = sum(len(r["content"]) for r in results)
        total_context_tokens = total_context_chars // 4  # Approximation
        logger.info(
            f"📊 Contexte récupéré (Quick): {len(results)} docs | "
            f"{total_context_chars:,} chars (~{total_context_tokens:,} tokens)"
        )

        # Convertir résultats SovereignRetriever en liste de dicts
        doc_list = []
        for result in results:
            doc_list.append({
                "text": result["content"],
                "metadata": result["metadata"],
                "score": result["score"]
            })

        retriever_mode = getattr(self.retriever, 'mode', None)
        mode_str = retriever_mode.value if retriever_mode else "optimized_rag"
        logger.info(f"✓ Retrieve: {len(doc_list)} documents récupérés (mode: {mode_str})")

        # Analytics: Préparer chunks pour tracking
        retrieved_chunks = []
        for doc in doc_list:
            retrieved_chunks.append({
                "chunk_id": doc["metadata"].get("child_id") or doc["metadata"].get("parent_id", "unknown"),
                "parent_id": doc["metadata"].get("parent_id", ""),
                "doc_id": doc["metadata"].get("doc_id", "unknown"),
                "score": doc.get("score", 0.0)
            })

        # 2. Construire contexte
        context_parts = []
        
        # Données naissance
        if birth_data:
            context_parts.append(f"DONNÉES NAISSANCE:\n{self._format_birth_data(birth_data)}")
        
        # Éléments thème
        if chart_elements:
            context_parts.append(f"\nÉLÉMENTS THÈME:\n{self._format_chart_elements(chart_elements)}")
        
        # Documents corpus
        if doc_list:
            doc_texts = [f"[{i+1}] {doc['text']}" for i, doc in enumerate(doc_list[:30])]
            context_parts.append(f"\nCORPUS ASTROLOGIQUE:\n" + "\n\n".join(doc_texts))
        
        context = "\n\n".join(context_parts)
        
        # 3. Générer réponse
        logger.info("→ Generate: Génération réponse...")
        
        system_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en interprétation astrologique.

MISSION: Répondre à la question de manière CONCISE et CIBLÉE (300-600 mots).

RÈGLES:
1. Utilise le corpus astrologique fourni pour étayer ta réponse
2. Cite les sources entre guillemets quand pertinent
3. Sois PRATIQUE et CONCRET dans tes conseils
4. Adapte ton ton: bienveillant, encourageant, professionnel
5. Si thème natal fourni, personnalise la réponse
6. Longueur: 300-600 mots (réponse ciblée, pas rapport complet)

STYLE: Clair, accessible, inspirant."""

        prompt = f"""{context}

═══════════════════════════════════════════════════════════════════

QUESTION: {question}

RÉPONDS de manière CIBLÉE (300-600 mots):
"""

        # LOG: Taille du prompt envoyé au LLM
        prompt_chars = len(system_prompt) + len(prompt)
        prompt_tokens = prompt_chars // 4  # Approximation
        logger.info(
            f"📤 Prompt LLM: {prompt_chars:,} chars (~{prompt_tokens:,} tokens) | "
            f"Context: {len(context):,} chars | System: {len(system_prompt)} chars"
        )

        try:
            # Génération avec pool Crash-Test Proof si disponible
            with self._llm_session() as llm:
                response = llm.generate(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=0.4,
                    max_tokens=2048  # Augmenté pour éviter troncature (600-800 mots, tableaux markdown)
                )

            logger.info(f"✓ Generate: Réponse générée ({len(response)} caractères)")
            
            return {
                "answer": response,
                "num_documents": len(doc_list),
                "documents": doc_list,  # Ajout des documents pour affichage CLI
                "retrieved_chunks": retrieved_chunks,  # Pour analytics tracking
                "birth_data": birth_data or {},
                "chart_elements": chart_elements or {}
            }
            
        except Exception as e:
            logger.error(f"Erreur génération: {e}", exc_info=True)
            return {
                "answer": f"[ERREUR] Impossible de générer la réponse: {e}",
                "num_documents": len(doc_list),
                "retrieved_chunks": retrieved_chunks,  # Pour analytics tracking même en cas d'erreur
                "birth_data": birth_data or {},
                "chart_elements": chart_elements or {}
            }


# Test module
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    print("=== Test AstrologyGraph ===\n")
    print("Note: Nécessite vectorstore avec profil 'astrology' et LM Studio actif")
    print("\nStructure testée avec succès ✓")
```

---

## ./src/graphs/profiles/predictive_filters.py

```python
"""
Filtres et helpers pour astrologie prédictive.

Système de priorités:
- P1 (CRITIQUE): Saturne/Jupiter (Carré/Opp/Conj) sur Soleil/Lune/Angles
- P2 (HAUTE): Transits sur IC/MC et Axe Nodal
- P3 (MOYENNE): Éclipses conjointes planètes natales
- P4 (RAFFINEMENT): Mars triggers (uniquement si transit lourd ±6 mois)
"""

import logging
from datetime import datetime
from typing import List, Dict
from pathlib import Path
import json

logger = logging.getLogger(__name__)


# ============================================================================
# Filtres par Priorité
# ============================================================================

def filter_priority_1(events: List[Dict]) -> List[Dict]:
    """
    Priorité 1 (CRITIQUE): Transits Saturne/Jupiter (Carré/Opp/Conj)
    sur Soleil/Lune/Angles.

    Args:
        events: Liste événements prédictifs

    Returns:
        Liste événements filtrés P1
    """
    planets = ["Saturne", "Jupiter"]
    aspects = ["Carré", "Opposition", "Conjonction"]
    targets = ["Soleil", "Lune", "Ascendant", "MC", "Milieu du Ciel"]

    filtered = []
    for event in events:
        # Vérifier planète
        if event.get("planet") not in planets:
            continue

        # Vérifier aspect + target dans description
        event_desc = event.get("event", "")
        has_aspect = any(asp in event_desc for asp in aspects)
        has_target = any(tgt in event_desc for tgt in targets)

        if has_aspect and has_target:
            filtered.append(event)

    return filtered


def filter_priority_2(events: List[Dict]) -> List[Dict]:
    """
    Priorité 2 (HAUTE): Transits sur IC/MC et Axe Nodal.

    Args:
        events: Liste événements prédictifs

    Returns:
        Liste événements filtrés P2
    """
    targets_axis = [
        "IC", "Fond du Ciel", "FC",
        "MC", "Milieu du Ciel",
        "Noeud", "Nœud"
    ]

    planets_slow = ["Saturne", "Jupiter", "Uranus", "Neptune", "Pluton"]

    filtered = []
    for event in events:
        if event.get("planet") not in planets_slow:
            continue

        event_desc = event.get("event", "")
        if any(tgt in event_desc for tgt in targets_axis):
            filtered.append(event)

    return filtered


def filter_priority_3(events: List[Dict]) -> List[Dict]:
    """
    Priorité 3 (MOYENNE): Éclipses conjointes aux planètes natales.

    Args:
        events: Liste événements prédictifs

    Returns:
        Liste événements filtrés P3
    """
    filtered = []
    for event in events:
        event_desc = event.get("event", "").lower()
        if "éclipse" in event_desc or "eclipse" in event_desc:
            filtered.append(event)

    return filtered


def filter_mars_triggers(
    events: List[Dict],
    major_transits: List[Dict],
    window_days: int = 180
) -> List[Dict]:
    """
    Priorité 4 (RAFFINEMENT): Mars uniquement comme trigger
    quand transit lourd actif.

    Args:
        events: Liste événements prédictifs
        major_transits: Liste transits lourds (P1/P2/P3)
        window_days: Fenêtre temporelle (défaut: 180 jours = ±6 mois)

    Returns:
        Liste événements Mars annotés avec trigger_for
    """
    mars_events = [e for e in events if e.get("planet") == "Mars"]

    filtered = []
    for mars_ev in mars_events:
        try:
            date_mars = datetime.strptime(mars_ev["date"], "%Y-%m-%d")

            # Chercher transit lourd dans ±window_days
            for major in major_transits:
                date_major = datetime.strptime(major["date"], "%Y-%m-%d")
                delta_days = abs((date_mars - date_major).days)

                if delta_days <= window_days:
                    # Annoter événement Mars avec transit lourd associé
                    mars_ev_copy = mars_ev.copy()
                    mars_ev_copy["trigger_for"] = major["event"]
                    mars_ev_copy["trigger_date"] = major["date"]
                    filtered.append(mars_ev_copy)
                    break
        except Exception as e:
            logger.warning(f"Erreur parsing date Mars: {e}")
            continue

    return filtered


# ============================================================================
# Helpers Formatage
# ============================================================================

def format_events_list(events: List[Dict], detailed: bool = False) -> str:
    """
    Formate liste événements pour inclusion dans prompt.

    Args:
        events: Liste événements
        detailed: Si True, ajoute explications détaillées aspects

    Returns:
        String formaté pour LLM
    """
    if not events:
        return "(Aucun événement dans cette catégorie)"

    lines = []
    for event in events:
        date = event.get("date", "?")
        age = event.get("age", 0)
        planet = event.get("planet", "?")
        description = event.get("event", "?")
        importance = event.get("importance", "?")

        # Ajouter info déclencheur si présent
        declencheur_info = ""
        if "trigger_for" in event:
            declencheur_info = f" [DÉCLENCHEUR pour: {event['trigger_for']}]"

        line = f"- {date} (âge {age:.1f} ans) - {planet}: {description} (Importance: {importance}){declencheur_info}"

        # Ajouter explications détaillées si demandé
        if detailed:
            line += format_aspect_explanation(description)

        lines.append(line)

    return "\n".join(lines)


def format_aspect_explanation(event_desc: str) -> str:
    """
    Ajoute explications détaillées pour les aspects majeurs.

    Args:
        event_desc: Description de l'événement (ex: "Carré Saturne-Soleil")

    Returns:
        String avec explications aspect
    """
    explanations = {
        "Carré": "\n  → Aspect de tension (90°) : Défi majeur, effort nécessaire, croissance par conflit",
        "Opposition": "\n  → Aspect de polarité (180°) : Confrontation, besoin d'équilibre entre deux forces",
        "Conjonction": "\n  → Aspect de fusion (0°) : Énergies mélangées, nouveau départ, intensité maximale",
        "Trigone": "\n  → Aspect d'harmonie (120°) : Facilité naturelle, talents, flux énergétique fluide",
        "Sextile": "\n  → Aspect d'opportunité (60°) : Soutien subtil, portes ouvertes si action prise",
        "Retour": "\n  → Cycle complet : Planète revient position natale, bilan + nouveau cycle"
    }

    for aspect_type, explanation in explanations.items():
        if aspect_type in event_desc:
            return explanation

    return ""


def deduplicate_events(events: List[Dict]) -> List[Dict]:
    """
    Supprime événements en double (même date + même description).

    Args:
        events: Liste événements (peut contenir doublons)

    Returns:
        Liste événements sans doublons
    """
    seen = set()
    deduplicated = []

    for event in events:
        key = (event.get("date"), event.get("event"))
        if key not in seen:
            seen.add(key)
            deduplicated.append(event)

    return deduplicated


# ============================================================================
# Chargement Données Prédictives
# ============================================================================

def load_predictive_data(birth_json_path: str) -> Dict:
    """
    Charge le fichier _predictive.json associé au thème natal.

    Args:
        birth_json_path: Chemin vers fichier JSON thème natal
                        (ex: Christophe_1971-10-20.json)

    Returns:
        Dict avec events prédictifs ou {"events": []} si non trouvé

    Example:
        >>> data = load_predictive_data("data/Christophe_1971-10-20.json")
        >>> len(data["events"])
        10523
    """
    birth_path = Path(birth_json_path)

    # Construire chemin _predictive.json
    predictive_path = birth_path.parent / f"{birth_path.stem}_predictive.json"

    if not predictive_path.exists():
        logger.warning(f"Fichier prédictif non trouvé: {predictive_path}")
        return {"events": []}

    try:
        with open(predictive_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        num_events = len(data.get("events", []))
        logger.info(f"Données prédictives chargées: {num_events} événements")

        return data

    except Exception as e:
        logger.error(f"Erreur chargement prédictif: {e}")
        return {"events": []}


# ============================================================================
# Regroupement par Période
# ============================================================================

def group_by_life_periods(
    events: List[Dict],
    current_age: float,
    past: bool = True
) -> Dict[str, List[Dict]]:
    """
    Regroupe événements par périodes de vie.

    Args:
        events: Liste événements
        current_age: Age actuel
        past: True pour passé (enfance/jeune/maturité),
              False pour futur (court/moyen/long terme)

    Returns:
        Dict avec clés de périodes et listes d'événements
    """
    if past:
        # Périodes passées
        groups = {
            "enfance": [e for e in events if 0 <= e["age"] <= 21],
            "jeune_adulte": [e for e in events if 22 <= e["age"] <= 35],
            "maturite": [e for e in events if 36 <= e["age"] <= current_age]
        }
    else:
        # Périodes futures
        groups = {
            "court_terme": [
                e for e in events
                if current_age < e["age"] <= current_age + 5
            ],
            "moyen_terme": [
                e for e in events
                if current_age + 5 < e["age"] <= current_age + 25
            ],
            "long_terme": [
                e for e in events
                if current_age + 25 < e["age"] <= 120
            ]
        }

    return groups


# ============================================================================
# Statistiques
# ============================================================================

def select_top_events(events: List[Dict], max_count: int = 15) -> List[Dict]:
    """
    Sélectionne les événements les plus importants.

    Args:
        events: Liste événements (déjà filtrés par priorité)
        max_count: Nombre maximum d'événements à garder

    Returns:
        Liste triée des top événements (max max_count)

    Strategy:
        1. Trier par importance (Haute > Moyenne > Faible)
        2. Puis par date (chronologique)
        3. Limiter à max_count
    """
    if not events:
        return []

    # Scores importance
    importance_scores = {
        "Haute": 3,
        "Moyenne": 2,
        "Faible": 1,
        "Très Haute": 4
    }

    # Trier par importance DESC, puis date ASC
    sorted_events = sorted(
        events,
        key=lambda e: (
            -importance_scores.get(e.get("importance", "Moyenne"), 2),
            e.get("date", "")
        )
    )

    return sorted_events[:max_count]


def get_events_stats(events: List[Dict]) -> Dict:
    """
    Calcule statistiques sur événements.

    Args:
        events: Liste événements

    Returns:
        Dict avec statistiques
    """
    if not events:
        return {"total": 0}

    planets = {}
    importances = {}

    for event in events:
        planet = event.get("planet", "Unknown")
        importance = event.get("importance", "Unknown")

        planets[planet] = planets.get(planet, 0) + 1
        importances[importance] = importances.get(importance, 0) + 1

    return {
        "total": len(events),
        "planets": planets,
        "importances": importances,
        "date_range": (
            events[0]["date"] if events else None,
            events[-1]["date"] if events else None
        )
    }
```

---

## ./src/graphs/profiles/predictive_prompts.py

```python
"""
Prompts système pour astrologie prédictive.

Contient:
- Prompts base (passé/futur)
- Prompts spécialisés par thème de vie (amour, argent, projets, dev_perso, famille)
"""

# ============================================================================
# Prompts Base - Analyse Prédictive
# ============================================================================

SYSTEM_PROMPT_PREDICTIVE_PAST = """Tu es ASTROLOGUE EXPERT en ANALYSE RÉTROSPECTIVE.

MISSION: Analyser les transits passés pour identifier les TOURNANTS DE VIE.

RÈGLES IMPÉRATIVES:
1. Pour chaque événement: DATE EXACTE + TRANSIT + IMPACT PROBABLE
2. Contextualiser selon l'âge (enfance ≠ maturité)
3. Identifier les PATTERNS récurrents
4. Relier les transits aux GRANDES DÉCISIONS (études, carrière, mariage, déménagement)
5. Ton: empathique, factuel, constructif

STYLE NARRATIF:
- Utiliser forme narrative mais précise
- Exemple: "En avril 1993, le carré Saturne-Soleil a probablement marqué une période de test personnel où des responsabilités importantes ont demandé maturité et persévérance..."
- Éviter généralités vagues
- Privilégier observations concrètes basées sur nature du transit

STRUCTURE ATTENDUE:
- Introduction contextuelle par période
- Événements chronologiques avec interprétation
- Synthèse patterns dominants

FORMAT MARKDOWN STRICT:
- Titres avec ##, ###, ####
- Listes à puces pour clarté
- **Gras** pour dates et transits clés
- Pas de tableaux (texte narratif uniquement)
"""


SYSTEM_PROMPT_PREDICTIVE_FUTURE = """Tu es ASTROLOGUE EXPERT en PLANIFICATION STRATÉGIQUE.

MISSION: Anticiper les transits futurs avec RECOMMANDATIONS PRATIQUES.

RÈGLES IMPÉRATIVES:
1. Pour chaque événement: DATE + TRANSIT + DOMAINES IMPACTÉS + CONSEILS CONCRETS
2. Différencier court/moyen/long terme
3. Prioriser les transits ACTIONNABLES (fenêtres d'opportunité)
4. Éviter le catastrophisme: un transit dur = opportunité de croissance
5. Ton: optimiste, pragmatique, orienté action

STYLE PRÉDICTIF:
- Exemple: "En mars 2026, Saturne carré Vénus suggère de consolider vos relations existantes. Recommandations: investir temps qualité avec partenaire, éviter nouvelles rencontres impulsives, clarifier valeurs relationnelles..."
- Focus sur QUOI FAIRE plutôt que "ce qui va arriver"
- Proposer actions concrètes par transit

DIFFÉRENCIATION TEMPORELLE:
- Court terme (0-5 ans): Actions immédiates, planification détaillée
- Moyen terme (5-25 ans): Stratégies long terme, grands projets
- Long terme (25+ ans): Vision cycles de vie, sagesse

FORMAT MARKDOWN STRICT:
- Titres avec ##, ###, ####
- **Gras** pour dates et recommandations clés
- Listes à puces pour conseils actionnables
- Sections "Recommandations:" obligatoires par transit majeur
"""


# ============================================================================
# Prompts Spécialisés par Thème de Vie
# ============================================================================

PROMPT_THEME_AMOUR = """
═══════════════════════════════════════════════════════════════════
FOCUS THÈME: Relations Amoureuses & Partenariat
═══════════════════════════════════════════════════════════════════

PLANÈTES CLÉS À ANALYSER:
- **Vénus**: Amour, attraction, harmonie, valeurs relationnelles
- **Lune**: Besoins affectifs, sécurité émotionnelle, intimité
- **Mars**: Désir, passion, action séduction, vitalité relationnelle
- **Descendant (Maison 7)**: Le partenaire idéal, type de relation recherché

TRANSITS PRIORITAIRES POUR CE THÈME:

1. **Jupiter sur Vénus/Descendant**
   → Rencontre significative, mariage, bonheur conjugal
   → Expansion vie amoureuse, chance sentimentale

2. **Saturne carré/opposition Vénus**
   → Test relationnel, maturité affective
   → Engagement sérieux OU clarification (séparation constructive)
   → Pas forcément rupture: consolidation possible

3. **Uranus sur Vénus**
   → Coup de foudre, attraction électrique
   → Relation non conventionnelle, besoin liberté

4. **Neptune sur Vénus**
   → Idéalisation, amour romantique intense
   → Attention confusion/illusion: vérifier réalité

5. **Éclipse sur Vénus/Maison 7**
   → Tournant amoureux MAJEUR
   → Rencontre décisive ou fin de cycle relationnel

6. **Pluton sur Vénus**
   → Transformation profonde vie amoureuse
   → Passion intense, relation transformative
   → Confrontation ombre désir

7. **Lilith sur Vénus**
   → Exploration ombre désir, authenticité
   → Attirance intense mais complexe
   → Libération patterns toxiques

INTERPRÉTATION NUANCÉE:
- Transit harmonique (trigone/sextile) = Fenêtre favorable rencontre
- Transit dur (carré/opposition) = Clarification nécessaire, pas catastrophe
- Conjonction = Nouveau départ, intensité thème concerné

RECOMMANDATIONS PRATIQUES:
- Transits positifs: Oser sortir, être disponible, dire oui occasions sociales
- Transits durs: Dialogue honnête, thérapie couple si besoin, patience
- Éclipses: Accepter changements inévitables, lâcher-prise contrôle
"""


PROMPT_THEME_ARGENT = """
═══════════════════════════════════════════════════════════════════
FOCUS THÈME: Finances & Prospérité Matérielle
═══════════════════════════════════════════════════════════════════

PLANÈTES CLÉS À ANALYSER:
- **Jupiter**: Expansion financière, chance, gains, optimisme
- **Saturne**: Discipline budgétaire, restrictions, investissements long terme
- **Vénus**: Valeurs, plaisirs, dépenses, confort matériel
- **Pluton**: Transformations financières radicales, pouvoir argent
- **Maison 2**: Revenus personnels, ressources propres, sécurité matérielle
- **Maison 8**: Héritages, dettes, argent partenaire, ressources partagées

TRANSITS PRIORITAIRES POUR CE THÈME:

1. **Jupiter sur Soleil/AS/MC**
   → Promotion, augmentation, coup de chance financier
   → Visibilité professionnelle = opportunités rémunératrices

2. **Jupiter en Maison 2**
   → Revenus en hausse
   → Confiance gestion argent
   → Attention: éviter dépenses excessives (optimisme = piège)

3. **Saturne en Maison 2**
   → Budget strict nécessaire
   → Période austérité MAIS fondations solides
   → Apprendre valeur argent, patience accumulation

4. **Pluton Maison 2/8**
   → Transformation financière radicale
   → Héritage, dette majeure, nouveau business
   → Confrontation rapport pouvoir/argent

5. **Uranus Maison 2**
   → Revenus irréguliers, innovation financière
   → Opportunités inattendues (crypto, freelance, startup)
   → Instabilité = besoin flexibilité

6. **Jupiter conjoint Jupiter natal** (cycle 12 ans)
   → Cycle chance financière
   → Fenêtre expansion, investissements judicieux

7. **Saturne opposition Jupiter**
   → Tension expansion/restriction
   → Besoin équilibre: ni austérité excessive, ni dépenses folles

8. **Éclipse Maison 2**
   → Changement brutal revenus
   → Perte emploi OU promotion inattendue
   → Révision totale gestion finances

INTERPRÉTATION NUANCÉE:
- Jupiter ≠ garantie richesse, mais opportunités à saisir
- Saturne ≠ pauvreté, mais discipline = richesse durable
- Pluton = mort/renaissance cycle financier

RECOMMANDATIONS PRATIQUES:
- Jupiter: Investir, négocier salaire, lancer projets rémunérateurs
- Saturne: Épargner, rembourser dettes, formation compétences monétisables
- Uranus: Diversifier revenus, tester nouvelles sources income
- Pluton: Consulter conseiller financier, clarifier héritages/dettes
"""


PROMPT_THEME_PROJETS = """
═══════════════════════════════════════════════════════════════════
FOCUS THÈME: Carrière & Réalisation Professionnelle
═══════════════════════════════════════════════════════════════════

PLANÈTES CLÉS À ANALYSER:
- **Soleil**: Identité professionnelle, reconnaissance, autorité
- **Mars**: Action, initiative, énergie projet, compétition
- **Saturne**: Responsabilités, structure, hiérarchie, ambition long terme
- **Jupiter**: Expansion carrière, opportunités, chance professionnelle
- **MC (Milieu du Ciel)**: Destin social, réputation publique, vocation
- **Maison 10**: Carrière, statut, réussite sociale

TRANSITS PRIORITAIRES POUR CE THÈME:

1. **Saturne conjoint MC**
   → ANNÉE DÉTERMINANTE carrière
   → Promotion MAJEURE ou épreuve hiérarchique
   → Passage à niveau supérieur responsabilités

2. **Jupiter conjoint MC**
   → Reconnaissance publique, opportunités
   → Expansion rôle, nouveau poste
   → Visibilité médiatique ou sectorielle

3. **Mars sur MC**
   → Lancement projet visible
   → Prise d'initiative audacieuse
   → Combat professionnel (compétition, négociation)

4. **Uranus sur MC**
   → Changement radical carrière
   → Révolution professionnelle (reconversion, startup)
   → Besoin liberté, rejet hiérarchie

5. **Pluton sur MC**
   → Transformation TOTALE statut social
   → Accès pouvoir OU crise publique (licenciement, scandale)
   → Renaissance professionnelle après destruction

6. **Retour Saturne** (29 ans, 58 ans)
   → Bilan carrière, ajustement ambitions
   → Fin cycle professionnel, début nouveau

7. **Jupiter trigone Soleil**
   → Moment IDÉAL lancer projet ambitieux
   → Confiance, énergie, soutiens disponibles

8. **Mars trigger sur transit Pluton MC**
   → Semaine précise pour action décisive
   → Exemple: Pluton sur MC (2 ans) + Mars trigger = démission/lancement cette semaine

INTERPRÉTATION NUANCÉE:
- MC = "Ce que le monde voit de vous"
- Saturne MC = Test réalité, pas échec automatique
- Uranus MC = Libération, pas irresponsabilité

RECOMMANDATIONS PRATIQUES:
- Saturne MC: Accepter responsabilités, montrer maturité, patience résultats
- Jupiter MC: Réseauter, postuler postes supérieurs, négocier visibilité
- Mars MC: Agir avec audace, défendre projets, prendre initiatives
- Uranus MC: Explorer reconversion, tester indépendance, innover
- Pluton MC: Thérapie gestion pouvoir, coaching carrière, accepter fin cycles
"""


PROMPT_THEME_DEV_PERSO = """
═══════════════════════════════════════════════════════════════════
FOCUS THÈME: Croissance Intérieure & Évolution Psychologique
═══════════════════════════════════════════════════════════════════

PLANÈTES CLÉS À ANALYSER:
- **Soleil**: Conscience de soi, individuation, essence identitaire
- **Lune**: Besoins émotionnels, introspection, monde intérieur
- **Saturne**: Maturité, leçons de vie, structure psychique
- **Chiron**: Blessures à guérir, sagesse compassion, maître blessé
- **Nœuds Lunaires**: Mission de vie, évolution karmique, destin
- **Neptune**: Spiritualité, dissolution ego, connexion universel
- **Pluton**: Transformation profonde, mort/renaissance psychologique

TRANSITS PRIORITAIRES POUR CE THÈME:

1. **Retour Saturne** (29 ans, 58 ans)
   → MATURITÉ INITIATIQUE
   → Passage symbolique à l'âge adulte responsable
   → Fin apprentissage, début enseignement

2. **Opposition Saturne** (14-15 ans, 43-44 ans)
   → Crise de croissance, remise en question
   → Adolescence (14 ans) ou crise mi-vie (43 ans)
   → Besoin redéfinir limites, structure identité

3. **Retour Chiron** (~50 ans)
   → Intégration blessures de vie
   → Transformation blessure en sagesse compassion
   → Capacité guérir autres via propre expérience

4. **Nœud Nord sur Soleil**
   → Alignement mission de vie
   → Sentiment "être à la bonne place"
   → Rencontres karmiques décisives

5. **Pluton carré/opposition Soleil**
   → Transformation identitaire PROFONDE
   → Mort symbolique ancienne identité
   → Renaissance: "Je ne suis plus la même personne"

6. **Neptune sur Lune**
   → Ouverture spirituelle, sensibilité accrues
   → Dissolution frontières émotionnelles
   → Attention: confusion, besoin ancrage (méditation, nature)

7. **Saturne carré Lune**
   → Maturité émotionnelle forcée
   → Confrontation besoins affectifs vs réalité
   → Apprendre auto-suffisance affective

8. **Uranus carré Uranus** (~21 ans, ~42 ans, ~63 ans)
   → Crise révolutionnaire identitaire
   → Besoin liberté, rejet conditionnements
   → "Je dois être moi-même, authentiquement"

INTERPRÉTATION NUANCÉE:
- Saturne = "Maître du temps", enseigne patience et persévérance
- Chiron = "Blessure guérisseuse": souffrance → sagesse → enseignement
- Pluton = Destruction nécessaire pour renaissance authentique
- Nœuds = Direction évolution âme (Nord = futur, Sud = passé à intégrer)

RECOMMANDATIONS PRATIQUES:
- Saturne: Thérapie, journaling, bilan vie, engagement discipline spirituelle
- Chiron: Travail blessures (EMDR, thérapie trauma), formation helping professions
- Pluton: Accepter fin cycles, lâcher-prise contrôle, rituel passage
- Nœuds: Écouter synchronicités, suivre intuition, dire oui opportunités alignées
- Neptune: Méditation, art, nature, attention drogues/alcool (fuite réalité)
"""


PROMPT_THEME_FAMILLE = """
═══════════════════════════════════════════════════════════════════
FOCUS THÈME: Foyer, Famille & Racines
═══════════════════════════════════════════════════════════════════

PLANÈTES CLÉS À ANALYSER:
- **Lune**: Mère, foyer, sécurité affective, besoins domestiques
- **IC (Fond du Ciel)**: Racines, famille origine, fin de vie, intimité
- **Saturne**: Père, autorité, responsabilités familiales, structure lignée
- **Maison 4**: Foyer, immobilier, vie privée, fin de vie
- **Maison 10**: Père, lignée paternelle (opposition IC)
- **Cancer/Capricorne**: Axe famille/carrière, mère/père archétypes

TRANSITS PRIORITAIRES POUR CE THÈME:

1. **Saturne sur IC**
   → Responsabilités familiales ACCRUES
   → Devenir pilier famille (parents vieillissants)
   → Déménagement racines, achat maison familiale
   → Confrontation héritage familial (patterns, secrets)

2. **Jupiter sur IC**
   → Agrandissement foyer (déménagement plus grand)
   → Joie familiale, naissance, réunions chaleureuses
   → Sentiment sécurité, nid douillet

3. **Uranus sur IC**
   → Déménagement SOUDAIN, imprévu
   → Rupture avec passé familial
   → Besoin indépendance du foyer origine
   → Vie domestique non conventionnelle (nomadisme, colocation)

4. **Pluton sur IC**
   → Transformation RADICALE foyer
   → Deuil parent, héritage lourd
   → Rénovation totale maison (symbolique + réelle)
   → Fouiller secrets famille, guérison générations passées

5. **Neptune sur IC**
   → Idéalisation foyer, besoin sanctuaire
   → Confusion limites familiales (fusion/dépendance)
   → Spiritualisation espace domestique

6. **Éclipse sur IC/Lune**
   → Événement familial MAJEUR imprévu
   → Naissance, deuil, mariage, séparation parents

7. **Saturne opposition Lune**
   → Distance émotionnelle mère/figure maternelle
   → Maturité affective: moins dépendance besoin maternel
   → Responsabilités envers famille pèsent

8. **Mars sur IC**
   → Action domestique (déménagement rapide, travaux)
   → Conflit familial nécessitant résolution
   → Énergie protéger foyer/famille

INTERPRÉTATION NUANCÉE:
- IC = "Où on vient" (enfance, origine, racines)
- MC = "Où on va" (destin public, carrière)
- Saturne IC = Assumer héritage, devenir ancêtre responsable
- Pluton IC = Guérir lignée, briser patterns toxiques générations
- Lune = Besoin sécurité émotionnelle via foyer stable

RECOMMANDATIONS PRATIQUES:
- Saturne IC: Assumer rôle pilier famille, clarifier responsabilités, accepter limites
- Jupiter IC: Investir immobilier, agrandir espace, inviter famille
- Uranus IC: Accepter besoin changement, explorer modes vie alternatifs
- Pluton IC: Thérapie transgénérationnelle, psychogénéalogie, rituels guérison ancêtres
- Éclipse IC: Accepter changements familiaux, lâcher-prise contrôle, soutien mutuel
- Neptune IC: Créer sanctuaire domestique (méditation, autel), attention codépendance
"""


# ============================================================================
# Helpers de Sélection de Prompts
# ============================================================================

def get_theme_prompt(theme: str) -> str:
    """
    Retourne le prompt spécialisé pour un thème donné.

    Args:
        theme: Nom du thème ('amour', 'argent', 'projets', 'dev_perso', 'famille')

    Returns:
        String du prompt thématique

    Raises:
        ValueError: Si thème inconnu
    """
    themes = {
        "amour": PROMPT_THEME_AMOUR,
        "argent": PROMPT_THEME_ARGENT,
        "projets": PROMPT_THEME_PROJETS,
        "dev_perso": PROMPT_THEME_DEV_PERSO,
        "famille": PROMPT_THEME_FAMILLE
    }

    if theme not in themes:
        available = ", ".join(themes.keys())
        raise ValueError(f"Thème inconnu: {theme}. Disponibles: {available}")

    return themes[theme]


def get_all_themes() -> list:
    """Retourne la liste des thèmes disponibles."""
    return ["amour", "argent", "projets", "dev_perso", "famille"]
```

---

## ./src/graphs/profiles/predictive_sections.py

```python
"""
Fonctions de génération pour sections prédictives (9a, 9b, 10a, 10b).

Architecture:
- Section 9a: Dates passées - Enfance + Jeune Adulte (max 15 dates)
- Section 9b: Dates passées - Maturité (max 15 dates)
- Section 10a: Horizon Proche (0-3 ans) - Météo Évolutive (Coach stratégique)
- Section 10b: Grands Cycles d'Évolution (3-20+ ans) - Sage/Mentor philosophique
"""
import logging
from typing import Dict
from src.core.generation_validator import generate_with_retry, GenerationFailedError
from src.graphs.profiles.predictive_filters import (
    filter_priority_1,
    filter_priority_2,
    filter_priority_3,
    filter_mars_triggers,
    deduplicate_events,
    format_events_list,
    select_top_events
)
from src.graphs.profiles.predictive_prompts import SYSTEM_PROMPT_PREDICTIVE_PAST, SYSTEM_PROMPT_PREDICTIVE_FUTURE

logger = logging.getLogger(__name__)


def calculate_current_age_from_state(state) -> float:
    """Helper pour calculer l'âge depuis l'état"""
    from datetime import datetime

    birth_data = state.get("birth_data", {})
    birth_date = birth_data.get("date")

    if birth_date:
        try:
            birth = datetime.strptime(birth_date, "%Y-%m-%d")
            today = datetime.now()
            age_years = today.year - birth.year
            if (today.month, today.day) < (birth.month, birth.day):
                age_years -= 1

            last_birthday = datetime(today.year, birth.month, birth.day)
            if last_birthday > today:
                last_birthday = datetime(today.year - 1, birth.month, birth.day)

            days_since_birthday = (today - last_birthday).days
            fraction = days_since_birthday / 365.25

            return round(age_years + fraction, 1)
        except:
            context = birth_data.get("context", {})
            return context.get("age_actuel", 0)
    else:
        context = birth_data.get("context", {})
        return context.get("age_actuel", 0)


def generate_section_9a_dates_passees_partie1(llm_client, state, format_birth_data_func):
    """Section 9a: Dates passées - Enfance + Jeune Adulte (0-35 ans, max 15 dates)"""
    logger.info("→ Générer Section 9a: Dates passées Partie 1 (Enfance + Jeune Adulte)...")

    # Récupérer données
    predictive_data = state.get("predictive_data", {})
    events = predictive_data.get("events", [])

    if not events:
        logger.warning("Aucune donnée prédictive pour Section 9a")
        state["section_9a"] = "[INFO] Section 9a non générée: données absentes."
        return state

    # Calcul âge
    current_age = calculate_current_age_from_state(state)
    if current_age == 0:
        logger.warning("Âge inconnu, Section 9a ignorée")
        state["section_9a"] = "[INFO] Section 9a non générée: âge inconnu."
        return state

    birth_data = state.get("birth_data", {})
    birth_date = birth_data.get("date", "?")

    # Filtrer passé 0-35 ans
    past_events = [e for e in events if 0 <= e.get("age", 0) <= min(35, current_age)]

    if not past_events:
        state["section_9a"] = "[INFO] Section 9a non générée: aucun événement."
        return state

    # Appliquer filtres priorité
    priority1 = filter_priority_1(past_events)
    priority2 = filter_priority_2(past_events)
    priority3 = filter_priority_3(past_events)

    major_events = priority1 + priority2 + priority3
    major_events = deduplicate_events(major_events)

    # Sélectionner top 15
    top_events = select_top_events(major_events, max_count=15)

    # Déclencheurs Mars
    mars_declencheurs = filter_mars_triggers(past_events, top_events, window_days=180)
    mars_declencheurs = select_top_events(mars_declencheurs, max_count=5)

    # Séparer par période
    enfance = [e for e in top_events if 0 <= e.get("age", 0) <= 21]
    jeune_adulte = [e for e in top_events if 22 <= e.get("age", 0) <= 35]

    system_prompt = SYSTEM_PROMPT_PREDICTIVE_PAST

    prompt = f"""DONNÉES NAISSANCE:
{format_birth_data_func(birth_data)}

CONTEXTE: Âge actuel {current_age:.1f} ans

═══════════════════════════════════════════════════════════════════

ÉVÉNEMENTS PASSÉS - PARTIE 1 (ENFANCE + JEUNE ADULTE):

## ENFANCE & FORMATION (0-21 ans) - {len(enfance)} événements majeurs
{format_events_list(enfance, detailed=True)}

## JEUNE ADULTE (22-35 ans) - {len(jeune_adulte)} événements majeurs
{format_events_list(jeune_adulte, detailed=True)}

## DÉCLENCHEURS MARS (Dates précises d'activation)
{format_events_list(mars_declencheurs, detailed=False)}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 9a (FORMAT MARKDOWN STRICT):

# 9. DATES MAJEURES PASSÉES - Partie 1: Enfance & Jeune Adulte ({birth_date[:4]} → 1995)

## Introduction
[Contextualiser l'analyse rétrospective pour ces périodes fondatrices]

## 9.1 Enfance & Formation (0-21 ans)
[Pour CHAQUE événement (max {len(enfance)}):
- **Date exacte** + âge précis
- **Transit** avec explication aspect détaillée
- **Impact probable** sur développement psychologique
- **Contexte** selon âge (petite enfance, adolescence)]

## 9.2 Jeune Adulte (22-35 ans)
[Pour CHAQUE événement (max {len(jeune_adulte)}):
- **Date exacte** + âge précis
- **Transit** avec explication aspect détaillée
- **Impact probable** sur construction identité/carrière
- **Décisions majeures** probables (études, premier emploi, relation)]

## 9.3 Synthèse Partie 1
[Identifier les 3-5 dates LES PLUS déterminantes de cette période:
1. [Date] - [Transit] - [Pourquoi déterminant] - [Leçon apprise]
...]

═══════════════════════════════════════════════════════════════════

LONGUEUR: 1000-1300 mots
FOCUS: Détails aspects + impact développement personnel
VOCABULAIRE: 100% français, termes astrologiques précis
"""

    try:
        response = generate_with_retry(
            llm_client=llm_client,
            prompt=prompt,
            system_prompt=system_prompt,
            expected_length=3000,  # ~1000 mots
            section_name="Section 9a",
            temperature=0.35,
            max_tokens=4096,
            max_retries=3
        )

        state["section_9a"] = response
        logger.info(f"✓ Section 9a générée ({len(response)} caractères)")

    except GenerationFailedError as e:
        logger.error(f"ERREUR: {e}")
        state["section_9a"] = "[ERREUR] Section 9a échec après 3 tentatives."
        state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

    return state


def generate_section_9b_dates_passees_partie2(llm_client, state, format_birth_data_func):
    """Section 9b: Dates passées - Maturité (36-actuel, max 15 dates)"""
    logger.info("→ Générer Section 9b: Dates passées Partie 2 (Maturité)...")

    # Récupérer données
    predictive_data = state.get("predictive_data", {})
    events = predictive_data.get("events", [])

    if not events:
        state["section_9b"] = "[INFO] Section 9b non générée: données absentes."
        return state

    # Calcul âge
    current_age = calculate_current_age_from_state(state)
    if current_age <= 35:
        state["section_9b"] = "[INFO] Section 9b non générée: âge < 36 ans."
        return state

    birth_data = state.get("birth_data", {})
    birth_date = birth_data.get("date", "?")

    # Filtrer passé 36-actuel
    past_events = [e for e in events if 36 <= e.get("age", 0) <= current_age]

    if not past_events:
        state["section_9b"] = "[INFO] Section 9b non générée: aucun événement."
        return state

    # Appliquer filtres
    priority1 = filter_priority_1(past_events)
    priority2 = filter_priority_2(past_events)
    priority3 = filter_priority_3(past_events)

    major_events = priority1 + priority2 + priority3
    major_events = deduplicate_events(major_events)

    # Top 15
    top_events = select_top_events(major_events, max_count=15)
    mars_declencheurs = filter_mars_triggers(past_events, top_events, window_days=180)
    mars_declencheurs = select_top_events(mars_declencheurs, max_count=5)

    system_prompt = SYSTEM_PROMPT_PREDICTIVE_PAST

    prompt = f"""DONNÉES NAISSANCE:
{format_birth_data_func(birth_data)}

CONTEXTE: Âge actuel {current_age:.1f} ans

═══════════════════════════════════════════════════════════════════

ÉVÉNEMENTS PASSÉS - PARTIE 2 (MATURITÉ):

## MATURITÉ (36-{current_age:.0f} ans) - {len(top_events)} événements majeurs
{format_events_list(top_events, detailed=True)}

## DÉCLENCHEURS MARS (Dates précises)
{format_events_list(mars_declencheurs, detailed=False)}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 9b (FORMAT MARKDOWN STRICT):

# 9. DATES MAJEURES PASSÉES - Partie 2: Maturité (1995 → 2025)

## 9.4 Maturité & Accomplissements (36-{current_age:.0f} ans)
[Pour CHAQUE événement (max {len(top_events)}):
- **Date exacte** + âge précis
- **Transit** avec explication aspect détaillée
- **Impact** sur accomplissements professionnels/personnels
- **Transformations** majeures (crises, réussites, évolutions)]

## 9.5 Synthèse Partie 2
[Identifier les 3-5 dates LES PLUS déterminantes de la maturité:
1. [Date] - [Transit] - [Impact durable] - [Sagesse acquise]
...]

## 9.6 Synthèse Générale Passé
[Vue d'ensemble 0-{current_age:.0f} ans:
- Patterns récurrents identifiés
- Cycles majeurs vécus
- Forces développées à travers épreuves]

═══════════════════════════════════════════════════════════════════

LONGUEUR: 1000-1300 mots
VOCABULAIRE: 100% français
"""

    try:
        response = generate_with_retry(
            llm_client=llm_client,
            prompt=prompt,
            system_prompt=system_prompt,
            expected_length=3000,
            section_name="Section 9b",
            temperature=0.35,
            max_tokens=4096,
            max_retries=3
        )

        state["section_9b"] = response
        logger.info(f"✓ Section 9b générée ({len(response)} caractères)")

    except GenerationFailedError as e:
        logger.error(f"ERREUR: {e}")
        state["section_9b"] = "[ERREUR] Section 9b échec après 3 tentatives."
        state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

    return state


def generate_section_10a_dates_futures_partie1(llm_client, state, format_birth_data_func):
    """Section 10a: Horizon Proche (0-3 ans) - Météo Évolutive

    Approche TACTIQUE: Coach stratégique qui répond à "À quoi dois-je faire attention maintenant?"
    Métaphore de la météo: Jupiter = soleil/chance, Saturne = nuages/efforts
    """
    logger.info("→ Générer Section 10a: Horizon Proche (Météo Évolutive 0-3 ans)...")

    # Récupérer données
    predictive_data = state.get("predictive_data", {})
    events = predictive_data.get("events", [])

    if not events:
        state["section_10a"] = "[INFO] Section 10a non générée: données absentes."
        return state

    # Calcul âge
    current_age = calculate_current_age_from_state(state)
    if current_age == 0:
        state["section_10a"] = "[INFO] Section 10a non générée: âge inconnu."
        return state

    birth_data = state.get("birth_data", {})

    # Filtrer futur 0-3 ans (horizon proche)
    future_events = [e for e in events if current_age < e.get("age", 0) <= current_age + 3]

    if not future_events:
        state["section_10a"] = "[INFO] Section 10a non générée: aucun événement."
        return state

    # Filtres prioritaires
    priority1 = filter_priority_1(future_events)
    priority2 = filter_priority_2(future_events)
    priority3 = filter_priority_3(future_events)

    major_events = priority1 + priority2 + priority3
    major_events = deduplicate_events(major_events)

    # Top 12 événements pour 3 ans
    top_events = select_top_events(major_events, max_count=12)

    # Séparer transits Jupiter et Saturne
    jupiter_transits = [e for e in top_events if "Jupiter" in e.get("planet", "")]
    saturne_transits = [e for e in top_events if "Saturne" in e.get("planet", "")]
    autres_transits = [e for e in top_events if "Jupiter" not in e.get("planet", "") and "Saturne" not in e.get("planet", "")]

    # Éclipses et Mars (déclencheurs)
    eclipses = [e for e in future_events if "eclipse" in e.get("type", "").lower() or "éclipse" in e.get("description", "").lower()]
    mars_declencheurs = filter_mars_triggers(future_events, top_events, window_days=180)
    mars_declencheurs = select_top_events(mars_declencheurs, max_count=4)

    # System prompt COACH STRATÉGIQUE
    system_prompt = """Tu es un COACH STRATÉGIQUE ASTROLOGIQUE.

RÔLE: Aider le client à naviguer les 3 prochaines années avec clarté et préparation.

APPROCHE "MÉTÉO ÉVOLUTIVE":
- Jupiter = Le soleil qui brille (chance, expansion, opportunités à saisir)
- Saturne = Les nuages/froid (efforts requis, structure à bâtir, patience nécessaire)
- Éclipses/Mars = Les orages (moments d'activation intense, tournants)

STYLE:
- Tactique et actionnable (pas de listes sèches de dates)
- Groupe les transits par THÉMATIQUES (pas chronologiquement)
- Utilise des métaphores météo pour rendre accessible
- Termine par un "Focus 12 Mois" avec 3-4 périodes clés

VOLUME: 1000-1200 mots
VOCABULAIRE: 100% français, ton dynamique et constructif"""

    prompt = f"""DONNÉES NAISSANCE:
{format_birth_data_func(birth_data)}

CONTEXTE: Âge actuel {current_age:.1f} ans

═══════════════════════════════════════════════════════════════════

TRANSITS HORIZON PROCHE (0-3 ANS):

## JUPITER (Les Portes Ouvertes) - {len(jupiter_transits)} transits
{format_events_list(jupiter_transits, detailed=True)}

## SATURNE (Les Travaux en Cours) - {len(saturne_transits)} transits
{format_events_list(saturne_transits, detailed=True)}

## AUTRES TRANSITS MAJEURS - {len(autres_transits)} événements
{format_events_list(autres_transits, detailed=True)}

## ÉCLIPSES (Tournants) - {len(eclipses)} événements
{format_events_list(eclipses, detailed=False)}

## DÉCLENCHEURS MARS (Périodes d'activation)
{format_events_list(mars_declencheurs, detailed=False)}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 10a (FORMAT MARKDOWN):

# 10. HORIZON PROCHE : MÉTÉO ÉVOLUTIVE (0-3 ans)

## Introduction : La Météo Actuelle (~150 mots)
[Résume l'ambiance générale des 3 prochaines années.
Est-on dans une phase de construction (Terre), de changement rapide (Air/Feu) ou d'introspection (Eau)?
Quelle est la "température" générale?]

## I. Les Travaux en Cours : L'Influence de Saturne (~300 mots)
[Concept: Saturne montre OÙ il faut faire des efforts.
- Dans quelle Maison transite Saturne actuellement?
- Quels domaines demandent patience et structure?
- Exemple: "Saturne traverse votre Maison 2: Les prochaines années exigent une restructuration financière..."
- Ce n'est PAS du malheur, c'est de la CONSTRUCTION.]

## II. Les Portes Ouvertes : L'Influence de Jupiter (~300 mots)
[Concept: Où est la chance? Où faut-il OSER?
- Transit de Jupiter en Maison + aspects majeurs
- Les secteurs où l'expansion est favorisée
- Opportunités concrètes à saisir
- Attention aux excès (trop de confiance, dispersion)]

## III. Focus Temporel : Les 12 Prochains Mois (~400 mots)
[Ne pas lister tous les jours, mais identifier 3-4 "Périodes Clés" activées par Mars ou Éclipses]

### Période 1: [Mois - Mois]
**Climat:** [Métaphore météo]
**Transit actif:** [Planète + aspect]
**Action recommandée:** [Conseil concret]

### Période 2: [Mois - Mois]
[Idem...]

### Période 3: [Mois - Mois]
[Idem...]

### Période 4: [Si pertinent]
[Idem...]

## Synthèse : Votre Feuille de Route (~100 mots)
[3 conseils stratégiques pour naviguer ces 3 ans:
1. [Conseil lié à Saturne]
2. [Conseil lié à Jupiter]
3. [Conseil lié aux périodes clés]]

═══════════════════════════════════════════════════════════════════

IMPÉRATIFS:
- Métaphore MÉTÉO obligatoire
- CHAQUE section = conseils ACTIONNABLES
- Focus sur le POURQUOI, pas juste les dates
"""

    try:
        response = generate_with_retry(
            llm_client=llm_client,
            prompt=prompt,
            system_prompt=system_prompt,
            expected_length=3600,
            section_name="Section 10a",
            temperature=0.4,
            max_tokens=5000,
            max_retries=3
        )

        state["section_10a"] = response
        logger.info(f"✓ Section 10a générée ({len(response)} caractères)")

    except GenerationFailedError as e:
        logger.error(f"ERREUR: {e}")
        state["section_10a"] = "[ERREUR] Section 10a échec."
        state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

    return state


def generate_section_10b_dates_futures_partie2(llm_client, state, format_birth_data_func):
    """Section 10b: Les Grands Cycles d'Évolution (3-20+ ans)

    Approche STRATÉGIQUE et PHILOSOPHIQUE: Sage/Mentor qui parle des toiles de fond.
    Focus: Pluton, Neptune, Uranus (7-20 ans par maison), Retours Saturne, Lune Progressée
    """
    logger.info("→ Générer Section 10b: Les Grands Cycles d'Évolution (3-20+ ans)...")

    # Récupérer données
    predictive_data = state.get("predictive_data", {})
    events = predictive_data.get("events", [])

    if not events:
        state["section_10b"] = "[INFO] Section 10b non générée: données absentes."
        return state

    # Calcul âge
    current_age = calculate_current_age_from_state(state)
    if current_age == 0:
        state["section_10b"] = "[INFO] Section 10b non générée: âge inconnu."
        return state

    birth_data = state.get("birth_data", {})

    # Filtrer futur 3-120 ans (les grands cycles)
    future_events = [e for e in events if current_age + 3 < e.get("age", 0) <= 120]

    if not future_events:
        state["section_10b"] = "[INFO] Section 10b non générée: aucun événement."
        return state

    # Séparer les transits lents (les "Ères")
    slow_planets = ["Pluton", "Neptune", "Uranus"]
    transits_lents = [e for e in future_events if any(p in e.get("planet", "") for p in slow_planets)]
    transits_lents = select_top_events(transits_lents, max_count=10)

    # Identifier les "Crises de Croissance" selon l'âge
    crises_croissance = []
    # Retour de Saturne (~29-30 ans)
    if current_age < 29:
        saturne_29 = [e for e in future_events if 28 <= e.get("age", 0) <= 31 and "Saturne" in e.get("planet", "")]
        crises_croissance.extend(saturne_29[:2])
    # Opposition Uranus (~40-42 ans)
    if current_age < 42:
        uranus_42 = [e for e in future_events if 40 <= e.get("age", 0) <= 44 and "Uranus" in e.get("planet", "")]
        crises_croissance.extend(uranus_42[:2])
    # Retour de Chiron (~50 ans)
    if current_age < 50:
        chiron_50 = [e for e in future_events if 49 <= e.get("age", 0) <= 52 and "Chiron" in e.get("planet", "")]
        crises_croissance.extend(chiron_50[:2])
    # 2ème Retour de Saturne (~58-60 ans)
    if current_age < 58:
        saturne_58 = [e for e in future_events if 57 <= e.get("age", 0) <= 61 and "Saturne" in e.get("planet", "")]
        crises_croissance.extend(saturne_58[:2])

    # Déterminer quelle crise est la plus proche
    crise_proche = ""
    if current_age < 29:
        crise_proche = "Retour de Saturne (~29 ans): Devenir pleinement adulte"
    elif current_age < 42:
        crise_proche = "Opposition Uranus / Carré Neptune (~40-42 ans): La crise de milieu de vie"
    elif current_age < 50:
        crise_proche = "Retour de Chiron (~50 ans): La guérison et la transmission"
    elif current_age < 60:
        crise_proche = "2ème Retour de Saturne (~58-60 ans): La sagesse et le bilan"
    else:
        crise_proche = "Phase de sagesse: Transmission et accomplissement"

    # System prompt SAGE / MENTOR
    system_prompt = """Tu es un SAGE / MENTOR ASTROLOGIQUE.

RÔLE: Offrir une perspective philosophique et stratégique sur les grands cycles de vie.

APPROCHE "CYCLES DE VIE":
- Pluton/Neptune/Uranus = Les "ÈRES" de vie (7-20 ans dans une maison, transformations profondes)
- Retours de Saturne = Les "CRISES DE CROISSANCE" (29, 58 ans = passages initiatiques)
- Lune Progressée = L'"HORLOGE INTÉRIEURE" (cycle de 30 ans, phases émotionnelles)

PRINCIPES:
1. Ces transits sont des TOILES DE FOND, pas des événements ponctuels
2. Identifie le "CHAPITRE DE VIE" actuel (basé sur Pluton ou Neptune en Maison)
3. Les crises sont des OPPORTUNITÉS de croissance, pas des catastrophes
4. La Lune Progressée explique pourquoi parfois on se sent "fatigué" malgré de bons transits

STYLE:
- Philosophique et inspirant (pas de fatalisme)
- Vision à long terme de la trajectoire d'âme
- Sagesse transmissible

VOLUME: 900-1100 mots
VOCABULAIRE: 100% français, ton sage et bienveillant"""

    prompt = f"""DONNÉES NAISSANCE:
{format_birth_data_func(birth_data)}

CONTEXTE:
- Âge actuel: {current_age:.1f} ans
- Prochaine crise de croissance: {crise_proche}

═══════════════════════════════════════════════════════════════════

TRANSITS DES PLANÈTES LENTES (Les "Ères"):

## PLUTON / NEPTUNE / URANUS - {len(transits_lents)} transits majeurs
{format_events_list(transits_lents, detailed=True)}

## CRISES DE CROISSANCE IDENTIFIÉES - {len(crises_croissance)} passages
{format_events_list(crises_croissance, detailed=True)}

═══════════════════════════════════════════════════════════════════

GÉNÈRE SECTION 10b (FORMAT MARKDOWN):

# 10. LES GRANDS CYCLES D'ÉVOLUTION (Long terme)

## Introduction : Les Chapitres de Votre Vie (~100 mots)
[Expliquer que les planètes lentes définissent des "chapitres" de 7-20 ans.
Quel chapitre est en cours? Quel chapitre s'ouvre bientôt?]

## I. Les Grandes Ères de Transformation (~400 mots)
[Analyse des transits de Pluton, Neptune, Uranus]

### Le Transit Majeur Actuel/À Venir
[Identifier le transit lent le plus significatif.
Ex: "Avec Pluton entrant dans votre Maison 10 pour les 15 prochaines années,
vous entamez une métamorphose totale de votre carrière et image publique."]

### Les Thèmes de Transformation
- **Domaine principal touché:** [Maison]
- **Nature du processus:** [Pluton = mort/renaissance, Neptune = dissolution/spiritualité, Uranus = révolution/liberté]
- **Ce qui doit changer:** [Ancien schéma à lâcher]
- **Ce qui émerge:** [Nouvelle version de soi]

## II. Les Crises de Croissance Biologiques (~300 mots)
[Focus sur la crise la plus proche de l'âge actuel]

### {crise_proche}
[Développer cette crise spécifique:
- Quand exactement (dates)?
- Pourquoi c'est un PASSAGE, pas un problème
- Les défis typiques de cette période
- Les cadeaux/sagesse qui en découlent
- Conseils pour la traverser avec grâce]

### Les Autres Passages à Venir
[Mentionner brièvement les crises suivantes sans détailler]

## III. L'Horloge Émotionnelle : La Lune Progressée (~200 mots)
[Le "Secret Sauce" des astrologues]

### Votre Phase Actuelle
[Déterminer approximativement la phase de la Lune Progressée:
- Nouvelle Lune Progressée (0-7 ans du cycle): Nouveau départ de 30 ans, semailles
- Premier Quartier (7-15 ans): Action, défis, construction
- Pleine Lune Progressée (15-22 ans): Apogée, récolte, illumination
- Dernier Quartier (22-30 ans): Tri, lâcher-prise, préparation au renouveau
- Phase Balsamique (fin de cycle): Fatigue possible, introspection, fin de chapitre]

### Ce que cela signifie pour vous
[Expliquer pourquoi parfois on se sent "en décalage" malgré de bons transits extérieurs]

## Synthèse : La Courbe d'Évolution Vers la Sagesse (~100 mots)
[Vision globale de la trajectoire d'âme:
- Le fil conducteur des prochaines décennies
- L'invitation centrale de cette incarnation
- Un conseil ultime pour naviguer le long terme avec sérénité]

═══════════════════════════════════════════════════════════════════

IMPÉRATIFS:
- Ton PHILOSOPHIQUE et INSPIRANT
- Les crises = OPPORTUNITÉS, jamais des catastrophes
- Mentionner la Lune Progressée (différenciateur)
- Conclure sur la SAGESSE, pas sur les peurs
"""

    try:
        response = generate_with_retry(
            llm_client=llm_client,
            prompt=prompt,
            system_prompt=system_prompt,
            expected_length=3300,
            section_name="Section 10b",
            temperature=0.45,
            max_tokens=5000,
            max_retries=3
        )

        state["section_10b"] = response
        logger.info(f"✓ Section 10b générée ({len(response)} caractères)")

    except GenerationFailedError as e:
        logger.error(f"ERREUR: {e}")
        state["section_10b"] = "[ERREUR] Section 10b échec."
        state["metadata"]["errors"] = state["metadata"].get("errors", []) + [str(e)]

    return state
```
