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
        """Instruction de langue pour les prompts LLM (renforcée pour modèles non-français)

        Inclut des directives pour le protocole Harmony (GPT-OSS) afin de
        garantir que le canal 'final' soit en francais impeccable.
        """
        lang_map = {
            "fr": """[LANGUE OBLIGATOIRE: FRANCAIS]
Tu DOIS repondre UNIQUEMENT en francais.
INTERDIT: Tout mot anglais (pas de "chart", "ruler", "house" - utiliser "theme", "maitre", "maison")

# Format de Reponse (Protocole Harmony)
- Si tu utilises des canaux (analysis/final), le canal 'final' DOIT etre 100% en francais impeccable.
- Le canal 'analysis' peut contenir du raisonnement en anglais (calculs, logique).
- SEUL le contenu du canal 'final' sera visible par l'utilisateur.
- NE JAMAIS melanger anglais et francais dans le canal 'final'.

Si tu generes de l'anglais dans la reponse finale, ta reponse sera rejetee.""",
            "en": "Answer in English.",
            "es": "Responde en espanol.",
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
