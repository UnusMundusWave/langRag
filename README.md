# LangRag - Système RAG 100% Local

> **Système de Retrieval-Augmented Generation (RAG) entièrement local sur Windows 11**
> Optimisé pour GMKtec EVO X2 (Ryzen AI Max+ 395, 64-128GB RAM, GPU Radeon 8060S)

## 📋 Description

LangRag est un système RAG souverain qui s'exécute entièrement localement, sans aucune dépendance cloud. Il combine :

- **LM Studio** - Serveur d'inférence LLM local (API OpenAI-compatible)
- **LangChain 0.3.0** - Orchestration RAG
- **LangGraph 0.2.0** - Architecture agentique cyclique
- **Qdrant** - Base vectorielle haute performance (Docker, 100% offline)
- **multilingual-e5-large** - Embeddings sémantiques (1024 dim)

### Fonctionnalités

✅ **100% Local** - Aucune donnée vers le cloud, souveraineté totale
✅ **Multi-format** - PDF, TXT, Markdown
✅ **Profils Métiers** - Generic, Lawyer, Psychologist, Engineer, Journalist, Astrologer
✅ **Performance** - Exploitation RAM massive (64-128GB) pour retrieval <50ms
✅ **Extensible** - Architecture modulaire pour nouveaux profils

---

## 🚀 Installation Rapide

### Prérequis

1. **Windows 11** (GMKtec EVO X2)
2. **Python 3.11** installé à `C:\Users\flamingo\AppData\Local\Programs\Python\Python311\python.exe`
3. **Docker Desktop** (pour Qdrant)
   - Télécharger : https://www.docker.com/products/docker-desktop/
   - Lancer : `docker-compose up -d`
4. **LM Studio** installé et fonctionnel
   - Télécharger : https://lmstudio.ai/

### Étapes Installation

```batch
# 1. Cloner ou télécharger le projet
cd F:\AI-GPU-DEV\DEV\langRag

# 2. Installer dépendances Python (crée venv_rag automatiquement)
setup\install_dependencies.bat

# 3. Activer environnement virtuel
call venv_rag\Scripts\activate.bat

# 4. Générer données test (optionnel)
python setup\generate_test_data.py

# 5. Vérifier LM Studio
# - Lancer LM Studio
# - Charger un modèle (ex: llama-3.1-8b-instruct)
# - Activer serveur local (localhost:1234)
```

---

## 📚 Usage

### 1. Ingestion Documents

```batch
# Ingestion basique
python scripts\ingest_documents.py --input data\raw\demo --profile generic

# Avec reset collection (supprime données existantes)
python scripts\ingest_documents.py --input data\raw\demo --profile lawyer --reset

# Fichier unique
python scripts\ingest_documents.py --input data\raw\demo\document.pdf --profile engineer
```

**Arguments:**
- `--input` : Chemin répertoire ou fichier
- `--profile` : Profil métier (generic, lawyer, psychologist, engineer, journalist, astrologer)
- `--reset` : Reset collections Qdrant avant ingestion
- `--batch-size` : Taille batches (défaut: 100)

### 2. Query RAG Interactif

```batch
# Mode interactif
python scripts\query_rag.py --profile generic

# Question unique
python scripts\query_rag.py --profile lawyer --question "Quelle est la jurisprudence sur les contrats ?"
```

**Arguments:**
- `--profile` : Profil métier
- `--question` : Question unique (mode non-interactif)

### 3. Lancement Rapide

```batch
# Lancer query RAG directement
run_demo.bat
```

---

## 🏗️ Architecture

```
LangRag/
├── setup/
│   ├── requirements.txt              # Dépendances Python
│   ├── install_dependencies.bat      # Script installation Windows
│   └── generate_test_data.py         # Génération données test
│
├── config/
│   └── config.py                     # Configuration centralisée (Pydantic)
│
├── src/
│   ├── core/
│   │   ├── embedding_manager.py      # nomic-embed + cache LRU
│   │   ├── vectorstore_manager_qdrant.py # Qdrant persistence
│   │   └── llm_client.py             # Client LM Studio API
│   │
│   ├── ingestion/
│   │   ├── document_loader.py        # Multi-format (PDF/TXT/MD)
│   │   ├── text_splitter.py          # RecursiveCharacterTextSplitter
│   │   └── indexer.py                # Pipeline ETL complet
│   │
│   └── graphs/
│       └── simple_rag_graph.py       # Graphe Retrieve→Generate
│
├── data/
│   ├── raw/demo/                     # Documents test
│   ├── vectorstore/qdrant_storage/        # Volume Docker Qdrant
│   └── model_cache/                  # Cache nomic-embed
│
└── scripts/
    ├── ingest_documents.py           # CLI ingestion
    └── query_rag.py                  # CLI query interactif
```

### Flux de Données

```
Documents (PDF/TXT/MD)
    ↓ [DocumentLoader]
Pages LangChain
    ↓ [TextSplitter - chunk_size=1000, overlap=200]
Chunks
    ↓ [EmbeddingManager - nomic-embed-text-v1.5]
Embeddings (768 dim)
    ↓ [VectorStoreManager]
Qdrant (persistence Docker)
    ↓
    ↓ [Query utilisateur]
    ↓ [Retrieval - similarité cosine, top-5]
    ↓
Documents pertinents + Query
    ↓ [LangGraph - Retrieve→Generate]
    ↓ [LMStudioClient - localhost:1234]
    ↓
Réponse générée
```

---

## ⚙️ Configuration

Le fichier `config/config.py` centralise tous les paramètres :

```python
# LM Studio
LM_STUDIO_API_URL = "http://localhost:1234/v1"
LM_STUDIO_MODEL = "llama-3.1-8b-instruct"  # À adapter selon modèle chargé

# Embeddings
EMBEDDING_MODEL = "nomic-ai/nomic-embed-text-v1.5"
EMBEDDING_DEVICE = "cpu"  # GPU réservé à LM Studio

# Qdrant
# Backend Qdrant uniquement
QDRANT_URL = "http://localhost:6333"

# Chunking
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retrieval
TOP_K_RETRIEVAL = 5

# Génération
GENERATION_TEMPERATURE = 0.7
GENERATION_MAX_TOKENS = 1024
```

Créer `.env` pour override (optionnel) :
```bash
LM_STUDIO_MODEL=qwen-2.5-coder-32b
GENERATION_TEMPERATURE=0.3
```

---

## 🧪 Tests

```batch
# Tester embedding_manager
python -m src.core.embedding_manager

# Tester vectorstore_manager
python -m src.core.vectorstore_manager

# Tester llm_client
python -m src.core.llm_client

# Tester simple_rag_graph
python -m src.graphs.simple_rag_graph
```

---

## 🐛 Troubleshooting

### Erreur : Qdrant Docker issues

**Symptôme:** `error: Microsoft Visual C++ 14.0 or greater is required`

**Solutions:**
1. Installer Visual Studio Build Tools 2022 (Desktop C++ workload)
2. Utiliser Python 3.11 (pas 3.12/3.13)
3. Tester wheels précompilés : `docker-compose up -d`

### Erreur : LM Studio inaccessible

**Symptôme:** `RuntimeError: LM Studio inaccessible`

**Checklist:**
- LM Studio lancé avec modèle chargé
- Serveur local activé (onglet "Local Server" → Start Server)
- Port 1234 disponible
- Test : `curl http://localhost:1234/v1/models`

### Erreur : Collection vide

**Symptôme:** `⚠️ Collection vide !`

**Solution:** Ingérer d'abord des documents
```batch
python scripts\ingest_documents.py --input data\raw\demo --profile generic
```

### Erreur : Encodage fichiers

**Symptôme:** `UnicodeDecodeError`

**Solution:** Les loaders utilisent `encoding="utf-8"` explicite. Vérifier que vos fichiers sont bien en UTF-8.

---

## 📊 Performance

### Configuration Testée

- **Matériel:** GMKtec EVO X2 (Ryzen AI Max+ 395, 64GB RAM, Radeon 8060S)
- **OS:** Windows 11
- **Modèle LLM:** llama-3.1-8b-instruct (Q4_K_M, ~4.5GB)
- **Collection:** 100 chunks (~100,000 caractères)

### Résultats

- **Ingestion:** 20 pages → 100 chunks en ~1 min
- **Retrieval:** <50ms (index HNSW in-memory)
- **Génération:** ~3-5s pour 500 tokens (GPU offload)
- **Mémoire:**
  - nomic-embed : ~500MB RAM
  - Qdrant index : ~50MB RAM (pour 100 chunks)
  - LM Studio : ~8GB RAM (modèle 8B)

### Optimisations

- **Cache embeddings:** LRU 1000 queries (~6MB RAM)
- **Batch ingestion:** Batches de 100 chunks
- **In-memory index:** Qdrant HNSW chargé en RAM
- **GPU offload:** LM Studio gère automatiquement

---

## 🔮 Roadmap

### ✅ Phase 1: Démo Fonctionnelle (v0.1) - **CURRENT**
- Structure projet complète
- Pipeline ingestion (PDF/TXT/MD → Qdrant)
- Graphe SimpleRagGraph (Retrieve→Generate)
- CLI ingestion + query
- Documentation

### 🔲 Phase 2: Optimisation (v0.2)
- Re-ranking documents (CrossEncoder)
- Streaming réponses LM Studio
- Logging JSON structuré
- Monitoring performance
- Benchmark suite

### 🔲 Phase 3: Profils Spécialisés (v0.3)
- Graphe Avocat (validate_legal → cite_articles)
- Graphe Psy (empathy_check → suggest_followup)
- Prompts système par profil
- Collections Qdrant séparées

### 🔲 Phase 4: Profils Avancés (v0.4)
- Graphe Ingénieur (extraction specs)
- Graphe Journaliste (fact-checking multi-sources)
- Graphe Astrologue (pyswisseph calculs)

### 🔲 Phase 5: Interface Utilisateur (v1.0)
- UI Gradio/Streamlit
- Sélection profil dynamique
- Upload documents via UI
- Export rapports PDF

---

## 📖 Références

### LangChain/LangGraph
- [LangChain Qdrant Integration](https://python.langchain.com/docs/integrations/vectorstores/qdrant/)
- [LangGraph Agentic RAG](https://docs.langchain.com/oss/python/langgraph/agentic-rag)

### Qdrant
- [Qdrant Documentation](https://qdrant.tech/documentation/)
- [Qdrant Docker Guide](https://qdrant.tech/documentation/troubleshooting)

### Embeddings
- [Nomic Embed v1.5 HuggingFace](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5)

### LM Studio
- [LM Studio Official](https://lmstudio.ai/)
- [LM Studio API Docs](https://lmstudio.ai/docs/api)

---

## 📄 Licence

MIT License - Voir fichier LICENSE

---

## 👤 Auteur

**LangRag v0.1.0**
Architecture pour GMKtec EVO X2 (Windows 11)
Stack: LangChain 0.3.0, LangGraph 0.2.0, Qdrant, nomic-embed-text-v1.5

---

## 🙏 Remerciements

- **LangChain** pour l'orchestration RAG
- **Nomic AI** pour nomic-embed-text-v1.5
- **Qdrant** pour la base vectorielle locale
- **LM Studio** pour le serveur d'inférence local
- **AMD** pour le Ryzen AI Max+ 395
