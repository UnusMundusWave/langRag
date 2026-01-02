# ARCHITECTURE COMPLÈTE - Système RAG Souverain Multi-Profils

**Projet:** langRag - Système RAG local avec LangGraph
**Version:** 4.0 (Architecture Hiérarchique + OptimizedRAG + Citations)
**Date:** 2025-12-31
**Hardware:** GMKtec EVO X2 (Ryzen AI Max+ 395, 64GB RAM, AMD Radeon 8060S)

---

## TABLE DES MATIÈRES

1. [Vue d'ensemble](#1-vue-densemble)
2. [Architecture Chat avec Calcul d'Intents](#2-architecture-chat-avec-calcul-dintents)
3. [Architecture Retrieval Hiérarchique](#3-architecture-retrieval-hiérarchique)
4. [Architecture Génération de Rapports](#4-architecture-génération-de-rapports)
5. [Architecture Ingestion](#5-architecture-ingestion)
6. [Architecture Citations](#6-architecture-citations)
7. [Composants Core](#7-composants-core)
8. [Améliorations Structurelles Proposées](#8-améliorations-structurelles-proposées)

---

## 1. VUE D'ENSEMBLE

### Architecture Globale

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                              INTERFACES UTILISATEUR                                  │
│  ┌────────────────────────────┐     ┌────────────────────────────────────────────┐  │
│  │   Gradio Web App (5 tabs)  │     │           CLI Scripts                      │  │
│  │   http://127.0.0.1:7860    │     │   query_rag.py, ingest_documents.py        │  │
│  └────────────────────────────┘     └────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────────────┘
                                         │
                      ┌──────────────────┴──────────────────┐
                      ▼                                      ▼
┌─────────────────────────────────────┐    ┌───────────────────────────────────────────┐
│          QUERY PIPELINE             │    │           INGESTION PIPELINE              │
│                                     │    │                                           │
│  Profile Selection → Graph Select   │    │  DocumentLoader → SemanticChunker        │
│       → Retrieval → Generation      │    │       → EmbeddingManager → Qdrant        │
└─────────────────────────────────────┘    └───────────────────────────────────────────┘
                      │                                      │
                      └──────────────────┬──────────────────┘
                                         ▼
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                              CORE COMPONENTS                                         │
│                                                                                      │
│  ┌─────────────────┐  ┌───────────────────┐  ┌─────────────────┐  ┌──────────────┐ │
│  │ EmbeddingManager│  │ QdrantVectorStore │  │ DocStoreManager │  │CitationManager│ │
│  │ (E5-Large, GPU) │  │ (Parent + Child)  │  │ (Full Documents)│  │(Source Names) │ │
│  └─────────────────┘  └───────────────────┘  └─────────────────┘  └──────────────┘ │
│                                                                                      │
│  ┌─────────────────┐  ┌───────────────────┐  ┌─────────────────────────────────────┐ │
│  │ LMStudioClient  │  │SovereignRetriever │  │ GenerationValidator (Word Counter)  │ │
│  │ (131K context)  │  │ (3-Tier Hierarch) │  │ (Iterative ±5% tolerance)           │ │
│  └─────────────────┘  └───────────────────┘  └─────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────────────┘
                                         │
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                              PERSISTENCE LAYER                                       │
│  ┌─────────────────────────┐  ┌──────────────────────┐  ┌─────────────────────────┐ │
│  │   Qdrant (Docker)       │  │   DocStore (JSON)    │  │  source_citations.json  │ │
│  │   parent_chunks: 5,254  │  │   90 full documents  │  │  Human-readable names   │ │
│  │   child_chunks: 247,419 │  │                      │  │                         │ │
│  └─────────────────────────┘  └──────────────────────┘  └─────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

### Fichiers Clés

| Composant | Fichier | Lignes |
|-----------|---------|--------|
| **Web App** | `src/web/app.py` | ~2,100 |
| **AstrologyGraph** | `src/graphs/profiles/astrology_graph.py` | ~3,000 |
| **SovereignRetriever** | `src/core/retriever_manager.py` | ~500 |
| **OptimizedRAG** | `src/retrieval/optimized_rag.py` | ~400 |
| **CitationManager** | `src/core/citation_manager.py` | ~350 |
| **Config** | `config/config.py` | ~400 |

---

## 2. ARCHITECTURE CHAT AVEC CALCUL D'INTENTS

### Vue Globale du Flux Chat

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              CHAT INTERACTIF                                     │
│                              src/web/app.py:chat_message()                       │
└─────────────────────────────────────────────────────────────────────────────────┘
                                         │
                                         ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           SÉLECTION DU PROFIL                                    │
│  ┌─────────────┐  ┌──────────────────┐  ┌─────────────┐  ┌──────────────────┐   │
│  │  astrologer │  │ shamanic_healing │  │   generic   │  │  lawyer, etc.    │   │
│  └─────────────┘  └──────────────────┘  └─────────────┘  └──────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────────┘
                                         │
                      ┌──────────────────┴──────────────────┐
                      ▼                                      ▼
      ┌───────────────────────────┐          ┌───────────────────────────┐
      │    ShamanicHealingGraph   │          │      AstrologyGraph       │
      │    (MODE STRICT)          │          │    (autres profils)       │
      │    Corpus-only, no fallback│         │    Fallback vers generic  │
      └───────────────────────────┘          └───────────────────────────┘
                      │                                      │
                      ▼                                      ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           SÉLECTION DU MODE                                      │
│                                                                                  │
│   ┌─────────────────────────────┐     ┌─────────────────────────────┐           │
│   │         QUICK MODE          │     │          DEEP MODE          │           │
│   │   quick_query() ~30s        │     │   query() ~5-30s            │           │
│   │   Réponses courtes          │     │   Analyses complètes        │           │
│   └─────────────────────────────┘     └─────────────────────────────┘           │
└─────────────────────────────────────────────────────────────────────────────────┘
                      │                                      │
                      ▼                                      ▼
┌───────────────────────────────────┐  ┌───────────────────────────────────────────┐
│       QUICK MODE PIPELINE         │  │           DEEP MODE PIPELINE              │
│                                   │  │                                           │
│  ┌─────────────────────────────┐  │  │  ┌─────────────────────────────────────┐  │
│  │    SovereignRetriever      │  │  │  │       OptimizedRAGPipeline          │  │
│  │    (pas d'intent routing)  │  │  │  │       (avec IntentRouter)           │  │
│  └─────────────────────────────┘  │  │  └─────────────────────────────────────┘  │
│              │                    │  │                    │                      │
│              ▼                    │  │                    ▼                      │
│  ┌─────────────────────────────┐  │  │  ┌─────────────────────────────────────┐  │
│  │  Retrieval direct k=5      │  │  │  │         INTENT ROUTER               │  │
│  │  filter: profile           │  │  │  │  (Classification de la requête)     │  │
│  └─────────────────────────────┘  │  │  └─────────────────────────────────────┘  │
│              │                    │  │                    │                      │
│              ▼                    │  │                    ▼                      │
│  ┌─────────────────────────────┐  │  │  ┌─────────────────────────────────────┐  │
│  │  LLM.generate()            │  │  │  │         STRATEGY DISPATCH           │  │
│  │  max_tokens=1024           │  │  │  │  vector | hybrid | decompose        │  │
│  └─────────────────────────────┘  │  │  └─────────────────────────────────────┘  │
└───────────────────────────────────┘  └───────────────────────────────────────────┘
```

### Détail: Intent Router (Deep Mode)

```
                                Requête utilisateur
                                        │
                                        ▼
                      ┌─────────────────────────────────────┐
                      │         LLM Classification          │
                      │    src/retrieval/intent_router.py   │
                      │                                     │
                      │  Prompt: "Analyze this query..."    │
                      │  - How many distinct intents?       │
                      │  - What type of query?              │
                      │  - Recommended strategy?            │
                      └─────────────────────────────────────┘
                                        │
                                        ▼
                      ┌─────────────────────────────────────┐
                      │          IntentAnalysis             │
                      │                                     │
                      │  {                                  │
                      │    "intent_count": 1 ou 2+,         │
                      │    "query_type": "factual" |        │
                      │                  "analytical" |     │
                      │                  "comparative",     │
                      │    "strategy": "vector" |           │
                      │                "hybrid" |           │
                      │                "decompose",         │
                      │    "sub_queries": [...]             │
                      │  }                                  │
                      └─────────────────────────────────────┘
                                        │
                      ┌─────────────────┼─────────────────┐
                      │                 │                 │
            intent_count = 1    intent_count = 2   intent_count >= 3
                      │                 │                 │
                      ▼                 ▼                 ▼
      ┌───────────────────┐  ┌───────────────────┐  ┌───────────────────┐
      │  STRATEGY: VECTOR │  │  STRATEGY: HYBRID │  │ STRATEGY: DECOMPOSE│
      │      (70%)        │  │      (20%)        │  │      (10%)        │
      │                   │  │                   │  │                   │
      │ • Recherche simple│  │ • BM25 + Vector   │  │ • N sous-requêtes │
      │ • 1 embedding     │  │ • α=0.7 fusion    │  │ • N retrievals    │
      │ • k documents     │  │ • Termes exacts + │  │ • Union + Dedup   │
      │                   │  │   Sémantique      │  │                   │
      └───────────────────┘  └───────────────────┘  └───────────────────┘
                      │                 │                 │
                      └─────────────────┼─────────────────┘
                                        │
                                        ▼
                      ┌─────────────────────────────────────┐
                      │     MULTI-QUERY EXPANSION           │
                      │  src/retrieval/multi_query.py       │
                      │                                     │
                      │  Original: "Prix iPhone?"           │
                      │  Variants:                          │
                      │    - "Prix iPhone?"                 │
                      │    - "Combien coûte l'iPhone?"      │
                      │    - "Tarif iPhone Apple?"          │
                      └─────────────────────────────────────┘
                                        │
                                        ▼
                      ┌─────────────────────────────────────┐
                      │     CROSSENCODER RERANKING          │
                      │  src/retrieval/reranker.py          │
                      │                                     │
                      │  Model: ms-marco-MiniLM-L-6-v2      │
                      │  Score chaque (query, chunk) pair   │
                      │  Top-20 → Top-5 final               │
                      └─────────────────────────────────────┘
                                        │
                                        ▼
                      ┌─────────────────────────────────────┐
                      │       Documents Récupérés          │
                      │       (avec score de pertinence)    │
                      │       + display_name citation       │
                      └─────────────────────────────────────┘
                                        │
                                        ▼
                      ┌─────────────────────────────────────┐
                      │         LLM Generation              │
                      │    src/core/llm_client.py           │
                      │                                     │
                      │  System: Expert prompt (profile)    │
                      │  Context: Documents récupérés       │
                      │  Query: Question originale          │
                      │                                     │
                      │  → Réponse structurée               │
                      └─────────────────────────────────────┘
```

### Exemple Concret: Décomposition Multi-Intent

```
  Requête: "le recouvrement d'âme: pourquoi et comment?"

  ┌─────────────────────────────────────────────────────────────────────────────────┐
  │                        IntentRouter.classify()                                   │
  └─────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
  ┌─────────────────────────────────────────────────────────────────────────────────┐
  │  IntentAnalysis:                                                                 │
  │  {                                                                               │
  │    "intent_count": 2,                                                           │
  │    "query_type": "analytical",                                                  │
  │    "strategy": "decompose",                                                     │
  │    "sub_queries": [                                                             │
  │      "pourquoi fait-on un recouvrement d'âme",                                  │
  │      "comment se déroule un recouvrement d'âme"                                 │
  │    ]                                                                            │
  │  }                                                                               │
  └─────────────────────────────────────────────────────────────────────────────────┘
                                        │
                      ┌─────────────────┴─────────────────┐
                      ▼                                   ▼
      ┌───────────────────────────┐    ┌───────────────────────────────┐
      │  Retrieval sub_query[0]   │    │  Retrieval sub_query[1]       │
      │  "pourquoi..."            │    │  "comment..."                 │
      │                           │    │                               │
      │  → 5 docs sur causes:     │    │  → 5 docs sur processus:      │
      │    - perte d'âme          │    │    - voyage chamanique        │
      │    - trauma               │    │    - extraction               │
      │    - dissociation         │    │    - réintégration            │
      └───────────────────────────┘    └───────────────────────────────┘
                      │                                   │
                      └─────────────────┬─────────────────┘
                                        │
                                        ▼
                      ┌─────────────────────────────────────┐
                      │       Fusion: 8-10 docs uniques     │
                      │       (après déduplication)         │
                      └─────────────────────────────────────┘
                                        │
                                        ▼
                      ┌─────────────────────────────────────┐
                      │       LLM: Réponse complète         │
                      │       couvrant POURQUOI et COMMENT  │
                      └─────────────────────────────────────┘
```

### Quick vs Deep - Tableau Comparatif

```
  ┌─────────────────────────────────┬───────────────────────────────────────────────┐
  │           QUICK MODE            │                DEEP MODE                       │
  ├─────────────────────────────────┼───────────────────────────────────────────────┤
  │  Méthode: quick_query()         │  Méthode: query() via OptimizedRAG            │
  │                                 │                                               │
  │  ❌ Pas d'IntentRouter          │  ✅ IntentRouter.classify()                   │
  │  ❌ Pas de Multi-Query          │  ✅ Multi-Query Expansion (3 variants)        │
  │  ❌ Pas de Reranking            │  ✅ CrossEncoder Reranking                    │
  │  ❌ 1 retrieval = 1 requête     │  ✅ N retrievals = N sub-queries              │
  │                                 │                                               │
  │  ✅ Rapide (~30 sec)            │  ⚠️  Plus lent (~5-30 sec)                    │
  │  ✅ Tokens économisés           │  ⚠️  Consomme plus de tokens                  │
  │                                 │                                               │
  │  k = 5 chunks                   │  k = 20 chunks (avant rerank)                 │
  │  max_tokens = 1024              │  max_tokens = 4096+                           │
  │                                 │                                               │
  │  Idéal pour:                    │  Idéal pour:                                  │
  │  • Questions directes           │  • Questions multi-aspects                    │
  │  • "Qu'est-ce que X?"           │  • "Pourquoi et comment X?"                   │
  │  • Réponses factuelles          │  • Analyses comparatives                      │
  └─────────────────────────────────┴───────────────────────────────────────────────┘
```

---

## 3. ARCHITECTURE RETRIEVAL HIÉRARCHIQUE

### Architecture 3-Tier

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    SOVEREIGN RETRIEVER - 3 TIERS                                 │
│                    src/core/retriever_manager.py                                 │
└─────────────────────────────────────────────────────────────────────────────────┘

  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  TIER 3: CHILD CHUNKS (Unités de Recherche)                                  │
  │  ─────────────────────────────────────────                                   │
  │  • Collection: child_chunks (247,419 chunks)                                 │
  │  • Taille moyenne: 104 tokens (~418 caractères)                              │
  │  • Rôle: Recherche fine par similarité vectorielle                           │
  │  • Metadata: child_id, parent_id, profile, source                            │
  └─────────────────────────────────────────────────────────────────────────────┘
                                        │
                           child_id → parent_id mapping
                                        │
                                        ▼
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  TIER 2: PARENT CHUNKS (Contextes Sémantiques)                               │
  │  ───────────────────────────────────────────                                 │
  │  • Collection: parent_chunks (5,254 chunks)                                  │
  │  • Taille moyenne: 4,788 tokens (~19,154 caractères)                         │
  │  • Rôle: Fournir contexte riche pour génération                              │
  │  • Ratio: ~47 children par parent                                            │
  │  • Metadata: parent_id, doc_id, profile, source                              │
  └─────────────────────────────────────────────────────────────────────────────┘
                                        │
                              parent_id → doc_id mapping
                                        │
                                        ▼
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  TIER 1: FULL DOCUMENTS (DocStore)                                           │
  │  ─────────────────────────────────                                           │
  │  • Storage: JSON files (data/vectorstore/docstore/)                          │
  │  • Documents: 90 documents complets                                          │
  │  • Rôle: Maximum contexte pour analyses profondes                            │
  │  • Metadata: doc_id, source, profile, page_count                             │
  └─────────────────────────────────────────────────────────────────────────────┘
```

### Modes de Retrieval

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           RETRIEVAL MODES                                        │
└─────────────────────────────────────────────────────────────────────────────────┘

  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  MODE 1: CHILD_ONLY (Legacy)                                                 │
  │  ──────────────────────────                                                  │
  │                                                                              │
  │  Query ──▶ Search child_chunks ──▶ Return children directly                  │
  │                                                                              │
  │  • Usage: Rétrocompatibilité, tests                                          │
  │  • Output: Petits chunks (~104 tokens)                                       │
  │  • Score: Distance vectorielle brute                                         │
  └─────────────────────────────────────────────────────────────────────────────┘

  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  MODE 2: PARENT_CONTEXT (RECOMMANDÉ)                                         │
  │  ────────────────────────────────────                                        │
  │                                                                              │
  │  Query ──▶ Search child_chunks ──▶ Extract parent_ids ──▶ Fetch parents     │
  │                  │                        │                    │             │
  │                  ▼                        ▼                    ▼             │
  │            5 children            3 unique parents        3 rich contexts     │
  │            (best match)          (deduplicated)          (4788 tokens each)  │
  │                                                                              │
  │  • Usage: Production (défaut)                                                │
  │  • Output: Grands contextes sémantiques                                      │
  │  • Score: Meilleur child score propagé au parent                             │
  │  • Déduplication: Multiple children → single parent                          │
  └─────────────────────────────────────────────────────────────────────────────┘

  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  MODE 3: FULL_DOCUMENT                                                       │
  │  ─────────────────────                                                       │
  │                                                                              │
  │  Query ──▶ Search children ──▶ Extract doc_ids ──▶ Fetch from DocStore      │
  │                                                                              │
  │  • Usage: Analyses nécessitant document complet                              │
  │  • Output: Documents entiers                                                 │
  │  • Attention: Peut dépasser context window LLM                               │
  └─────────────────────────────────────────────────────────────────────────────┘
```

### Gestion du Budget Contexte

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    CONTEXT BUDGET MANAGEMENT                                     │
│                    src/core/retriever_manager.py:_calculate_optimal_k()          │
└─────────────────────────────────────────────────────────────────────────────────┘

  Exemple: LLM avec context_window = 131,072 tokens

  ┌─────────────────────────────────────────────────────────────────────────────┐
  │                                                                              │
  │  CONTEXT WINDOW: 131,072 tokens                                              │
  │  ═══════════════════════════════════════════════════════════════════════    │
  │                                                                              │
  │  ┌─────────────────────────────────────────────────────────────┐            │
  │  │  70% pour Chunks Contexte                                   │            │
  │  │  = 91,750 tokens disponibles                                │            │
  │  └─────────────────────────────────────────────────────────────┘            │
  │                                                                              │
  │  ┌─────────────────────┐  ┌─────────────────────┐                           │
  │  │ 20% System Prompt   │  │ 10% Output Reserve  │                           │
  │  │ = 26,214 tokens     │  │ = 13,107 tokens     │                           │
  │  └─────────────────────┘  └─────────────────────┘                           │
  │                                                                              │
  └─────────────────────────────────────────────────────────────────────────────┘

  Calcul optimal_k:

  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  MODE PARENT_CONTEXT:                                                        │
  │  • Avg parent chunk: 4,788 tokens                                            │
  │  • Available: 91,750 tokens                                                  │
  │  • Max k = 91,750 / 4,788 = 19 parents                                       │
  │                                                                              │
  │  MODE CHILD_ONLY:                                                            │
  │  • Avg child chunk: 104 tokens                                               │
  │  • Available: 91,750 tokens                                                  │
  │  • Max k = 91,750 / 104 = 882 children                                       │
  └─────────────────────────────────────────────────────────────────────────────┘
```

### Filtrage par Profil et Mode STRICT

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    PROFILE FILTERING & STRICT MODE                               │
└─────────────────────────────────────────────────────────────────────────────────┘

  ┌───────────────────────────────────────────────────────────────────────────┐
  │                         PROFILS NORMAUX                                    │
  │  (astrologer, lawyer, psychologist, engineer, journalist)                  │
  │                                                                            │
  │  1. Recherche avec filter: {"profile": "astrologer"}                       │
  │  2. Si aucun résultat → Fallback vers generic (sans filtre)               │
  │  3. Retourner résultats                                                    │
  └───────────────────────────────────────────────────────────────────────────┘

  ┌───────────────────────────────────────────────────────────────────────────┐
  │                         MODE STRICT                                        │
  │  (shamanic_healing)                                                        │
  │                                                                            │
  │  STRICT_PROFILES = ["shamanic_healing"]                                    │
  │                                                                            │
  │  1. Recherche avec filter: {"profile": "shamanic_healing"}                 │
  │  2. Si aucun résultat → AUCUN FALLBACK                                    │
  │  3. Retourner [] (empty)                                                   │
  │                                                                            │
  │  Raison: Éviter réponses hors-corpus pour domaine sensible                │
  └───────────────────────────────────────────────────────────────────────────┘
```

---

## 4. ARCHITECTURE GÉNÉRATION DE RAPPORTS

### Pipeline Génération 12 Sections (Astrologie)

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    ASTROLOGY REPORT GENERATION                                   │
│                    src/graphs/profiles/astrology_graph.py                        │
└─────────────────────────────────────────────────────────────────────────────────┘

  INPUT: Birth Data JSON
  {
    "date": "1971-10-20",
    "time": "14:30",
    "location": "Paris, France"
  }
                                        │
                                        ▼
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  PHASE 1: RETRIEVAL                                                          │
  │  ─────────────────                                                           │
  │                                                                              │
  │  SovereignRetriever.retrieve()                                               │
  │  • k = 100 (ajusté selon context budget)                                     │
  │  • profile = "astrologer"                                                    │
  │  • mode = PARENT_CONTEXT                                                     │
  │                                                                              │
  │  Output: ~20 parent chunks (contexte astrologique)                           │
  └─────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  PHASE 2: EXTRACTION PARALLÈLE                                               │
  │  ────────────────────────────                                                │
  │                                                                              │
  │  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐              │
  │  │extract_personal │  │extract_transper.│  │ extract_aspects │              │
  │  │   planets       │  │   planets       │  │                 │              │
  │  │ Soleil, Lune,   │  │ Jupiter, Sat.,  │  │ Conjonctions,   │              │
  │  │ Mercure, Vénus, │  │ Uranus, Nept.,  │  │ Oppositions,    │              │
  │  │ Mars            │  │ Pluton          │  │ Carrés, etc.    │              │
  │  └─────────────────┘  └─────────────────┘  └─────────────────┘              │
  │           │                    │                    │                        │
  │           └────────────────────┼────────────────────┘                        │
  │                                │                                             │
  │  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐              │
  │  │ extract_houses  │  │ extract_karmic  │  │extract_dominants│              │
  │  │ Maisons 1-12,   │  │ Noeuds lunaires │  │ Éléments,       │              │
  │  │ ASC, MC, IC, DSC│  │ Chiron          │  │ Modalités       │              │
  │  └─────────────────┘  └─────────────────┘  └─────────────────┘              │
  │                                                                              │
  │  Output: interpretations: Dict (all extracted data)                          │
  └─────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  PHASE 3: GÉNÉRATION ITÉRATIVE (12 SECTIONS)                                 │
  │  ───────────────────────────────────────────                                 │
  │                                                                              │
  │  generate_section() avec Word Counter Français                               │
  │  Tolérance: ±5% du target                                                    │
  │                                                                              │
  │  ┌───────────────────────────────────────────────────────────────────────┐  │
  │  │  Section 1: Vue d'ensemble           │  Target: 800 mots              │  │
  │  │  Section 2: Configurations majeures  │  Target: 800 mots              │  │
  │  │  Section 3: Planètes personnelles    │  Target: 1500 mots             │  │
  │  │  Section 4: Planètes transpersonnelles│ Target: 1400 mots             │  │
  │  │  Section 5: Dynamiques relationnelles │ Target: 1400 mots             │  │
  │  │  Section 6: Secteurs de vie          │  Target: 1400 mots             │  │
  │  │  Section 7: Chemin karmique          │  Target: 800 mots              │  │
  │  │  Section 8: Synthèse & conseils      │  Target: 1200 mots             │  │
  │  │  Section 9a: Dates passées (P1)      │  Target: 1000 mots             │  │
  │  │  Section 9b: Dates passées (P2)      │  Target: 1000 mots             │  │
  │  │  Section 10a: Dates futures (P1)     │  Target: 1200 mots             │  │
  │  │  Section 10b: Dates futures (P2)     │  Target: 1000 mots             │  │
  │  └───────────────────────────────────────────────────────────────────────┘  │
  │                                                                              │
  │  TOTAL: ~12,500 mots (~75,000 caractères)                                    │
  └─────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  PHASE 4: ASSEMBLAGE FINAL                                                   │
  │  ─────────────────────────                                                   │
  │                                                                              │
  │  assemble_final_report()                                                     │
  │  • Concatenation des 12 sections                                             │
  │  • Format Markdown                                                           │
  │  • Metadata (génération time, word counts)                                   │
  │                                                                              │
  │  Output: rapport_complet.md                                                  │
  └─────────────────────────────────────────────────────────────────────────────┘
```

### Génération Itérative par Mots

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    GÉNÉRATION ITÉRATIVE                                          │
│                    src/core/generation_validator.py:generate_iterative()         │
└─────────────────────────────────────────────────────────────────────────────────┘

  Target: 800 mots (±5% = 760-840 mots)

  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  ITÉRATION 1: Première passe (85% de la cible)                               │
  │  ─────────────────────────────────────────────                               │
  │                                                                              │
  │  Prompt: "Rédige environ 680 mots sur..."                                    │
  │  LLM génère → 650 mots                                                       │
  │                                                                              │
  │  Vérification: 650 < 760 (borne basse) → CONTINUER                          │
  └─────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  ITÉRATION 2: Continuation (sliding window)                                  │
  │  ───────────────────────────────────────────                                 │
  │                                                                              │
  │  Context: "...{200 derniers mots du brouillon}..."                           │
  │  Prompt: "Continue, il manque ~150 mots..."                                  │
  │  LLM génère → 160 mots supplémentaires                                       │
  │                                                                              │
  │  Total: 650 + 160 = 810 mots                                                 │
  │  Vérification: 760 <= 810 <= 840 → DANS TOLÉRANCE ✓                         │
  └─────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  TERMINÉ                                                                     │
  │                                                                              │
  │  Section générée: 810 mots (target: 800, tolérance: ±5%)                     │
  │  Itérations utilisées: 2 (max: 5)                                            │
  └─────────────────────────────────────────────────────────────────────────────┘

  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  PROTECTION CONTRE DÉPASSEMENT                                               │
  │  ────────────────────────────                                                │
  │                                                                              │
  │  Si 870 mots (> 840 = +5%):                                                  │
  │  → truncate_to_word_limit() coupe à fin de phrase                           │
  │  → Résultat: 838 mots (dans tolérance)                                       │
  └─────────────────────────────────────────────────────────────────────────────┘
```

### Word Counter Français

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    COMPTEUR DE MOTS FRANÇAIS                                     │
│                    src/core/word_counter.py                                      │
└─────────────────────────────────────────────────────────────────────────────────┘

  Règles (compatibles Microsoft Word):

  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  APOSTROPHES → 2 mots                                                        │
  │  ─────────────────────                                                       │
  │  "L'amour" → "L" + "amour" = 2 mots                                          │
  │  "aujourd'hui" → "aujourd" + "hui" = 2 mots                                  │
  │  "C'est" → "C" + "est" = 2 mots                                              │
  └─────────────────────────────────────────────────────────────────────────────┘

  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  TRAITS D'UNION → N mots                                                     │
  │  ───────────────────────                                                     │
  │  "c'est-à-dire" → "c" + "est" + "à" + "dire" = 4 mots                        │
  │  "Jean-Pierre" → "Jean" + "Pierre" = 2 mots                                  │
  └─────────────────────────────────────────────────────────────────────────────┘

  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  NOMBRES = mots                                                              │
  │  ─────────────                                                               │
  │  "En 2025 il y a 365 jours" = 7 mots                                         │
  └─────────────────────────────────────────────────────────────────────────────┘

  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  PONCTUATION SEULE ≠ mot                                                     │
  │  ─────────────────────────                                                   │
  │  "... ! ?" = 0 mots                                                          │
  └─────────────────────────────────────────────────────────────────────────────┘
```

---

## 5. ARCHITECTURE INGESTION

### Pipeline Complet

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    INGESTION PIPELINE                                            │
│                    scripts/ingest_documents.py                                   │
└─────────────────────────────────────────────────────────────────────────────────┘

  INPUT: /data/raw/astrology/*.pdf (350 pages)
                                        │
                                        ▼
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  ÉTAPE 1: DOCUMENT LOADING                                                   │
  │  src/ingestion/document_loader.py                                            │
  │  ───────────────────────────────                                             │
  │                                                                              │
  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐         │
  │  │    PDF      │  │    EPUB     │  │    TXT      │  │    MD       │         │
  │  │ PyPDFLoader │  │UnstructuredE│  │ TextLoader  │  │UnstructuredM│         │
  │  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘         │
  │                                                                              │
  │  Parallel loading: 32 threads                                                │
  │  Output: List[LangChainDocument]                                             │
  └─────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  ÉTAPE 2: PREPROCESSING (Optionnel)                                          │
  │  src/ingestion/document_preprocessor.py                                      │
  │  ───────────────────────────────────────                                     │
  │                                                                              │
  │  PDF/EPUB/DOCX → Markdown (normalisation)                                    │
  │                                                                              │
  │  ┌──────────────────────────────────────────────────────────────────────┐   │
  │  │  Converters:                                                          │   │
  │  │  • PDF: pymupdf4llm (tables, images) → fallback: PyMuPDF             │   │
  │  │  • EPUB: BeautifulSoup HTML parsing                                   │   │
  │  │  • DOCX: python-docx → fallback: Pandoc                               │   │
  │  │  • OCR fallback: Tesseract (image-heavy PDFs)                         │   │
  │  └──────────────────────────────────────────────────────────────────────┘   │
  │                                                                              │
  │  Output: Markdown files with YAML metadata header                            │
  └─────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  ÉTAPE 3: SEMANTIC CHUNKING (SOTA)                                           │
  │  src/ingestion/semantic_chunking_sota.py                                     │
  │  ───────────────────────────────────────                                     │
  │                                                                              │
  │  Format-Aware Processing:                                                    │
  │                                                                              │
  │  ┌─────────────────────────────────────────────────────────────────────┐    │
  │  │  MARKDOWN:                                                           │    │
  │  │  • Split by headers (#, ##, ###, ####)                               │    │
  │  │  • Preserve structure hierarchy                                      │    │
  │  │                                                                      │    │
  │  │  PDF:                                                                │    │
  │  │  • Semantic chunking with page awareness                             │    │
  │  │  • Dynamic breakpoints (percentile 50)                               │    │
  │  │                                                                      │    │
  │  │  EPUB:                                                               │    │
  │  │  • Extract chapters/sections                                         │    │
  │  │  • HTML structure preservation                                       │    │
  │  └─────────────────────────────────────────────────────────────────────┘    │
  │                                                                              │
  │  Algorithm: SemanticChunker (breakpoint_threshold_type="percentile")         │
  │                                                                              │
  │  Output:                                                                     │
  │  • parent_chunks: 150 chunks (~4,788 tokens chacun)                          │
  │  • child_chunks: 1,704 chunks (~104 tokens chacun)                           │
  │  • Ratio: 1:11.36 (enfants par parent)                                       │
  └─────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  ÉTAPE 4: EMBEDDING                                                          │
  │  src/core/embedding_manager.py                                               │
  │  ──────────────────────────────                                              │
  │                                                                              │
  │  Model: intfloat/multilingual-e5-large                                       │
  │  Dimension: 1024                                                             │
  │  Device: CUDA (AMD ROCm)                                                     │
  │                                                                              │
  │  ┌──────────────────────────────────────────────────────────────────────┐   │
  │  │  TASK PREFIXES (E5-Large requirement):                                │   │
  │  │  • Documents: "passage: {text}"                                       │   │
  │  │  • Queries: "query: {text}"                                           │   │
  │  └──────────────────────────────────────────────────────────────────────┘   │
  │                                                                              │
  │  Batch size: 512 (optimisé pour 96GB VRAM)                                   │
  │  Workers: 32 threads                                                         │
  │                                                                              │
  │  Output:                                                                     │
  │  • parent_embeddings: 150 × 1024                                             │
  │  • child_embeddings: 1,704 × 1024                                            │
  └─────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  ÉTAPE 5: INDEXING (Qdrant)                                                  │
  │  src/core/vectorstore_manager_qdrant.py                                      │
  │  ──────────────────────────────────────                                      │
  │                                                                              │
  │  Collections:                                                                │
  │  ┌─────────────────────────────────────────────────────────────────────┐    │
  │  │  parent_chunks:                                                      │    │
  │  │  • Vectors: 1024-dim                                                 │    │
  │  │  • Distance: Cosine                                                  │    │
  │  │  • Payload indexes: parent_id, profile, doc_id                       │    │
  │  │  • HNSW: m=32, ef_construct=200 (aggressive tuning)                  │    │
  │  └─────────────────────────────────────────────────────────────────────┘    │
  │  ┌─────────────────────────────────────────────────────────────────────┐    │
  │  │  child_chunks:                                                       │    │
  │  │  • Vectors: 1024-dim                                                 │    │
  │  │  • Distance: Cosine                                                  │    │
  │  │  • Payload indexes: child_id, parent_id, profile, doc_id             │    │
  │  │  • HNSW: m=32, ef_construct=200                                      │    │
  │  └─────────────────────────────────────────────────────────────────────┘    │
  │                                                                              │
  │  Performance: 5-10x faster than ChromaDB                                     │
  └─────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  ÉTAPE 6: DOCSTORE (Optionnel)                                               │
  │  src/core/docstore_manager.py                                                │
  │  ─────────────────────────────                                               │
  │                                                                              │
  │  Storage: JSON files (data/vectorstore/docstore/)                            │
  │                                                                              │
  │  Document structure:                                                         │
  │  {                                                                           │
  │    "doc_id": "doc_001",                                                      │
  │    "content": "Full document text...",                                       │
  │    "metadata": {                                                             │
  │      "source": "data/raw/astrology/book.pdf",                                │
  │      "profile": "astrologer",                                                │
  │      "page_count": 350                                                       │
  │    }                                                                         │
  │  }                                                                           │
  │                                                                              │
  │  Usage: Mode FULL_DOCUMENT retrieval                                         │
  └─────────────────────────────────────────────────────────────────────────────┘
```

---

## 6. ARCHITECTURE CITATIONS

### Flux de Citation

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    CITATION MANAGEMENT                                           │
│                    src/core/citation_manager.py                                  │
└─────────────────────────────────────────────────────────────────────────────────┘

  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  SOURCE: config/source_citations.json                                        │
  │  ────────────────────────────────────                                        │
  │                                                                              │
  │  {                                                                           │
  │    "version": "1.0",                                                         │
  │    "sources": {                                                              │
  │      "L' astrologie karmique - Sylvie Chermet-Carroy": {                     │
  │        "title": "L'Astrologie Karmique",                                     │
  │        "author": "Sylvie Chermet-Carroy",                                    │
  │        "short_title": "Astrologie Karmique",                                 │
  │        "chapters": [                                                         │
  │          {"number": 1, "title": "Introduction", "page_start": 1, "page_end": 25},│
  │          {"number": 3, "title": "Les Noeuds Lunaires", "page_start": 50, "page_end": 85}│
  │        ]                                                                     │
  │      }                                                                       │
  │    }                                                                         │
  │  }                                                                           │
  └─────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  CITATION MANAGER (Singleton + Cache)                                        │
  │  ───────────────────────────────────                                         │
  │                                                                              │
  │  resolve_citation(source_path, page=55)                                      │
  │                      │                                                       │
  │                      ▼                                                       │
  │  ┌────────────────────────────────────────────────────────────────────────┐ │
  │  │  1. Extract file_stem: "L' astrologie karmique - Sylvie Chermet-Carroy"│ │
  │  │  2. Lookup in sources dict                                             │ │
  │  │  3. Find chapter by page: page 55 → Chapter 3 (50-85)                  │ │
  │  │  4. Format: "Astrologie Karmique, Ch. 3 - Les Noeuds Lunaires"         │ │
  │  └────────────────────────────────────────────────────────────────────────┘ │
  │                                                                              │
  │  Fallback (si pas de mapping):                                               │
  │  • Nettoyer filename (retirer " (Z-Library)", etc.)                          │
  │  • Tronquer à 60 caractères                                                  │
  │  • Retourner le stem nettoyé                                                 │
  └─────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │  INTEGRATION POINTS                                                          │
  │  ──────────────────                                                          │
  │                                                                              │
  │  1. Retriever (src/core/retriever_manager.py):                               │
  │     enriched_meta = enrich_metadata_with_citation(metadata)                  │
  │     → Ajoute "display_name" aux metadata des chunks                          │
  │                                                                              │
  │  2. RAG Graph (src/graphs/simple_rag_graph.py):                              │
  │     display_name = doc.metadata.get('display_name')                          │
  │     → Utilise dans le contexte LLM                                           │
  │                                                                              │
  │  3. Web App (src/web/app.py):                                                │
  │     display_name = resolve_citation(source)                                  │
  │     → Affiche noms lisibles dans l'UI                                        │
  └─────────────────────────────────────────────────────────────────────────────┘
```

### Exemple de Transformation

```
  AVANT (raw filename):
  ────────────────────
  "L' astrologie karmique - Sylvie Chermet-Carroy.epub"

  APRÈS (avec page 55):
  ─────────────────────
  "Astrologie Karmique, Ch. 3 - Les Noeuds Lunaires"

  AFFICHAGE CONTEXTE LLM:
  ───────────────────────
  [Document 1 - Source: Astrologie Karmique, Ch. 3 - Les Noeuds Lunaires - Pertinence: 0.234]
  Contenu du chunk...
```

---

## 7. COMPOSANTS CORE

### Tableau Récapitulatif

| Composant | Fichier | Rôle Principal | Dépendances |
|-----------|---------|----------------|-------------|
| **EmbeddingManager** | `src/core/embedding_manager.py` | Encoding vectoriel (E5-Large) | sentence-transformers, torch |
| **QdrantVectorStore** | `src/core/vectorstore_manager_qdrant.py` | Storage + Search vectoriel | qdrant-client |
| **DocStoreManager** | `src/core/docstore_manager.py` | Storage documents complets | json (stdlib) |
| **SovereignRetriever** | `src/core/retriever_manager.py` | Retrieval hiérarchique 3-tier | VectorStore, DocStore |
| **LMStudioClient** | `src/core/llm_client.py` | Génération LLM | openai SDK |
| **GenerationValidator** | `src/core/generation_validator.py` | Validation + Retry + Word Count | word_counter |
| **CitationManager** | `src/core/citation_manager.py` | Noms sources lisibles | json (stdlib) |
| **IntentRouter** | `src/retrieval/intent_router.py` | Classification requêtes | LLM |
| **HybridRetriever** | `src/retrieval/hybrid_retriever.py` | BM25 + Vector fusion | rank_bm25 |
| **CrossEncoderReranker** | `src/retrieval/reranker.py` | Reranking précis | sentence-transformers |

---

## 8. AMÉLIORATIONS STRUCTURELLES PROPOSÉES

### 8.1 Améliorations Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│  AMÉLIORATION 1: Cache de Résultats Retrieval                                   │
│  ────────────────────────────────────────────                                   │
│                                                                                 │
│  PROBLÈME: Même query = même retrieval répété                                   │
│                                                                                 │
│  SOLUTION:                                                                      │
│  ┌─────────────────────────────────────────────────────────────────────────┐   │
│  │  src/core/retrieval_cache.py (NOUVEAU)                                  │   │
│  │                                                                         │   │
│  │  @lru_cache(maxsize=1000)                                               │   │
│  │  def cached_retrieve(query_hash, profile, k):                           │   │
│  │      return retriever.retrieve(...)                                     │   │
│  │                                                                         │   │
│  │  TTL: 1 heure (invalidation automatique)                                │   │
│  │  Key: hash(query + profile + k)                                         │   │
│  └─────────────────────────────────────────────────────────────────────────┘   │
│                                                                                 │
│  IMPACT: -50% latence pour queries répétées (chat interactif)                   │
└─────────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────────┐
│  AMÉLIORATION 2: Streaming Génération par Tokens                                │
│  ───────────────────────────────────────────────                                │
│                                                                                 │
│  PROBLÈME: Génération 12 sections = 20+ minutes sans feedback                   │
│                                                                                 │
│  SOLUTION:                                                                      │
│  ┌─────────────────────────────────────────────────────────────────────────┐   │
│  │  src/core/llm_client.py:generate_stream()                               │   │
│  │                                                                         │   │
│  │  async def generate_stream(prompt, ...):                                │   │
│  │      async for chunk in client.chat.completions.create(stream=True):    │   │
│  │          yield chunk.choices[0].delta.content                           │   │
│  │                                                                         │   │
│  │  Integration Gradio:                                                    │   │
│  │  chatbot.stream() ← yield tokens en temps réel                          │   │
│  └─────────────────────────────────────────────────────────────────────────┘   │
│                                                                                 │
│  IMPACT: UX améliorée, feedback instantané                                      │
└─────────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────────┐
│  AMÉLIORATION 3: Extraction Parallèle des Sections                              │
│  ─────────────────────────────────────────────────                              │
│                                                                                 │
│  PROBLÈME: 12 sections générées séquentiellement = 20 min                       │
│                                                                                 │
│  ACTUEL:                                                                        │
│  Section 1 → Section 2 → ... → Section 12 (séquentiel)                          │
│                                                                                 │
│  SOLUTION:                                                                      │
│  ┌─────────────────────────────────────────────────────────────────────────┐   │
│  │  Groupes indépendants (peuvent être parallélisés):                      │   │
│  │                                                                         │   │
│  │  Groupe A (natal statique):                                             │   │
│  │  • Sections 1-8 (pas de dépendances entre elles)                        │   │
│  │                                                                         │   │
│  │  Groupe B (prédictif):                                                  │   │
│  │  • Sections 9a-9b (passé)                                               │   │
│  │  • Sections 10a-10b (futur)                                             │   │
│  │                                                                         │   │
│  │  Avec asyncio.gather():                                                 │   │
│  │  results = await asyncio.gather(                                        │   │
│  │      generate_section_1(), generate_section_2(), ..., generate_section_8()│  │
│  │  )                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────────┘   │
│                                                                                 │
│  IMPACT: Temps réduit de 20 min → 5-7 min (parallélisme 8x)                     │
│  LIMITE: Dépend de la capacité GPU et context window du LLM                     │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### 8.2 Améliorations Code

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│  AMÉLIORATION 4: Interfaces Abstraites pour Composants                          │
│  ─────────────────────────────────────────────────────                          │
│                                                                                 │
│  PROBLÈME: Couplage fort entre composants                                       │
│                                                                                 │
│  SOLUTION:                                                                      │
│  ┌─────────────────────────────────────────────────────────────────────────┐   │
│  │  src/core/interfaces.py (NOUVEAU)                                       │   │
│  │                                                                         │   │
│  │  from abc import ABC, abstractmethod                                    │   │
│  │                                                                         │   │
│  │  class VectorStoreInterface(ABC):                                       │   │
│  │      @abstractmethod                                                    │   │
│  │      def search(query: str, k: int) -> List[Dict]: ...                  │   │
│  │                                                                         │   │
│  │  class EmbeddingInterface(ABC):                                         │   │
│  │      @abstractmethod                                                    │   │
│  │      def encode(texts: List[str]) -> np.ndarray: ...                    │   │
│  │                                                                         │   │
│  │  class LLMInterface(ABC):                                               │   │
│  │      @abstractmethod                                                    │   │
│  │      def generate(prompt: str) -> str: ...                              │   │
│  └─────────────────────────────────────────────────────────────────────────┘   │
│                                                                                 │
│  IMPACT: Tests unitaires facilités, swap de backends                            │
└─────────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────────┐
│  AMÉLIORATION 5: Configuration par Environnement                                │
│  ───────────────────────────────────────────────                                │
│                                                                                 │
│  PROBLÈME: Config hardcodée, difficile à override                               │
│                                                                                 │
│  SOLUTION:                                                                      │
│  ┌─────────────────────────────────────────────────────────────────────────┐   │
│  │  Hiérarchie de configuration:                                           │   │
│  │                                                                         │   │
│  │  1. .env.local (secrets, override local)                                │   │
│  │  2. .env.{ENV} (dev, staging, prod)                                     │   │
│  │  3. config/config.py (defaults)                                         │   │
│  │                                                                         │   │
│  │  config = RagConfig(                                                    │   │
│  │      _env_file=".env.local",                                            │   │
│  │      _env_file_encoding="utf-8"                                         │   │
│  │  )                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────────┘   │
│                                                                                 │
│  IMPACT: Déploiement multi-environnement simplifié                              │
└─────────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────────┐
│  AMÉLIORATION 6: Logging Structuré avec Correlation IDs                         │
│  ───────────────────────────────────────────────────────                        │
│                                                                                 │
│  PROBLÈME: Logs dispersés, difficile à tracer une requête                       │
│                                                                                 │
│  SOLUTION:                                                                      │
│  ┌─────────────────────────────────────────────────────────────────────────┐   │
│  │  src/core/logging_context.py (NOUVEAU)                                  │   │
│  │                                                                         │   │
│  │  import contextvars                                                     │   │
│  │  request_id = contextvars.ContextVar('request_id')                      │   │
│  │                                                                         │   │
│  │  class StructuredLogger:                                                │   │
│  │      def info(self, msg, **kwargs):                                     │   │
│  │          log_entry = {                                                  │   │
│  │              "request_id": request_id.get(),                            │   │
│  │              "timestamp": datetime.utcnow().isoformat(),                │   │
│  │              "level": "INFO",                                           │   │
│  │              "message": msg,                                            │   │
│  │              **kwargs                                                   │   │
│  │          }                                                              │   │
│  │          print(json.dumps(log_entry))                                   │   │
│  └─────────────────────────────────────────────────────────────────────────┘   │
│                                                                                 │
│  IMPACT: Debugging facilité, observabilité améliorée                            │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### 8.3 Améliorations Fonctionnelles

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│  AMÉLIORATION 7: Auto-Population des Citations                                  │
│  ─────────────────────────────────────────────                                  │
│                                                                                 │
│  PROBLÈME: source_citations.json doit être rempli manuellement                  │
│                                                                                 │
│  SOLUTION:                                                                      │
│  ┌─────────────────────────────────────────────────────────────────────────┐   │
│  │  scripts/auto_populate_citations.py (NOUVEAU)                           │   │
│  │                                                                         │   │
│  │  1. Scanner DocStore pour tous les documents                            │   │
│  │  2. Extraire titres via LLM:                                            │   │
│  │     Prompt: "Extract book title and author from: {first_500_chars}"     │   │
│  │  3. Détecter chapitres via patterns:                                    │   │
│  │     - Headers Markdown: "# Chapter 1: ...", "## Part 2 ..."             │   │
│  │     - Patterns PDF: "Chapter 1", "CHAPITRE I"                           │   │
│  │  4. Mapper page ranges aux chunks (via metadata.page)                   │   │
│  │  5. Générer source_citations.json                                       │   │
│  └─────────────────────────────────────────────────────────────────────────┘   │
│                                                                                 │
│  IMPACT: Setup automatisé, moins d'effort manuel                                │
└─────────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────────┐
│  AMÉLIORATION 8: Feedback Loop pour Amélioration Continue                       │
│  ────────────────────────────────────────────────────────                       │
│                                                                                 │
│  PROBLÈME: Pas de métriques sur qualité des réponses                            │
│                                                                                 │
│  SOLUTION:                                                                      │
│  ┌─────────────────────────────────────────────────────────────────────────┐   │
│  │  src/analytics/feedback_collector.py (NOUVEAU)                          │   │
│  │                                                                         │   │
│  │  1. Boutons feedback dans Gradio: 👍 👎                                 │   │
│  │                                                                         │   │
│  │  2. Collecter:                                                          │   │
│  │     - Query originale                                                   │   │
│  │     - Documents récupérés (IDs)                                         │   │
│  │     - Réponse générée                                                   │   │
│  │     - Feedback utilisateur                                              │   │
│  │     - Timestamp                                                         │   │
│  │                                                                         │   │
│  │  3. Analyse périodique:                                                 │   │
│  │     - Queries avec feedback négatif → Ajuster prompts                   │   │
│  │     - Documents jamais récupérés → Vérifier embeddings                  │   │
│  │     - Patterns de succès → Documenter best practices                    │   │
│  └─────────────────────────────────────────────────────────────────────────┘   │
│                                                                                 │
│  IMPACT: Amélioration continue basée sur usage réel                             │
└─────────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────────┐
│  AMÉLIORATION 9: Versioning des Embeddings                                      │
│  ─────────────────────────────────────────                                      │
│                                                                                 │
│  PROBLÈME: Changement de modèle embedding = ré-ingestion totale                 │
│                                                                                 │
│  SOLUTION:                                                                      │
│  ┌─────────────────────────────────────────────────────────────────────────┐   │
│  │  Metadata enrichie:                                                     │   │
│  │  {                                                                      │   │
│  │    "embedding_model": "intfloat/multilingual-e5-large",                 │   │
│  │    "embedding_version": "v1.0.0",                                       │   │
│  │    "embedding_date": "2025-12-31T10:00:00Z"                             │   │
│  │  }                                                                      │   │
│  │                                                                         │   │
│  │  Collections versionnées:                                               │   │
│  │  - parent_chunks_e5_v1                                                  │   │
│  │  - child_chunks_e5_v1                                                   │   │
│  │                                                                         │   │
│  │  Migration progressive:                                                 │   │
│  │  - Créer nouvelles collections avec nouveau modèle                      │   │
│  │  - Tester en parallèle (A/B)                                            │   │
│  │  - Basculer quand validé                                                │   │
│  │  - Supprimer anciennes collections                                      │   │
│  └─────────────────────────────────────────────────────────────────────────┘   │
│                                                                                 │
│  IMPACT: Migrations sans downtime, rollback possible                            │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### 8.4 Priorités d'Implémentation

| Priorité | Amélioration | Effort | Impact |
|----------|--------------|--------|--------|
| **P0** | Cache Retrieval | 2h | Latence -50% |
| **P0** | Streaming Génération | 4h | UX critique |
| **P1** | Génération Parallèle | 8h | Temps -70% |
| **P1** | Auto-Population Citations | 4h | Setup simplifié |
| **P2** | Interfaces Abstraites | 8h | Testabilité |
| **P2** | Logging Structuré | 4h | Debugging |
| **P3** | Config Environnement | 2h | Déploiement |
| **P3** | Feedback Loop | 8h | Amélioration continue |
| **P3** | Versioning Embeddings | 8h | Migrations safe |

---

## CHANGELOG

### Version 4.0 (2025-12-31)
- ✅ **CitationManager**: Noms sources lisibles avec granularité chapitre
- ✅ **Word Counter Français**: Génération itérative ±5% tolérance
- ✅ **Architecture documentée**: Diagrammes détaillés flux chat/retrieval/génération
- ✅ **Améliorations proposées**: 9 pistes d'optimisation structurelles

### Version 3.0 (2025-12-29)
- ✅ Architecture Hiérarchique Parent-Child (Qdrant)
- ✅ Interface Web Gradio 5 tabs
- ✅ SovereignRetriever 3 modes
- ✅ OptimizedRAG Pipeline (Intent Router, Hybrid, Reranker)

---

**Auteur:** Système RAG Souverain
**Licence:** Projet privé
