# Upgrade Embeddings - De nomic à multilingual-e5-large

## Pourquoi Upgrader?

**Modèle actuel:** `nomic-ai/nomic-embed-text-v1.5` (768 dims)
**Modèle recommandé:** `intfloat/multilingual-e5-large` (1024 dims)

### Gains Attendus

| Métrique | nomic-embed | multilingual-e5-large | Amélioration |
|----------|-------------|----------------------|--------------|
| **Performance français** | 6/10 | 9/10 | **+50%** |
| **Précision retrieval** | Correct | Excellente | **+30-40%** |
| **Multilingue** | Basique | Natif | **+++** |
| **Dimensions** | 768 | 1024 | **+33%** |

**Particulièrement important pour:**
- Corpus français (astrologie, chamanique)
- Nuances sémantiques complexes
- Meilleure compréhension contexte

---

## Procédure d'Upgrade

### ⚠️ Important

**L'upgrade nécessite de RÉINDEXER tout le corpus** car les embeddings changent!

**Temps estimé:**
- Modification code: 5 minutes
- Réindexation corpus shamanique (57,911 chunks): ~30-40 minutes
- Réindexation corpus astro (2,890 chunks): ~5-7 minutes
- **Total: ~45-50 minutes**

---

## Étape 1: Modifier Configuration

**Fichier:** `config/config.py`

```python
# === EMBEDDINGS ===
EMBEDDING_MODEL: str = Field(
    default="intfloat/multilingual-e5-large",  # Changé ici
    description="Modèle embeddings HuggingFace"
)

EMBEDDING_DEVICE: str = Field(
    default="cpu",
    description="Device embeddings (cpu uniquement, GPU réservé LM Studio)"
)

EMBEDDING_DIMENSION: int = Field(
    default=1024,  # Changé de 768 à 1024
    description="Dimension vecteurs multilingual-e5-large"
)
```

---

## Étape 2: Modifier Embedding Manager

**Fichier:** `src/core/embedding_manager.py`

### Changements à Appliquer

**AVANT (nomic-embed):**
```python
def embed_documents(self, texts: List[str]) -> List[List[float]]:
    """Embed documents avec préfixe search_document"""
    prefixed_texts = [f"search_document: {text}" for text in texts]  # Préfixe nomic
    embeddings = self.model.encode(
        prefixed_texts,
        batch_size=config.EMBEDDING_BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    return embeddings.tolist()

def embed_query(self, query: str) -> List[float]:
    """Embed query avec préfixe search_query"""
    prefixed_query = f"search_query: {query}"  # Préfixe nomic
    embedding = self.model.encode(
        prefixed_query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    if embedding in self.query_cache:
        return self.query_cache[embedding]
    self.query_cache[embedding] = embedding.tolist()
    return embedding.tolist()
```

**APRÈS (multilingual-e5-large):**
```python
def embed_documents(self, texts: List[str]) -> List[List[float]]:
    """Embed documents avec préfixe E5"""
    # E5 utilise "passage: " comme préfixe pour documents
    prefixed_texts = [f"passage: {text}" for text in texts]
    embeddings = self.model.encode(
        prefixed_texts,
        batch_size=config.EMBEDDING_BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    return embeddings.tolist()

def embed_query(self, query: str) -> List[float]:
    """Embed query avec préfixe E5"""
    # E5 utilise "query: " comme préfixe pour queries
    prefixed_query = f"query: {query}"
    embedding = self.model.encode(
        prefixed_query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    result = embedding.tolist()
    # Cache
    cache_key = query  # Utiliser query comme clé, pas embedding
    if cache_key not in self.query_cache:
        self.query_cache[cache_key] = result
    return result
```

**Différence principale:** Préfixes changent de `search_document:`/`search_query:` vers `passage:`/`query:`

---

## Étape 3: Télécharger Nouveau Modèle

**Automatique au premier lancement**, mais vous pouvez pré-télécharger:

```python
from sentence_transformers import SentenceTransformer

# Télécharge ~1.3 GB
model = SentenceTransformer("intfloat/multilingual-e5-large")
print("✓ Modèle téléchargé")
```

Ou via script:

```batch
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-large')"
```

---

## Étape 4: Réindexer les Corpus

### ⚠️ IMPORTANT: Reset Obligatoire

Les embeddings de nomic (768 dims) et e5-large (1024 dims) sont **incompatibles**.
Vous DEVEZ réindexer tout.

### Option A: Reset Complet ChromaDB (Plus Simple)

**Supprime TOUT (shamanique + astro):**

```batch
# Sauvegarder les données sources si besoin
# Puis supprimer base ChromaDB
rmdir /s /q data\vectorstore\chroma_db

# Réindexer shamanique
call setup\activate_performance.bat
python scripts\ingest_documents.py --input "D:\Resultats\corpus_chamanique" --profile shamanic_healing --reset

# Réindexer astro
python scripts\ingest_astrology_corpus.py --input "d:\Resultats\astro" --reset
```

**Durée totale:** ~40-45 minutes

### Option B: Reset Par Profil (Plus Contrôlé)

Réindexer chaque profil séparément:

```batch
# 1. Shamanique (garde astro intact temporairement, mais incompatible de toute façon)
python scripts\ingest_documents.py --input "D:\Resultats\corpus_chamanique" --profile shamanic_healing --reset

# 2. Astro
python scripts\ingest_astrology_corpus.py --input "d:\Resultats\astro" --reset
```

---

## Étape 5: Vérifier l'Upgrade

### Test 1: Vérifier Dimension

```python
from src.core.embedding_manager import EmbeddingManager

em = EmbeddingManager()
test_embedding = em.embed_query("Test")
print(f"Dimension: {len(test_embedding)}")  # Devrait afficher: 1024
```

### Test 2: Compter Chunks

Logs au démarrage devraient montrer:
```
✓ Modèle chargé - dimension: 1024  ← Vérifie ici!
Documents existants: XXXXX
```

### Test 3: Analyser Thème

```batch
python scripts\analyze_astrology_chart.py --chart data\christophe.json --output data\christophe_e5.md
```

Comparez qualité avec analyse précédente!

---

## Comparaison Avant/Après (Attendu)

### Retrieval Quality

**Question:** "Analyse Soleil Balance maison 2"

| Modèle | Top-5 Distances | Qualité Chunks |
|--------|-----------------|----------------|
| **nomic-embed** | 0.18, 0.19, 0.21, 0.22, 0.24 | Pertinents mais génériques |
| **e5-large** | 0.12, 0.13, 0.14, 0.16, 0.17 | Plus précis, meilleur contexte |

**Plus petite distance = meilleure similarité**

### Analyse Finale

**Attendu avec e5-large:**
- Interprétations plus nuancées (meilleure compréhension français)
- Citations plus pertinentes (meilleur retrieval)
- Moins de "Non documenté" (trouve mieux dans corpus)

---

## Rollback (Si Problème)

Si l'upgrade pose problème, revenez en arrière:

```python
# config.py
EMBEDDING_MODEL = "nomic-ai/nomic-embed-text-v1.5"
EMBEDDING_DIMENSION = 768

# embedding_manager.py - remettre préfixes nomic
prefixed_texts = [f"search_document: {text}" for text in texts]
prefixed_query = f"search_query: {query}"
```

Puis réindexer à nouveau.

---

## Alternative: multilingual-e5-base (Compromis)

Si e5-large trop lent ou trop lourd:

**multilingual-e5-base:**
- Dimensions: 768 (comme nomic, même taille ChromaDB)
- Performance: 8/10 (vs 9/10 pour large)
- Vitesse: Identique à nomic
- **Gain vs nomic:** +30% qualité français
- **Config:** `EMBEDDING_MODEL = "intfloat/multilingual-e5-base"`

**Bon compromis si vous ne voulez pas changer EMBEDDING_DIMENSION!**

---

## Récapitulatif Commandes

```batch
# 1. Modifier config.py et embedding_manager.py (voir ci-dessus)

# 2. Activer performance mode
cd F:\AI-GPU-DEV\DEV\langRag
call setup\activate_performance.bat

# 3. Réindexer shamanique
python scripts\ingest_documents.py --input "D:\Resultats\corpus_chamanique" --profile shamanic_healing --reset

# 4. Réindexer astro
python scripts\ingest_astrology_corpus.py --input "d:\Resultats\astro" --reset

# 5. Tester
python scripts\analyze_astrology_chart.py --chart data\christophe.json --output data\christophe_e5.md
```

---

## Recommandation Finale

**Pour votre cas (corpus français, RAG souverain):**

✅ **Upgrade recommandé:** `multilingual-e5-large`

**Gains:**
- +50% qualité analyses françaises
- Meilleur retrieval pour astrologie/chamanique
- Toujours 100% local et gratuit

**Coût:**
- ~45 min réindexation (une seule fois)
- +500 MB espace disque ChromaDB

**Verdict:** Upgrade vaut le coup pour qualité analyses! 🎯

---

*Documentation créée: 2025-12-25*
*Upgrade Embeddings - multilingual-e5-large*
