# Statistiques d'Ingestion en Temps Réel

## Vue d'ensemble

L'interface web Gradio affiche maintenant des **statistiques détaillées** pendant l'ingestion pour suivre la progression et les performances.

## Statistiques Affichées

### 1. **Chargement Documents**
```
✅ 357 documents chargés | Taille totale: 1.23 MB | Moyenne: 3521 chars/doc | [2.5s]
```
- **Nombre de documents**: Total de pages/fichiers chargés
- **Taille totale**: Taille en MB du corpus
- **Moyenne chars/doc**: Taille moyenne par document
- **Temps écoulé**: Depuis le début de l'ingestion

### 2. **Analyse LLM**
```
✅ Analyse terminée: 512 tokens, type=technical, structure=hierarchical | Temps LLM: 3.2s | [5.7s]
```
- **Chunk size**: Tokens recommandés par le LLM
- **Type**: technical/narrative/hybrid/dense
- **Structure**: hierarchical/linear/fragmented/reference
- **Temps LLM**: Durée de l'analyse LLM seule
- **Temps total écoulé**: Depuis le début

### 3. **Splitting Hiérarchique**
```
✅ Parents: 245 | Children: 1832 | Ratio: 1:7.5 | Temps splitting: 1.2min | [2.5min]
```
- **Parents**: Nombre de parent chunks (grands contextes sémantiques)
- **Children**: Nombre de child chunks (petits chunks de retrieval)
- **Ratio**: Rapport parent:child (optimal: 1:3 à 1:10)
- **Temps splitting**: Durée SemanticChunker + RecursiveCharacterTextSplitter
- **Temps total écoulé**: Depuis le début

### 4. **Indexation Parents**
```
🔍 Indexation 245 parent chunks (0.89 MB)... | [2.6min]
✅ 245 parents indexés | Temps: 45.3s | [3.4min]
```
- **Nombre de chunks**: Total de parents à indexer
- **Taille**: MB de texte à encoder
- **Temps indexation**: Durée encoding + ajout ChromaDB
- **Temps total écoulé**: Depuis le début

### 5. **Indexation Children**
```
🔍 Indexation 1832 child chunks (2.34 MB)... | [3.5min]
✅ 1832 children indexés | Temps: 2.8min | [6.3min]
```
- **Nombre de chunks**: Total de children à indexer
- **Taille**: MB de texte à encoder
- **Temps indexation**: Durée encoding + ajout ChromaDB (batches de 5000)
- **Temps total écoulé**: Depuis le début

### 6. **DocStore**
```
✅ 357 documents ajoutés au DocStore | Temps: 0.5s | [6.8min]
```
- **Nombre de documents**: Total de documents full-text stockés
- **Temps DocStore**: Durée écriture JSON sur disque
- **Temps total écoulé**: Depuis le début

### 7. **Résumé Final**
```
================================================================================
🎉 INGESTION TERMINÉE AVEC SUCCÈS!
================================================================================
📊 Documents traités: 357 (1.23 MB)
📦 Parent chunks: 245 | Child chunks: 1832 | Ratio: 1:7.5
⏱️  Temps total: 6.8min
   - LLM Analysis: 3.2s
   - Splitting: 1.2min
   - Index parents: 45.3s
   - Index children: 2.8min
   - DocStore: 0.5s
🚀 Throughput: 0.9 docs/sec | 0.18 MB/min
================================================================================
```

## Métriques de Performance

### CPU vs GPU (Ryzen AI Max+ 395)

| Opération | CPU (32 threads) | GPU (ROCm) | Gain |
|-----------|------------------|------------|------|
| SemanticChunker | ~2-3 min | **~30s** | **4-6x** |
| Embedding parents | ~2-3 min | **~45s** | **3-4x** |
| Embedding children | ~8-10 min | **~2.8min** | **3x** |
| **Total (357 docs)** | **~15 min** | **~6.8 min** | **~2.2x** |

### Throughput Typique

- **Documents/sec**: 0.5 - 1.5 (dépend de la taille)
- **MB/min**: 0.1 - 0.5 (dépend du nombre de chunks)
- **Chunks/min**: 200 - 400 (avec GPU)

## Format d'Affichage du Temps

```python
def format_time(seconds):
    if seconds < 60:
        return f"{seconds:.1f}s"     # Ex: 3.2s
    elif seconds < 3600:
        return f"{seconds/60:.1f}min" # Ex: 2.5min
    else:
        return f"{seconds/3600:.1f}h" # Ex: 1.2h
```

## Utilisation dans l'Interface

### Tab 3: Knowledge Base Ingestion

1. **Sélectionner répertoire**: `d:\Resultats\astro`
2. **Choisir profil**: `astrology`
3. **Reset Database** (optionnel): Cocher pour supprimer données existantes
4. **Cliquer "Run Ingestion"**

### Affichage en Temps Réel

Les statistiques s'affichent ligne par ligne grâce à `yield` dans Gradio:
- ✅ Chaque étape affiche sa progression
- 🕐 Temps écoulé entre `[crochets]`
- 📊 Taille/nombre/ratio affichés pour contexte
- 🚀 Résumé final avec breakdown par phase

## Détection Automatique GPU

L'interface détecte automatiquement le device utilisé:

```
INFO:src.core.embedding_manager:Device: cuda
```

Si GPU détecté, les embeddings sont **3-5x plus rapides** que CPU.

## Estimation Temps Restant (Future)

**Actuellement**: Temps écoulé affiché à chaque étape

**Améliorations futures possibles**:
- Estimer temps restant basé sur progression (ex: batch 15/100 → ETA 5min)
- Afficher barre de progression avec pourcentage
- Prédire temps total basé sur taille corpus

## Logs Techniques

Les logs détaillés restent disponibles dans le terminal:

```
INFO:src.ingestion.adaptive_splitter:Hierarchical splitting 357 doc(s) (child config: 1600 chars)
INFO:src.ingestion.adaptive_splitter:Generating parent chunks with SemanticChunker...
Batches: 100%|█████████████████████████████| 28/28 [00:30<00:00, 1.11s/it]
```

Ces logs techniques sont **en plus** des statistiques user-friendly dans Gradio.

## Fichier Modifié

**`src/web/app.py`**: Fonction `run_ingestion()` (lignes 319-491)

### Changements:
- Ajout tracking temps (`time.time()`)
- Calcul tailles corpus/chunks
- Ratio parent:child
- Temps par phase (LLM, splitting, indexing, docstore)
- Résumé final avec throughput

### Compatibilité:
- ✅ Fonctionne avec ingestion CPU et GPU
- ✅ Streaming via `yield` (pas de blocage UI)
- ✅ Gestion erreurs préservée
- ✅ Fallback LLM analysis conservé

---

**Créé**: 2024-12-28
**Version**: v1.0
**Device**: CPU (32 threads) ou GPU ROCm (AMD Radeon 8060S)
