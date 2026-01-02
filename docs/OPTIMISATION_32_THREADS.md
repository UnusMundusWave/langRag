# Optimisation 32 Threads - Ryzen AI Max+ 395

## Vue d'Ensemble

**Système**: GMKtec EVO X2
- **CPU**: AMD Ryzen AI Max+ 395
- **Cores physiques**: 16
- **Threads logiques**: 32 (SMT activé)
- **RAM**: 64-128GB unifiée

**Problème Initial**: Seulement 16 threads utilisés lors de l'ingestion
**Solution**: Configuration PyTorch + Variables environnement pour forcer 32 threads

---

## Modifications Effectuées

### 1. Configuration (`config/config.py`)

```python
EMBEDDING_BATCH_SIZE: int = 64  # Augmenté de 32 à 64 pour 32 threads
EMBEDDING_NUM_WORKERS: int = 32  # Nouveau paramètre
```

**Calcul optimal**:
- Batch size = 2 × nombre de threads
- 32 threads × 2 = 64 batch size
- Équilibre charge CPU / RAM

### 2. Embedding Manager (`src/core/embedding_manager.py`)

```python
import torch
torch.set_num_threads(config.EMBEDDING_NUM_WORKERS)  # Force 32 threads
logger.info(f"PyTorch threads: {torch.get_num_threads()}")
```

**Impact**:
- Force PyTorch à utiliser 32 threads CPU
- Appliqué au chargement du modèle
- Valable pour toute la session

### 3. Variables Environnement (`setup/activate_performance.bat`)

```batch
set OMP_NUM_THREADS=32
set MKL_NUM_THREADS=32
set OPENBLAS_NUM_THREADS=32
set PYTORCH_NUM_THREADS=32
```

**Rôle**:
- Configure bibliothèques BLAS (backend PyTorch CPU)
- Maximise parallélisation opérations matricielles
- Désactive limitation automatique (OMP_DYNAMIC=FALSE)

---

## Utilisation

### Mode Standard (Ancien)

```batch
cd F:\AI-GPU-DEV\DEV\langRag
call venv_rag\Scripts\activate.bat
python scripts\ingest_documents.py --input "D:\..." --profile shamanic_healing
```

**Résultat**: ~16 threads utilisés

### Mode Performance (Nouveau) ⭐

```batch
cd F:\AI-GPU-DEV\DEV\langRag
call setup\activate_performance.bat
python scripts\ingest_documents.py --input "D:\..." --profile shamanic_healing
```

**Résultat**: **32 threads utilisés**

---

## Validation Performance

### 1. Monitoring CPU (Task Manager)

**Avant optimisation**:
- ~16 graphes CPU actifs
- Utilisation CPU: ~50-60%
- Temps ingestion 1500 chunks: ~3.5 minutes

**Après optimisation** (attendu):
- **32 graphes CPU actifs**
- Utilisation CPU: **80-95%**
- Temps ingestion 1500 chunks: **~2 minutes** (gain 40%)

### 2. Logs Système

Au démarrage, vérifier dans les logs:

```
Workers: 32 threads
PyTorch threads: 32
Embedding 100 documents (batch_size=64, workers=32)...
```

### 3. Vérification Programmatique

```python
import torch
print(f"PyTorch threads: {torch.get_num_threads()}")  # Devrait afficher: 32
```

---

## Gains Attendus

| Métrique | Avant (16 threads) | Après (32 threads) | Gain |
|----------|-------------------|-------------------|------|
| **Threads actifs** | 16 | 32 | +100% |
| **CPU usage** | 50-60% | 80-95% | +50% |
| **Vitesse ingestion** | 3.5 min/1500 chunks | ~2 min/1500 chunks | **-40%** |
| **Temps embedding** | ~0.8s/batch | ~0.4s/batch | **-50%** |

---

## Limitations et Notes

### 1. SMT (Simultaneous Multithreading)

- **Cores physiques**: 16
- **Threads logiques**: 32
- **Performance réelle**: +40-60% (pas +100%) car threads partagent ressources

**Attendu**: Gain **40-50%** en pratique (vs théorique 100%)

### 2. Goulots d'Étranglement

**Non affectés par optimisation threads**:
- I/O disque (lecture fichiers)
- ChromaDB write (persistance)
- Network (LM Studio API)

**Optimisations complémentaires possibles**:
- SSD NVMe pour I/O
- Batch ChromaDB writes plus grands
- Cache embeddings

### 3. RAM

**Consommation mémoire augmentée**:
- Batch size: 32 → 64
- 32 workers parallèles
- **Impact**: +500MB RAM environ (négligeable avec 64-128GB)

---

## Troubleshooting

### Problème: Toujours 16 Threads Actifs

**Solutions**:
1. Vérifier variables environnement:
   ```batch
   echo %OMP_NUM_THREADS%  # Devrait afficher: 32
   echo %PYTORCH_NUM_THREADS%  # Devrait afficher: 32
   ```

2. Relancer session complète:
   ```batch
   # Fermer terminal
   # Rouvrir nouveau terminal
   cd F:\AI-GPU-DEV\DEV\langRag
   call setup\activate_performance.bat
   ```

3. Vérifier logs PyTorch:
   - Chercher "PyTorch threads: 32" au démarrage

### Problème: CPU Usage Toujours ~50%

**Cause possible**: Goulot I/O ou ChromaDB

**Diagnostic**:
- Vérifier Task Manager → Disk usage
- Si Disk à 100% → I/O limite (pas CPU)
- Attendre fin write ChromaDB (batch complet)

---

## Tests Benchmark

### Test 1: Ingestion 1500 Chunks

```batch
# Avant optimisation
python scripts\ingest_documents.py --input "D:\Resultats\corpus_chamanique" --profile shamanic_healing
# Temps: ~3.5 minutes

# Après optimisation
call setup\activate_performance.bat
python scripts\ingest_documents.py --input "D:\Resultats\corpus_chamanique" --profile shamanic_healing --reset
# Temps attendu: ~2 minutes
```

### Test 2: Analyse Corpus

```batch
call setup\activate_performance.bat
python scripts\analyze_shamanic_records.py --corpus "D:\Resultats\corpus_chamanique"
# Temps attendu: -30% vs avant (40 chunks × 2 requêtes)
```

---

## Références

- **PyTorch Threading**: https://pytorch.org/docs/stable/notes/cpu_threading_torchscript_inference.html
- **OpenMP**: https://www.openmp.org/spec-html/5.0/openmpse53.html
- **AMD Ryzen Optimization**: https://www.amd.com/en/technologies/ryzen-ai

---

*Optimisation créée: 2025-12-25*
*Système: GMKtec EVO X2 - Ryzen AI Max+ 395 (16C/32T)*
