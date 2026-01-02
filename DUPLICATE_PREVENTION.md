# 🔄 Système de Prévention des Doublons

Guide complet du nouveau système anti-doublons dans LangRag.

---

## 🎯 Problème Résolu

### Avant (Système avec Doublons)

```python
# Génération doc_id avec UUID aléatoire
unique_id = f"doc_{hash(source)}_{page}_{uuid.uuid4().hex[:8]}"
```

**Résultat**: Même fichier ingéré 2 fois = 2 doc_ids différents = DOUBLONS

**Votre cas**:
- 15 fichiers sources
- 47 documents dans DocStore
- **Ratio de duplication: ~3x** (beaucoup de fichiers ingérés 2-4 fois)

### Après (Système Sans Doublons)

```python
# Génération doc_id DÉTERMINISTE basée sur hash du contenu
content_hash = hashlib.sha256(
    (doc.page_content + source).encode('utf-8')
).hexdigest()[:16]

unique_id = f"doc_{hash(source)}_{page}_{content_hash}"
```

**Résultat**: Même fichier = toujours même doc_id = **AUCUN DOUBLON**

---

## ✅ Améliorations Implémentées

### 1. **Doc_ID Déterministe**

**Avant:**
```
doc_-2608604072187088850_0_4f701028  # UUID aléatoire
doc_-2608604072187088850_0_583b7575  # Même fichier, UUID différent
doc_-2608604072187088850_0_95a296bd  # Même fichier, UUID différent
```

**Après:**
```
doc_-2608604072187088850_0_a3f2e9b1c4d5e6f7  # Hash du contenu
doc_-2608604072187088850_0_a3f2e9b1c4d5e6f7  # Même fichier = même hash
```

### 2. **Détection Automatique**

Avant chaque ingestion, le système :
1. Génère les doc_ids déterministes
2. Vérifie dans le DocStore si ces doc_ids existent déjà
3. Filtre les doublons automatiquement (si `skip_duplicates=True`)

### 3. **Option Skip Duplicates dans l'UI**

**Nouvelle checkbox** dans l'onglet "📚 Ingestion Corpus" :

```
☑ Skip Duplicates (Évite ré-ingestion des mêmes fichiers)
```

- **Activée par défaut** (recommandé)
- Désactivez pour forcer la ré-ingestion

### 4. **Script de Nettoyage**

Nouveau script pour nettoyer la base existante :

```bash
python scripts/clean_duplicates.py --backup
```

---

## 📖 Utilisation

### Nouvelle Ingestion (Éviter les Doublons Futurs)

**Via Web UI:**

1. Aller sur "📚 Ingestion Corpus"
2. Vérifier que **"Skip Duplicates"** est coché ✅
3. Lancer l'ingestion normalement

**Résultat:**
```
✅ doc_id déterministes générés (évite doublons futurs)
✅ Aucun doublon détecté - tous les 15 documents sont nouveaux
```

**Si doublons détectés:**
```
⚠️  Doublons détectés: 10 documents existent déjà
   - Nouveaux documents: 5
   - Doublons ignorés: 10
✅ 5 documents à ingérer (après filtrage doublons)
```

### Nettoyer les Doublons Existants

#### Option 1: Script CLI (Recommandé)

```bash
# Dry run (prévisualiser ce qui sera supprimé)
python scripts/clean_duplicates.py --dry-run

# Nettoyage avec backup (RECOMMANDÉ)
python scripts/clean_duplicates.py --backup

# Nettoyer seulement un profil
python scripts/clean_duplicates.py --profile astrology --backup
```

**Exemple de sortie:**
```
=== Duplicate Cleanup Starting ===
Found 47 total documents in DocStore
Found 15 sources with duplicates
Total duplicate documents: 47

DUPLICATE SUMMARY
============================================================

ASTROLOGY Understanding the Zodiac Si... (Z-Library).md
  Copies: 8
    - doc_-2608604072187088850_0_4f701028...
    - doc_-2608604072187088850_0_583b7575...
    - ... (keeping first, deleting 7)

Linda Goodmans Sun Signs...
  Copies: 3
    - doc_-7510939368685606299_0_724fbfb7...
    - doc_-7510939368685606299_0_d4b5e73d...
    - ... (keeping first, deleting 2)

...

Total duplicate documents: 47
Will keep: 15 (one per unique source)
Will delete: 32

Proceed with cleanup? (yes/no): yes

🧹 Cleaning duplicates...

CLEANUP SUMMARY
============================================================
Documents Deleted: 32
Parent Chunks Deleted: ~65 (estimation)
Child Chunks Deleted: ~50,000 (estimation)
Total Chunks Deleted: ~50,065

✅ Cleanup complete!
💾 Backup available at: data/backups/clean_duplicates_20251228_153045
```

#### Option 2: Manuelle via UI

1. Aller sur "🗂️ Gestion Documentaire" → "📄 Documents"
2. Identifier les doublons (même source, tailles identiques)
3. Copier les doc_ids des doublons
4. Aller sur "🗑️ Suppression"
5. Coller les doc_ids et supprimer

---

## 🔬 Détails Techniques

### Algorithme de Génération doc_id

```python
import hashlib

# 1. Concaténer contenu + source
combined = doc.page_content + source_path

# 2. Hash SHA-256
full_hash = hashlib.sha256(combined.encode('utf-8')).hexdigest()

# 3. Tronquer à 16 caractères (assez unique pour éviter collisions)
content_hash = full_hash[:16]

# 4. Générer doc_id déterministe
doc_id = f"doc_{hash(source)}_{page}_{content_hash}"
```

**Propriétés:**
- ✅ Même contenu + même source = toujours même doc_id
- ✅ Contenu différent = doc_id différent (évite collisions)
- ✅ 16 caractères hex = 2^64 possibilités (collision quasi-impossible)

### Vérification de Doublons

```python
def check_for_duplicates(documents, profile):
    # 1. Scanner tous les doc_ids existants dans DocStore
    existing_docs_map = {}
    for json_file in docstore.storage_dir.glob("*.json"):
        doc_data = json.load(open(json_file))
        existing_docs_map[doc_data['doc_id']] = doc_data

    # 2. Comparer avec nouveaux documents
    for doc in documents:
        if doc.metadata['doc_id'] in existing_docs_map:
            # DOUBLON DÉTECTÉ
            existing_doc_ids.append(doc.metadata['doc_id'])
        else:
            # NOUVEAU DOCUMENT
            new_doc_ids.append(doc.metadata['doc_id'])

    return {
        "existing_doc_ids": existing_doc_ids,
        "new_doc_ids": new_doc_ids,
        "duplicate_count": len(existing_doc_ids)
    }
```

### Nettoyage de Doublons

**Stratégie:** Garder le premier, supprimer les autres

```python
# 1. Grouper par source
docs_by_source = group_by_source(all_documents)

# 2. Pour chaque source avec doublons
for source, docs in docs_by_source.items():
    if len(docs) > 1:
        # Trier par doc_id (alphabétique)
        docs_sorted = sorted(docs, key=lambda d: d['doc_id'])

        # Garder le premier
        keep = docs_sorted[0]

        # Supprimer les autres
        for doc in docs_sorted[1:]:
            delete_from_docstore(doc.doc_id)
            delete_from_vectorstore(doc.doc_id)
```

---

## 📊 Impact sur Votre Base

### État Actuel (Avant Nettoyage)

```
Documents: 47
Sources uniques: ~15
Doublons: ~32 (68%)

Parent Chunks: 82
Child Chunks: 62,325
Total Chunks: 62,407
```

### Après Nettoyage

```
Documents: 15 (32 supprimés)
Sources uniques: 15
Doublons: 0 (0%)

Parent Chunks: ~27 (55 supprimés)
Child Chunks: ~20,775 (41,550 supprimés)
Total Chunks: ~20,802 (66% de réduction)
```

### Gains

- ✅ **Espace disque**: ~66% libéré
- ✅ **Temps de recherche**: Plus rapide (moins de chunks à scanner)
- ✅ **Cohérence**: Pas de résultats redondants dans les requêtes
- ✅ **Ingestions futures**: Automatiquement sans doublons

---

## ⚠️ Précautions

### Backup Obligatoire

Avant tout nettoyage :

```bash
# TOUJOURS faire un backup
python scripts/clean_duplicates.py --backup
```

Le backup est créé dans `data/backups/clean_duplicates_<timestamp>/`

### Rollback en Cas d'Erreur

```bash
# Restaurer le backup
cp -r data/backups/clean_duplicates_20251228_153045/chroma_db/* data/vectorstore/
cp -r data/backups/clean_duplicates_20251228_153045/docstore/* data/vectorstore/docstore/
```

### Test avec Dry-Run

```bash
# Prévisualiser SANS supprimer
python scripts/clean_duplicates.py --dry-run

# Vérifier la sortie avant de lancer pour de vrai
python scripts/clean_duplicates.py --backup
```

---

## 🔍 FAQ

### Q: Est-ce que mes doublons actuels seront automatiquement supprimés ?

**Non**. Les doublons existants restent dans la base jusqu'à ce que vous lanciez le script de nettoyage :

```bash
python scripts/clean_duplicates.py --backup
```

### Q: Comment identifier manuellement les doublons ?

Via l'UI "🗂️ Gestion Documentaire" → "📄 Documents" :
- Même `Source` (nom du fichier)
- Même `Taille` (nombre de caractères)
- Différents `Doc ID`

### Q: Que se passe-t-il si je désactive "Skip Duplicates" ?

L'ingestion fonctionne comme avant (peut créer des doublons), MAIS :
- Les doc_ids restent **déterministes**
- Si vous ré-ingérez le même fichier sans avoir supprimé l'ancien, le nouveau **ÉCRASERA** l'ancien (même doc_id)

### Q: Est-ce que le hash change si je modifie un caractère dans le fichier ?

**Oui**. Le hash SHA-256 est sensible à chaque byte :
- Fichier original → hash `a3f2e9b1c4d5e6f7`
- Fichier modifié (1 char) → hash `b8d4f2a7e1c3d9e5`
- Résultat : **2 doc_ids différents** (correct, car contenus différents)

### Q: Le script de nettoyage supprime-t-il les chunks aussi ?

**Oui**. Pour chaque document supprimé, le script supprime :
- ✅ Le document du DocStore
- ✅ Tous les parent chunks associés (ChromaDB)
- ✅ Tous les child chunks associés (ChromaDB)

### Q: Combien de temps prend le nettoyage ?

Pour 47 documents avec ~32 doublons :
- Scan/détection : ~1-2 secondes
- Nettoyage : ~5-10 secondes
- **Total : ~10-15 secondes**

---

## 🚀 Prochaines Étapes

### 1. Nettoyer Votre Base Actuelle

```bash
# Étape 1: Dry run pour prévisualiser
python scripts/clean_duplicates.py --dry-run

# Étape 2: Nettoyage avec backup
python scripts/clean_duplicates.py --backup

# Étape 3: Vérifier le résultat
python scripts/migrate_profile.py --list astrology
```

### 2. Tester la Nouvelle Ingestion

```bash
# Lancer l'application
python src/web/app.py

# Aller sur "📚 Ingestion Corpus"
# Vérifier que "Skip Duplicates" est coché
# Lancer une ingestion de test
```

### 3. Vérifier Aucun Doublon

```bash
# Vérifier la liste des documents
# UI: "🗂️ Gestion Documentaire" → "📄 Documents"
# Chaque source ne doit apparaître qu'UNE SEULE fois
```

---

## 📝 Changelog

### v3.1 (2025-12-28)
- ✅ Doc_ID déterministe (basé sur hash SHA-256 du contenu)
- ✅ Détection automatique de doublons avant ingestion
- ✅ Checkbox "Skip Duplicates" dans l'UI (activée par défaut)
- ✅ Script `clean_duplicates.py` pour nettoyer la base existante
- ✅ Backup automatique avant nettoyage
- ✅ Dry-run mode pour prévisualiser les suppressions

---

**Développé avec ❤️ pour LangRag - Zero Duplicates, Maximum Efficiency**
