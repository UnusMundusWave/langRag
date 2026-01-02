# 🗂️ Gestion Documentaire LangRag

Guide d'utilisation des fonctionnalités de gestion des profils et documents.

## 📋 Table des Matières

1. [Vue d'ensemble](#vue-densemble)
2. [Interface Web](#interface-web)
3. [Script CLI](#script-cli)
4. [Cas d'usage](#cas-dusage)

---

## Vue d'ensemble

Le système de gestion documentaire permet de :

- ✅ **Créer/Supprimer des profils** sans modifier le code
- ✅ **Lister tous les documents** par profil
- ✅ **Migrer des documents** entre profils (sans ré-ingestion)
- ✅ **Supprimer des documents** spécifiques
- ✅ **Consulter des statistiques** par profil

### Architecture

```
Documents (DocStore)
    ↓
Parent Chunks (ChromaDB)
    ↓
Child Chunks (ChromaDB)
```

Chaque niveau contient un champ `metadata["profile"]` qui peut être modifié sans recalculer les embeddings.

---

## Interface Web

### Accès

```bash
python src/web/app.py
# Ouvrir http://127.0.0.1:7860
# Aller sur l'onglet "🗂️ Gestion Documentaire"
```

### Onglets disponibles

#### 📋 Profils

**Créer un profil**
1. Entrer le nom du nouveau profil (ex: `medical`)
2. Cliquer sur "Créer Profil"
3. Le profil est disponible immédiatement (session courante)

**Supprimer un profil**
1. Sélectionner le profil à supprimer
2. Cliquer sur "Supprimer Profil"
3. ⚠️ Les documents du profil sont conservés (seule la configuration est supprimée)

**Statistiques par profil**
- Nombre de documents
- Parent chunks
- Child chunks
- Total chunks

#### 📄 Documents

**Explorer les documents**
1. Filtrer par profil (ou "Tous")
2. Voir la liste des documents avec :
   - Doc ID
   - Source (nom du fichier)
   - Taille (nombre de caractères)

**Rafraîchir**
- Bouton "🔄 Rafraîchir Liste" pour actualiser

#### 🔄 Migration

**Migrer des documents entre profils**

⚠️ **Attention** : Cette opération modifie les métadonnées sans recalculer les embeddings (100x plus rapide qu'une ré-ingestion).

**Étapes :**
1. Sélectionner le **Profil Source** (ex: `generic`)
2. Sélectionner le **Profil Cible** (ex: `astrology`)
3. **Optionnel** : Spécifier des doc_ids (sinon tous les documents sont migrés)
   ```
   doc_001,doc_002,doc_003
   ```
4. Cliquer sur "🚀 Lancer Migration"
5. Suivre la progression en temps réel

**Que se passe-t-il ?**
- Parent chunks : `metadata["profile"]` mis à jour
- Child chunks : `metadata["profile"]` mis à jour
- DocStore : `metadata["profile"]` mis à jour
- ✅ Embeddings **réutilisés** (pas de recalcul)

**Durée estimée :**
- 47 documents : ~10-30 secondes
- 1000 documents : ~1-2 minutes

#### 🗑️ Suppression

**Supprimer des documents**

⚠️ **Danger** : Suppression définitive (chunks + DocStore).

**Étapes :**
1. Sélectionner le **Profil**
2. Entrer les **Doc IDs** à supprimer (obligatoire)
   ```
   doc_001,doc_002,doc_003
   ```
3. Cliquer sur "🗑️ Supprimer Documents"
4. Confirmer et suivre la progression

---

## Script CLI

### Installation

Le script est déjà inclus dans `scripts/migrate_profile.py`.

### Utilisation

#### Lister les documents d'un profil

```bash
python scripts/migrate_profile.py --list generic
```

**Sortie :**
```
Profile: generic
  Parent chunks: 82
  Child chunks: 62,325
  Unique doc_ids: 47
  DocStore documents: 47
  Total chunks: 62,407
```

#### Migrer tous les documents

```bash
# Avec backup (recommandé)
python scripts/migrate_profile.py \
    --from generic \
    --to astrology \
    --backup

# Sans backup (plus rapide)
python scripts/migrate_profile.py \
    --from generic \
    --to astrology
```

#### Migrer des documents spécifiques

```bash
python scripts/migrate_profile.py \
    --from generic \
    --to astrology \
    --doc-ids "doc_001,doc_002,doc_003" \
    --backup
```

#### Dry run (prévisualisation)

```bash
python scripts/migrate_profile.py \
    --from generic \
    --to astrology \
    --dry-run
```

**Sortie :**
```
DRY RUN: Would migrate the following chunks:
  [1] child_0001 - doc_id: doc_001
  [2] child_0002 - doc_id: doc_001
  ...
```

---

## Cas d'usage

### Scénario 1 : Réorganiser les documents

**Problème** : Vous avez ingéré 15 PDF dans le profil `generic`, mais ils devraient être dans `astrology`.

**Solution :**

**Via Web UI :**
1. Aller sur "🗂️ Gestion Documentaire" → "🔄 Migration"
2. Source : `generic`, Cible : `astrology`
3. Doc IDs : laisser vide (tous)
4. Cliquer sur "🚀 Lancer Migration"

**Via CLI :**
```bash
python scripts/migrate_profile.py \
    --from generic \
    --to astrology \
    --backup
```

**Résultat :**
- ✅ Migration en 10-30 secondes (vs 15-30 min en ré-ingestion)
- ✅ Embeddings conservés
- ✅ Backup créé (rollback possible)

---

### Scénario 2 : Créer un nouveau profil

**Problème** : Vous voulez un profil `medical` pour des documents médicaux.

**Solution :**

**Via Web UI :**
1. Aller sur "🗂️ Gestion Documentaire" → "📋 Profils"
2. Entrer `medical` dans "Nom du nouveau profil"
3. Cliquer sur "Créer Profil"

**Via Code (permanent) :**
1. Éditer `config/config.py`
2. Ajouter `"medical"` dans `AVAILABLE_PROFILES`
3. Redémarrer l'application

---

### Scénario 3 : Nettoyer des documents obsolètes

**Problème** : Vous avez des documents de test dans `generic` que vous voulez supprimer.

**Solution :**

**Via Web UI :**
1. Aller sur "🗂️ Gestion Documentaire" → "📄 Documents"
2. Filtrer par profil `generic`
3. Copier les Doc IDs des documents à supprimer
4. Aller sur "🗑️ Suppression"
5. Coller les Doc IDs et cliquer sur "🗑️ Supprimer Documents"

**Résultat :**
- ✅ Documents supprimés de ChromaDB (parent + child)
- ✅ Documents supprimés du DocStore
- ✅ Espace disque libéré

---

### Scénario 4 : Migrer seulement certains documents

**Problème** : Dans le profil `generic`, vous avez 100 documents, mais seulement 10 concernent l'astrologie.

**Solution :**

1. **Identifier les doc_ids** via l'onglet "📄 Documents"
2. **Copier les doc_ids** des 10 documents astrologiques
3. **Migrer** :
   - Source : `generic`
   - Cible : `astrology`
   - Doc IDs : `doc_001,doc_015,doc_023,...`

**Résultat :**
- ✅ Seulement les 10 documents spécifiés sont migrés
- ✅ Les 90 autres restent dans `generic`

---

## Statistiques et Monitoring

### Via Web UI

**Onglet "📋 Profils"** :
- Tableau avec tous les profils
- Nombre de documents, chunks par profil

**Onglet "⚙️ Admin & Statistiques"** :
- Statistiques globales de la base de données
- Monitoring CPU/GPU

### Via CLI

```bash
python scripts/migrate_profile.py --list generic
python scripts/migrate_profile.py --list astrology
```

---

## FAQ

### Q : La migration supprime-t-elle les documents source ?

**Non**. La migration **déplace** les documents en modifiant uniquement le champ `metadata["profile"]`. Les documents ne sont ni copiés ni dupliqués.

### Q : Puis-je annuler une migration ?

**Oui**, si vous avez créé un backup :
```bash
# Restaurer depuis le backup
cp -r data/backups/profile_migration_20251228_143052/chroma_db/* data/vectorstore/
cp -r data/backups/profile_migration_20251228_143052/docstore/* data/vectorstore/docstore/
```

### Q : Est-ce que la migration recalcule les embeddings ?

**Non**. C'est le principe de la "méthode 2" : les embeddings sont **réutilisés**, ce qui rend la migration 100x plus rapide qu'une ré-ingestion.

### Q : Pourquoi créer un profil via l'UI est "session courante uniquement" ?

Les profils créés via l'UI sont ajoutés en mémoire (dans `config.AVAILABLE_PROFILES`), mais pas sauvegardés sur disque. Pour une configuration permanente, éditez `config/config.py`.

### Q : Comment voir les doc_ids de mes documents ?

1. Via Web UI : Onglet "📄 Documents" (affiche les doc_ids)
2. Via CLI :
   ```bash
   ls data/vectorstore/docstore/*.json
   # Chaque fichier est nommé doc_<id>.json
   ```

---

## Limites et Avertissements

### Limites ChromaDB

- **Batch size max** : 5,461 items
- **Solution** : Le script découpe automatiquement en batches de 5,000

### Opérations dangereuses

⚠️ **Suppression de documents** : Irréversible (sauf si backup)
⚠️ **Migration sans backup** : Pas de rollback possible

### Performances

**Migration de 47 documents** :
- Avec backup : ~15-20 secondes
- Sans backup : ~10 secondes

**Migration de 100,000 chunks** :
- Avec backup : ~2-3 minutes
- Sans backup : ~1-2 minutes

---

## Support

**Problèmes ?**
1. Vérifier les logs : `logs/langrag.log`
2. Tester en dry-run : `--dry-run`
3. Créer un backup avant toute opération critique

**Bugs/Features ?**
- GitHub Issues : https://github.com/votre-repo/langrag/issues

---

## Changelog

### v3.0 (2025-12-28)
- ✅ Ajout interface web de gestion documentaire
- ✅ Script CLI de migration optimisée (méthode 2)
- ✅ Création/suppression de profils dynamique
- ✅ Navigation par profil dans l'explorateur de documents
- ✅ Statistiques détaillées par profil

---

**Développé avec ❤️ pour LangRag - Fully Local, Zero Cloud**
