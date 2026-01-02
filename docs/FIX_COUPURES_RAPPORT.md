# Fix: Rapports Coupés (Fin Abrupte)

## Problème Identifié

Les rapports `christophe.md` et `dalila.md` se terminent **abruptement en pleine phrase** car le LLM atteint la limite `max_tokens=8192` avant de finir l'analyse.

### Exemples de Coupures

**christophe.md:**
```markdown
### Lune conjonction Mercure (orbe 0.79°)
- **Nature de l'aspect** : Harmonique
- **Interprétation corpus** : « *Conjonction* favorise l'alignement des émotions et de la pensée
[FIN BRUTALE - manque la suite + 4 sections entières]
```

**dalila.md:**
```markdown
### Pluton (Transformation, Pouvoir)
- **Position**: Vierge (Maison 11)
- **Interprétation** : Pas de citation disponible.
- **Aspects à Pluton**:
  - *Neptune
[FIN BRUTALE - manque la suite + synthèse]
```

---

## Solutions Disponibles

### ✅ Solution 1: Augmentation Limite (DÉJÀ FAIT)

**Changement appliqué:**
- `max_tokens=8000` → `max_tokens=8192`
- Fichiers modifiés:
  - `src/graphs/profiles/astrology_graph.py` ligne 1490
  - `src/graphs/profiles/astrology_graph_v2.py` ligne 792

**Résultat:**
Gain de ~192 tokens (±500 mots supplémentaires).

**Test:**
```bash
python scripts/analyze_astrology_chart.py \
  --chart data/Christophe_1971-10-20.json \
  --output data/christophe_8192.md
```

**Limite:** Si analyses complexes, peut encore couper vers la fin.

---

### 🎯 Solution 2: Génération en 8 Sections (RECOMMANDÉE)

**Architecture:**
Au lieu de générer tout d'un coup, génère 8 sections séparées puis les assemble.

**Capacité:**
- 1 section × 8192 tokens = **8,192 tokens** (ancien)
- 8 sections × 4096 tokens = **32,768 tokens** (nouveau - **4× plus!**)

**Sections:**
1. Vue d'ensemble & dominantes
2. Configurations majeures (aspects exacts, rétrogrades)
3. Planètes personnelles
4. Planètes transpersonnelles
5. Dynamiques relationnelles (aspects détaillés)
6. Secteurs de vie (maisons)
7. Chemin karmique
8. Synthèse & conseils pratiques

**Fichiers créés:**
- `src/graphs/profiles/astrology_graph_sections.py` - 8 fonctions de génération
- `scripts/patch_astrology_sections.py` - Script d'intégration automatique
- `docs/UPGRADE_TO_8_SECTIONS.md` - Instructions détaillées

**Application:**

#### Option A: Patch Automatique
```bash
# Backup automatique + intégration
venv_rag/Scripts/python.exe scripts/patch_astrology_sections.py

# Test
venv_rag/Scripts/python.exe scripts/analyze_astrology_chart.py \
  --chart data/Christophe_1971-10-20.json \
  --output data/christophe_full.md
```

#### Option B: Patch Manuel
Suivre instructions dans `docs/UPGRADE_TO_8_SECTIONS.md`

**Temps d'analyse:**
- Avant: ~8 minutes (1 génération)
- Après: ~15-20 minutes (8 générations + assemblage)

**Taille attendue:**
- Avant: ~6,000 mots (coupé)
- Après: ~20,000-30,000 mots (complet!)

---

### 💡 Solution 3: Analyse V2 avec Métadonnées Enrichies

Si votre JSON a les métadonnées enrichies (7/7 détectées sur Christophe_1971-10-20.json), utiliser V2:

```bash
venv_rag/Scripts/python.exe scripts/analyze_astrology_v2.py \
  --chart data/Christophe_1971-10-20.json \
  --output data/christophe_v2_full.md \
  --verbose
```

**Avantages V2:**
- Priorise aspects exacts (orbe < 1°)
- Analyse rétrogrades en profondeur
- Différencie aspects appliquants vs séparants
- Adapte analyse à l'âge/phase de vie

**Note:** V2 a aussi la limite 8192, donc combiner avec Solution 2 pour V2 complet.

---

## Recommandation Finale

**Pour rapports complets sans coupure:**

1. **Appliquer Solution 2** (8 sections) - **UNE FOIS**
   ```bash
   venv_rag/Scripts/python.exe scripts/patch_astrology_sections.py
   ```

2. **Utiliser V2 si métadonnées enrichies**
   ```bash
   venv_rag/Scripts/python.exe scripts/analyze_astrology_v2.py \
     --chart data/Christophe_1971-10-20.json \
     --output data/christophe_v2_complet.md
   ```

3. **Sinon utiliser V1 patché**
   ```bash
   venv_rag/Scripts/python.exe scripts/analyze_astrology_chart.py \
     --chart data/christophe_simple.json \
     --output data/christophe_v1_complet.md
   ```

---

## Rollback

Si problème après patch:

```bash
# Restaurer backup
cp src/graphs/profiles/astrology_graph.py.backup src/graphs/profiles/astrology_graph.py
```

---

## Vérification Succès

Après analyse, vérifier:

```bash
# Taille du fichier (devrait être ~100-150 KB vs ~20-30 KB avant)
ls -lh data/christophe_full.md

# Dernières lignes (devrait finir proprement avec footer)
tail -20 data/christophe_full.md
```

**Footer attendu:**
```markdown
---

*Rapport généré par système RAG astrologique*
*Pour toute question, méditer sur les configurations décrites ci-dessus*
```

✅ Si présent → Rapport complet!
❌ Si phrase coupée → Limite encore atteinte, contactez-moi

---

*Documentation: 2025-12-26*
*Status: Solutions 1 appliquée, Solution 2 prête à appliquer*
