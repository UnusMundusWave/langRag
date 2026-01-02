## Upgrade: Génération en 8 Sections (Fix Coupures)

### Problème Actuel

Les rapports se terminent abruptement car le LLM atteint `max_tokens=8192` avant de finir.

### Solution

Diviser la génération finale en **8 sections** de 4096 tokens chacune, puis les assembler.

**Capacité totale:** 8 × 4096 = **32,768 tokens** (~24,000 mots)

---

## Option 1: Patch Automatique (Recommandé)

```bash
# Exécuter le script de patch
python scripts/patch_astrology_sections.py

# Tester avec nouveau graphe
python scripts/analyze_astrology_chart.py --chart data/Christophe_1971-10-20.json --output data/christophe_full.md

```

Le script fait automatiquement:
1. Backup de `astrology_graph.py` → `astrology_graph.py.backup`
2. Injection des 8 fonctions de génération
3. Modification du workflow LangGraph
4. Ajout de la fonction d'assemblage

---

## Option 2: Patch Manuel

Si le script automatique échoue, voici comment faire manuellement:

### Étape 1: Ajouter les 8 fonctions

Ouvrir `src/graphs/profiles/astrology_graph.py` et **après** la fonction `_merge_interpretations()`, ajouter tout le contenu de `src/graphs/profiles/astrology_graph_sections.py` (ignorer la docstring du haut).

### Étape 2: Modifier le workflow

Dans `_build_graph()`, remplacer:

**AVANT:**
```python
workflow.add_node("merge", self._merge_interpretations)
workflow.add_node("generate", self._generate_analysis)

# Flow
workflow.set_entry_point("retrieve")
...
workflow.add_edge("merge", "generate")
workflow.add_edge("generate", END)
```

**APRÈS:**
```python
workflow.add_node("merge", self._merge_interpretations)

# Nodes de génération par section
workflow.add_node("generate_section_1", self._generate_section_1_vue_ensemble)
workflow.add_node("generate_section_2", self._generate_section_2_configurations)
workflow.add_node("generate_section_3", self._generate_section_3_planetes_personnelles)
workflow.add_node("generate_section_4", self._generate_section_4_planetes_transpersonnelles)
workflow.add_node("generate_section_5", self._generate_section_5_dynamiques_relationnelles)
workflow.add_node("generate_section_6", self._generate_section_6_secteurs_vie)
workflow.add_node("generate_section_7", self._generate_section_7_chemin_karmique)
workflow.add_node("generate_section_8", self._generate_section_8_synthese)
workflow.add_node("assemble_report", self._assemble_final_report)

# Flow avec 8 sections
workflow.set_entry_point("retrieve")
...
workflow.add_edge("merge", "generate_section_1")
workflow.add_edge("generate_section_1", "generate_section_2")
workflow.add_edge("generate_section_2", "generate_section_3")
workflow.add_edge("generate_section_3", "generate_section_4")
workflow.add_edge("generate_section_4", "generate_section_5")
workflow.add_edge("generate_section_5", "generate_section_6")
workflow.add_edge("generate_section_6", "generate_section_7")
workflow.add_edge("generate_section_7", "generate_section_8")
workflow.add_edge("generate_section_8", "assemble_report")
workflow.add_edge("assemble_report", END)
```

### Étape 3: Ajouter import datetime

En haut du fichier, ajouter:
```python
from datetime import datetime
```

---

## Architecture Finale

```
... → merge
        ↓
    generate_section_1 (Vue d'ensemble) [4096 tokens max]
        ↓
    generate_section_2 (Configurations majeures) [4096 tokens]
        ↓
    generate_section_3 (Planètes personnelles) [4096 tokens]
        ↓
    generate_section_4 (Planètes transpersonnelles) [4096 tokens]
        ↓
    generate_section_5 (Dynamiques relationnelles) [4096 tokens]
        ↓
    generate_section_6 (Secteurs de vie) [4096 tokens]
        ↓
    generate_section_7 (Chemin karmique) [4096 tokens]
        ↓
    generate_section_8 (Synthèse & conseils) [4096 tokens]
        ↓
    assemble_report (Fusion toutes sections)
        ↓
    END
```

---

## Avantages

✅ **Pas de coupure** - Chaque section < 4096 tokens
✅ **4× plus long** - 32,768 tokens total vs 8,192 avant
✅ **Plus détaillé** - Chaque section peut être exhaustive
✅ **Meilleur contrôle** - Prompts spécialisés par section
✅ **Modulaire** - Facile de regénérer juste une section si besoin

---

## Test

Après patch, tester avec:

```bash
python scripts/analyze_astrology_chart.py \
  --chart data/Christophe_1971-10-20.json \
  --output data/christophe_8sections.md \
  --verbose
```

**Temps estimé:** ~15-20 minutes (8 générations + assemblage)

**Taille attendue:** ~20,000-30,000 mots (vs ~6,000 avant)

---

## Rollback

Si problème, restaurer backup:

```bash
cp src/graphs/profiles/astrology_graph.py.backup src/graphs/profiles/astrology_graph.py
```

---

*Documentation générée: 2025-12-26*
