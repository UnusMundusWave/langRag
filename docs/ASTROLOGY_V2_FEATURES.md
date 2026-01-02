# Astrology Graph V2 - Enhanced Metadata Features

## Vue d'Ensemble

**Version:** V2 (métadonnées enrichies)
**Status:** ✅ Implémentation complète
**Date:** 2025-12-26

L'AstrologyGraphV2 exploite les métadonnées enrichies des JSON astrologiques pour fournir des analyses plus précises et contextualisées.

---

## Métadonnées Enrichies Exploitées

### 1. Planètes Rétrogrades (`retrograde: true/false`)

**Champ JSON:**
```json
{
  "planets": {
    "Saturne": {
      "sign": "Gémeaux",
      "house": 9,
      "retrograde": true  // ← Métadonnée enrichie
    }
  }
}
```

**Exploitation V2:**
- Node dédié: `_extract_retrogrades()`
- Focus sur significations karmiques, introspection, révision
- Extraction LLM spécialisée sur corpus rétrogradation

**Exemple détecté (Christophe_1971-10-20.json):**
- Saturne ℞ en Gémeaux (Maison 9)
- Noeud_Nord ℞ en Verseau (Maison 5)
- Chiron ℞ en Bélier (Maison 8)

---

### 2. Aspects Exacts vs Normaux (`priority: "exact"/"normal"`)

**Champ JSON:**
```json
{
  "aspects": [
    {
      "planet1": "Jupiter",
      "planet2": "Saturne",
      "aspect_type": "opposition",
      "orb": 0.73,
      "priority": "exact"  // ← orbe < 1° = aspect exact
    }
  ]
}
```

**Exploitation V2:**
- Node dédié: `_extract_aspects_exact()`
- Priorisation des aspects les plus puissants (orbe < 1°)
- Marquage visuel: ⭐ EXACT dans les prompts LLM
- Analyse approfondie des configurations structurantes

**Exemple détecté:**
- 3 aspects exacts (orbe < 1°)
- 13 aspects normaux

---

### 3. Aspects Appliquants vs Séparants (`applying: true/false`)

**Champ JSON:**
```json
{
  "aspects": [
    {
      "planet1": "Lune",
      "planet2": "Mercure",
      "aspect_type": "conjonction",
      "orb": 0.79,
      "applying": false  // ← Aspect séparant (déjà formé)
    }
  ]
}
```

**Exploitation V2:**
- Node dédié: `_extract_aspects_applying()`
- Focus sur énergies croissantes (applying = true)
- Interprétation timing: potentiel futur vs énergie passée
- Conseils pratiques basés sur la direction de l'aspect

**Exemple détecté:**
- 6 aspects appliquants (énergies croissantes)
- 10 aspects séparants (énergies décroissantes)

---

### 4. Contexte Temporel (`context: {age_actuel, phase_vie}`)

**Champ JSON:**
```json
{
  "birth_data": {
    "context": {
      "age_actuel": 54,
      "phase_vie": "adulte",
      "transits_actuels": []
    }
  }
}
```

**Exploitation V2:**
- Detection dans: `_enrich_metadata()`
- Adaptation dans: `_generate_contextual_analysis()`
- System prompt dynamique:
  ```
  CONTEXTE TEMPOREL:
  - Âge actuel: 54 ans
  - Phase de vie: adulte

  ADAPTE ton analyse à cette phase de vie (défis, opportunités, transits pertinents).
  ```

**Phases supportées:**
- `"enfant"` (0-12 ans) - Focus développement, famille
- `"adolescent"` (13-17 ans) - Focus identité, autonomie
- `"jeune_adulte"` (18-35 ans) - Focus carrière, relations
- `"adulte"` (36-65 ans) - Focus réalisation, maturité
- `"senior"` (65+ ans) - Focus bilan, transmission

---

### 5. Maisons Interceptées (`intercepted: true/false`)

**Champ JSON:**
```json
{
  "houses": {
    "1": {
      "sign": "Vierge",
      "cusp_degree": 17.43,
      "intercepted": false  // ← Maison non interceptée
    }
  }
}
```

**Exploitation V2:**
- Marquage visuel dans `_extract_houses()`: `[Interceptée]`
- Analyse spécifique pour maisons interceptées:
  - Énergie bloquée ou retardée
  - Nécessité développement conscient
  - Potentiel latent important

---

### 6. Dominantes Pré-calculées (`dominants: {stelliums, conjunctions_importantes, notes}`)

**Champ JSON:**
```json
{
  "chart_elements": {
    "dominants": {
      "stelliums": [
        {
          "planets": ["Lune", "Mercure", "Vénus"],
          "sign": "Scorpion",
          "house": 2
        }
      ],
      "conjunctions_importantes": [],
      "notes": ["Forte dominante Eau", "Modalité Fixe"]
    }
  }
}
```

**Exploitation V2:**
- Node dédié: `_extract_dominants()`
- Utilisation stelliums pré-calculés (pas de re-détection)
- Focus sur configurations majeures
- Analyse éléments/modalités dominants

---

### 7. Question Structurée (objet vs string)

**Champ JSON:**
```json
{
  "question": {
    "main": "Analyse complète",
    "focus_areas": ["carrière", "relations"],
    "priorities": ["aspects_exact", "retrogrades"],
    "depth": "standard"  // "quick" | "standard" | "deep"
  }
}
```

**Exploitation V2:**
- Parsing dans `analyze_astrology_v2.py`
- Construction question enrichie:
  ```python
  question = f"{main}. Focus: {', '.join(focus_areas)}"
  ```
- Adaptation profondeur analyse selon `depth`

---

## Architecture V2 vs V1

### Graphe V1 (6 nodes)
```
Entry → retrieve → extract_planets_personal → extract_planets_transpersonal
     → extract_aspects → extract_houses → extract_karmic → merge → generate → END
```

### Graphe V2 (12 nodes)
```
Entry → enrich_metadata (NOUVEAU)
     → retrieve
     → extract_retrogrades (NOUVEAU)
     → extract_planets_personal
     → extract_planets_transpersonal
     → extract_aspects_exact (NOUVEAU)
     → extract_aspects_applying (NOUVEAU)
     → extract_houses (enrichi: maisons interceptées)
     → extract_karmic
     → extract_dominants
     → merge
     → generate_contextual (NOUVEAU: adapté contexte)
     → END
```

**Nodes ajoutés:**
1. **enrich_metadata** - Détection et classification métadonnées enrichies
2. **extract_retrogrades** - Extraction spécifique rétrogradations
3. **extract_aspects_exact** - Priorisation aspects exacts (orbe < 1°)
4. **extract_aspects_applying** - Analyse aspects appliquants (timing)

**Nodes enrichis:**
- **extract_houses** - Détection maisons interceptées
- **generate_contextual** - System prompt adapté âge/phase vie

---

## Compatibilité Formats

### Format Basique (V1 compatible)
```json
{
  "birth_data": {
    "date": "1971-10-20",
    "time": "03:50",
    "location": "Paris, FR"
  },
  "chart_elements": {
    "planets": {
      "Soleil": {
        "sign": "Balance",
        "house": 2,
        "degree": 26.05
      }
    }
  },
  "question": "Analyse complète"
}
```

**Résultat:** Fonctionne avec V1 et V2 (mais sans métadonnées enrichies)

---

### Format Enrichi (V2 optimisé)
```json
{
  "birth_data": {
    "date": "1971-10-20",
    "time": "03:50",
    "location": "Paris, FR (2.32, 48.83)",
    "context": {
      "age_actuel": 54,
      "phase_vie": "adulte"
    }
  },
  "chart_elements": {
    "planets": {
      "Saturne": {
        "sign": "Gémeaux",
        "house": 9,
        "degree": 5.68,
        "retrograde": true,
        "ruler_of": ["10"]
      }
    },
    "aspects": [
      {
        "planet1": "Jupiter",
        "planet2": "Saturne",
        "aspect_type": "opposition",
        "orb": 0.73,
        "priority": "exact",
        "applying": false
      }
    ],
    "houses": {
      "1": {
        "sign": "Vierge",
        "cusp_degree": 17.43,
        "intercepted": false
      }
    },
    "dominants": {
      "stelliums": [],
      "conjunctions_importantes": [],
      "notes": []
    }
  },
  "question": {
    "main": "Analyse complète",
    "focus_areas": [],
    "priorities": [],
    "depth": "standard"
  }
}
```

**Résultat:** Exploite TOUTES les métadonnées V2 (7/7 détectées)

---

## Outils de Conversion et Diagnostic

### 1. Inspector (scripts/inspect_chart_metadata.py)

**Usage:**
```bash
python scripts/inspect_chart_metadata.py data/Christophe_1971-10-20.json
```

**Output:**
```
[BIRTH DATA]
  [OK] Context enrichi: Âge actuel: 54 ans, Phase de vie: adulte

[PLANETS]
  [OK] Rétrogrades: 3 (Saturne, Noeud_Nord, Chiron)
  [OK] Champ 'ruler_of' présent

[ASPECTS]
  [OK] Champ 'priority': Exacts: 3, Normaux: 13
  [OK] Champ 'applying': Appliquants: 6, Séparants: 10

[HOUSES]
  [OK] Champ 'intercepted' présent

[DOMINANTS]
  [OK] Section dominants présente

[QUESTION]
  [OK] Format objet

Format enrichi: 7/7 métadonnées présentes
Compatibilité V2: [OK] EXCELLENT
```

---

### 2. Convertisseur (scripts/convert_astro_json.py)

Convertit format enrichi → format basique (pour V1 ou compatibilité)

**Usage:**
```bash
python scripts/convert_astro_json.py --input data/Christophe_1971-10-20.json --output data/christophe_simple.json --pretty
```

**Transformations:**
- Supprime GPS location → garde "Paris, FR"
- Supprime `retrograde`, `ruler_of` des planètes
- Supprime `priority`, `applying` des aspects
- Supprime `intercepted` des maisons
- Supprime section `dominants`
- Convertit question objet → string

---

### 3. Analyse V2 (scripts/analyze_astrology_v2.py)

**Usage standard (V2):**
```bash
python scripts/analyze_astrology_v2.py --chart data/Christophe_1971-10-20.json --output data/christophe_v2.md
```

**Mode verbose (affiche métadonnées):**
```bash
python scripts/analyze_astrology_v2.py --chart data/Christophe_1971-10-20.json --verbose
```

**Fallback V1:**
```bash
python scripts/analyze_astrology_v2.py --chart data/Christophe_1971-10-20.json --use-v1
```

---

## Tests et Validation

### Test Structure (scripts/test_v2_structure.py)

Valide V2 sans nécessiter LM Studio:

```bash
python scripts/test_v2_structure.py
```

**Checks:**
1. Import AstrologyGraphV2
2. 14 méthodes implémentées
3. Chargement JSON enrichi
4. Détection 5/5 métadonnées
5. Compilation graphe LangGraph

**Résultat attendu:**
```
[OK] Structure V2 validée
  - 14 méthodes implémentées
  - 5/5 métadonnées enrichies détectées
  - Graphe LangGraph compilé avec succès
```

---

## Avantages V2

### Précision Accrue
- **Aspects exacts** priorisés → focus configurations structurantes
- **Rétrogrades** analysées → dimension karmique/introspective
- **Aspects appliquants** → timing et potentiel futur

### Contextualisation
- **Âge/phase vie** → conseils adaptés au moment de vie
- **Maisons interceptées** → analyse blocages énergétiques
- **Stelliums pré-calculés** → pas de re-détection, analyse directe

### Performance
- Métadonnées pré-calculées (côté generation JSON)
- V2 exploite directement sans calculs supplémentaires
- Extraction LLM ciblée sur configurations prioritaires

---

## Workflow Recommandé

### 1. Génération JSON Enrichi
- Utiliser process astro avec calcul métadonnées enrichies
- Valider avec `inspect_chart_metadata.py`
- Target: 7/7 métadonnées pour compatibilité V2 optimale

### 2. Analyse V2
- Lancer LM Studio avec modèle chargé
- Exécuter: `python scripts/analyze_astrology_v2.py --chart <fichier>.json --verbose`
- Analyser métadonnées détectées dans output verbose

### 3. Comparaison V1 vs V2 (optionnel)
```bash
# V1
python scripts/analyze_astrology.py --chart data/christophe.json --output v1_result.md

# V2
python scripts/analyze_astrology_v2.py --chart data/Christophe_1971-10-20.json --output v2_result.md

# Comparer profondeur/précision analyses
```

---

## Fichiers Clés

| Fichier | Rôle |
|---------|------|
| `src/graphs/profiles/astrology_graph_v2.py` | Graphe V2 avec métadonnées enrichies |
| `scripts/analyze_astrology_v2.py` | CLI analyse V2 |
| `scripts/inspect_chart_metadata.py` | Diagnostic métadonnées (7 checks) |
| `scripts/convert_astro_json.py` | Convertisseur enrichi → basique |
| `scripts/test_v2_structure.py` | Validation structure V2 |
| `data/Christophe_1971-10-20.json` | Exemple JSON enrichi (7/7 métadonnées) |

---

## État Développement

✅ **Phase 1: Architecture V2** - Complète
✅ **Phase 2: Implémentation Nodes Enrichis** - Complète
✅ **Phase 3: Helper Methods V1** - Complète
✅ **Phase 4: Tests Structure** - Complète
⏳ **Phase 5: Test End-to-End avec LM Studio** - En attente (nécessite LM Studio actif)
📋 **Phase 6: Documentation** - En cours (ce document)

---

## Prochaines Étapes

1. **Test avec LM Studio actif**
   - Démarrer LM Studio avec modèle chargé
   - Lancer analyse complète V2
   - Valider exploitation métadonnées dans génération finale

2. **Comparaison qualitative V1 vs V2**
   - Analyser même thème avec V1 et V2
   - Comparer profondeur aspects exacts
   - Valider adaptation contexte temporel

3. **Optimisations possibles**
   - Fine-tuning prompts extraction rétrogrades
   - Ajout re-ranking aspects (exact > applying > normal > separating)
   - Extension support transits_actuels (si fournis dans context)

---

*Documentation générée: 2025-12-26*
*Version: V2.0 - Métadonnées enrichies*
