# Profil Astrologue - Analyse de Thèmes Astraux

## Vue d'Ensemble

Le profil **Astrologue** permet d'analyser des thèmes astraux en s'appuyant sur un corpus de livres astrologiques (EPUBs, PDFs).

**Caractéristiques:**
- ✅ Support EPUB (nouveauté) + PDF + TXT + MD
- ✅ Extraction d'interprétations fidèles au corpus (type NotebookLM)
- ✅ Analyse planètes en signes et maisons
- ✅ Analyse aspects astrologiques
- ✅ Génération rapports personnalisés
- ✅ Mode interactif pour questions astrologiques

---

## Workflow Complet

### 1. Ingestion du Corpus Astrologique

**Corpus:** Placez vos livres astrologiques (EPUBs, PDFs) dans `d:\Resultats\astro\`

**Commande:**
```batch
cd F:\AI-GPU-DEV\DEV\langRag
call setup\activate_performance.bat
python scripts\ingest_astrology_corpus.py --input "d:\Resultats\astro" --reset
```

**Résultat attendu:**
```
========================================
  INGESTION CORPUS ASTROLOGIQUE
========================================
Input:        d:\Resultats\astro
Profile:      astrology
Reset:        OUI ⚠️
Formats:      .pdf, .epub, .txt, .md
========================================

[1/4] Initialisation composants...
✓ Composants initialisés

[2/4] Reset collection ChromaDB (profil astrology)...
✓ 0 documents astrologiques supprimés

[3/4] Scan corpus astrologique...
  .epub : 12 fichier(s)
  .pdf  :  8 fichier(s)

  Total: 20 fichier(s) à ingérer

[4/4] Ingestion corpus...
✓ Ingestion terminée
Documents chargés:      20
Chunks créés:          3450
Chunks indexés:        3450
Durée:                 125.3s
Vitesse:               27.5 chunks/s
```

---

### 2. Analyse de Thème Astral

#### Option A: Avec Fichier JSON Complet

**Créer votre thème:** Éditez `data/my_chart.json` (exemple fourni: `data/example_astrology_chart.json`)

**Structure JSON:**
```json
{
  "birth_data": {
    "date": "1990-04-15",
    "time": "14:30",
    "location": "Paris, France"
  },
  "chart_elements": {
    "planets": {
      "Soleil": {"sign": "Bélier", "house": 1, "degree": 25.3},
      "Lune": {"sign": "Cancer", "house": 4, "degree": 12.8},
      ...
    },
    "aspects": [
      {"planet1": "Soleil", "planet2": "Mars", "aspect_type": "conjonction", "orb": 3.2},
      ...
    ]
  },
  "question": "Analyse complète de mon thème natal"
}
```

**Commande:**
```batch
python scripts\analyze_astrology_chart.py --chart data\my_chart.json --output data\my_analysis.md
```

**Résultat:** Rapport Markdown complet avec:
- Tableau des planètes en signes/maisons
- Tableau des aspects majeurs
- Analyse astrologique détaillée basée sur le corpus
- Métadonnées (nombre d'extraits utilisés)

---

#### Option B: Question Directe (sans thème complet)

**Usage:** Pour interpréter un élément astrologique spécifique

**Exemples:**
```batch
# Interpréter position planétaire
python scripts\analyze_astrology_chart.py --question "Explique Soleil en Bélier maison 1"

# Interpréter aspect
python scripts\analyze_astrology_chart.py --question "Que signifie Lune trigone Jupiter?"

# Question générale
python scripts\analyze_astrology_chart.py --question "Quelle est la signification de Saturne en maison 10?"
```

**Résultat:** Réponse textuelle basée sur le corpus astrologique

---

#### Option C: Mode Interactif

**Usage:** Pour poser plusieurs questions successives

**Commande:**
```batch
python scripts\analyze_astrology_chart.py --interactive
```

**Session interactive:**
```
========================================
  MODE INTERACTIF - ANALYSES ASTROLOGIQUES
========================================

Posez vos questions sur l'astrologie (tapez 'quit' pour quitter)
Exemples:
  - Explique Soleil en Bélier
  - Que signifie Lune en Cancer maison 4?
  - Interprète Mars carré Saturne

🔮 Question: Explique Soleil en Bélier

⏳ Analyse en cours...

----------------------------------------------------------------------
Le Soleil en Bélier représente une énergie de pionniers, de leaders
naturels. Selon les textes astrologiques analysés, ces natifs sont
caractérisés par "une impulsion vers l'action immédiate et
l'affirmation de soi". L'individualisme est marqué, avec une tendance
à "foncer tête baissée sans calculer les risques"...
----------------------------------------------------------------------

📚 Basé sur 8 extraits du corpus

🔮 Question: quit

Au revoir!
```

---

## Architecture Technique

### Graphe LangGraph

**Fichier:** `src/graphs/profiles/astrology_graph.py`

**Nodes:**
1. **retrieve**: Recherche corpus astrologique via similarité vectorielle
2. **interpret**: Extraction interprétations EXACTES du corpus (citations textuelles)
3. **generate**: Synthèse personnalisée basée sur interprétations extraites

**État (AstrologyState):**
```python
{
    "question": str,              # Question sur le thème
    "birth_data": Dict,           # Date, heure, lieu de naissance
    "chart_elements": Dict,       # Planètes, aspects, maisons
    "documents": List[Document],  # Extraits récupérés
    "interpretations": Dict,      # Interprétations extraites
    "answer": str,                # Analyse générée
    "metadata": Dict              # Métadonnées
}
```

### Prompts Système

**Fichier:** `config/prompts/system_prompts.py`

**Prompt astrologue:**
- Type NotebookLM: 100% fidèle au corpus
- INTERDIT d'inventer interprétations non sourcées
- Citations exactes entre guillemets
- Style pédagogique et bienveillant
- Évite prédictions déterministes

---

## Formats Supportés (Nouveauté: EPUB)

| Format | Extension | Loader LangChain |
|--------|-----------|------------------|
| EPUB | `.epub` | UnstructuredEPubLoader |
| PDF | `.pdf` | PyPDFLoader |
| Texte | `.txt` | TextLoader (UTF-8) |
| Markdown | `.md` | UnstructuredMarkdownLoader |

**Mise à jour:** Support EPUB ajouté dans `src/ingestion/document_loader.py`

---

## Exemple Complet: Analyse Thème

### Étape 1: Préparer votre thème JSON

**Fichier:** `data/mon_theme.json`

```json
{
  "birth_data": {
    "date": "1985-07-20",
    "time": "08:15",
    "location": "Lyon, France"
  },
  "chart_elements": {
    "planets": {
      "Soleil": {"sign": "Cancer", "house": 10, "degree": 27.5},
      "Lune": {"sign": "Gémeaux", "house": 9, "degree": 15.2},
      "Ascendant": {"sign": "Vierge", "house": 1, "degree": 12.0}
    },
    "aspects": [
      {"planet1": "Soleil", "planet2": "Lune", "aspect_type": "sextile", "orb": 2.3}
    ]
  },
  "question": "Analyse mon Soleil en Cancer maison 10 et son aspect à la Lune"
}
```

### Étape 2: Analyser

```batch
python scripts\analyze_astrology_chart.py --chart data\mon_theme.json --output data\mon_analyse.md
```

### Étape 3: Consulter le rapport

**Fichier généré:** `data/mon_analyse.md`

```markdown
# ANALYSE THÈME ASTRAL

**Date d'analyse**: 2025-12-25 16:30

## Données de Naissance

- **Date**: 1985-07-20
- **Heure**: 08:15
- **Lieu**: Lyon, France

## Éléments du Thème

### Planètes

| Planète | Signe | Maison | Degré |
|---------|-------|--------|-------|
| Soleil | Cancer | 10 | 27.5° |
| Lune | Gémeaux | 9 | 15.2° |
| Ascendant | Vierge | 1 | 12.0° |

### Aspects Majeurs

| Planète 1 | Aspect | Planète 2 | Orbe |
|-----------|--------|-----------|------|
| Soleil | sextile | Lune | 2.3° |

## Analyse Astrologique

Le Soleil en Cancer en maison 10 indique selon les textes analysés...
[Interprétations extraites du corpus]

---

*Analyse basée sur 12 extraits du corpus astrologique*
```

---

## Optimisations Recommandées

### Performance Mode (32 Threads)

**Activation:**
```batch
call setup\activate_performance.bat
```

**Gains attendus:**
- Ingestion 40-50% plus rapide
- Tous les 32 threads logiques utilisés
- Batch size optimisé (64 chunks)

### Contexte Dynamique

**Automatique:** Le code détecte automatiquement le modèle LM Studio et utilise tout le contexte disponible

**Vérification:**
```
Initialisation LM Studio client...
Détection modèle: llama-3.1-70b-instruct
✓ Client LM Studio initialisé
  Context window: 128000 tokens
  Max output: 4096 tokens
```

---

## Intégration avec Logiciels Astrologiques

### Générer JSON depuis Astro.com

1. Calculer votre thème sur https://www.astro.com/horoscopes
2. Copier positions planétaires
3. Formater en JSON selon structure `example_astrology_chart.json`

### Générer JSON depuis Astrolog (Windows)

1. Calculer thème dans Astrolog
2. Export → Text format
3. Parser et convertir en JSON (script Python à créer)

### Générer JSON avec pyswisseph (Python)

**Script futur:** Calculer thème automatiquement depuis date/heure/lieu

```python
# À développer
import swisseph as swe
from datetime import datetime

def calculate_chart(birth_date, birth_time, latitude, longitude):
    # Calcul positions planétaires
    # Calcul maisons
    # Calcul aspects
    # Return JSON
    ...
```

---

## Roadmap Future

### Version 0.5
- ✅ Support EPUB (✓ Fait)
- ✅ Graphe astrology_graph.py (✓ Fait)
- ✅ Scripts ingestion + analyse (✓ Fait)

### Version 0.6 (Prochain)
- [ ] Calcul automatique thème via pyswisseph
- [ ] Import Astro.com (parsing HTML)
- [ ] Support transits (thème + transits actuels)
- [ ] Support révolution solaire

### Version 0.7
- [ ] Synastrie (comparaison 2 thèmes)
- [ ] Thème composite
- [ ] Progressions secondaires

### Version 1.0
- [ ] Interface Gradio/Streamlit
- [ ] Upload PDF/EPUB via UI
- [ ] Calcul thème interactif (formulaire)
- [ ] Export rapports PDF

---

## Références

**Librairies Python Astrologie:**
- pyswisseph: https://github.com/astrorigin/pyswisseph
- flatlib: https://github.com/flatangle/flatlib
- immanuel: https://github.com/theriftlab/immanuel-python

**Ressources Astrologie:**
- Astro.com: https://www.astro.com
- Astrodienst: https://www.astro.com/astrowiki/fr/Astrowiki:Accueil
- Cafeastrology: https://cafeastrology.com

**Formats Éphémérides:**
- Swiss Ephemeris: https://www.astro.com/swisseph/

---

*Documentation créée: 2025-12-25*
*Profil Astrologue - Version 0.5*
*Stack: LangGraph, ChromaDB, nomic-embed, LM Studio*
