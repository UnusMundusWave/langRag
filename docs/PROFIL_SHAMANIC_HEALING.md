# Profil Métier: Soins Chamaniques

## Vue d'Ensemble

Le profil **shamanic_healing** est conçu pour analyser des récits de voyages chamaniques effectués lors de soins énergétiques. Il extrait automatiquement les informations structurées sur les animaux totems et les types de soins, puis génère des fiches exhaustives.

## Fonctionnalités

### 1. Analyse Automatique des Récits

- **Extraction d'entités** via LangGraph spécialisé
- **Identification animaux totems** : rôle, symbolique, contextes
- **Identification types de soins** : objectif, processus, fréquence

### 2. Génération de Fiches

- **Fiches animaux** : Symbolique, rôle chamanique, conseils pratiques
- **Fiches soins** : Protocole, indications, animaux associés
- **Formats** : Markdown (lecture) + JSON (données brutes)

### 3. Statistiques Globales

- Fréquence apparition animaux
- Répartition par rôle (guide, protecteur, guérisseur...)
- Types de soins les plus fréquents
- Associations animaux-soins

## Architecture Technique

### Graphe LangGraph Spécialisé

```
Entry → Retrieve (récits) → Extract Entities → Generate Analysis → END
```

**Nodes:**
1. **Retrieve**: Recherche récits pertinents (filtre profile=shamanic_healing)
2. **Extract**: Extraction JSON structuré (animaux + soins)
3. **Generate**: Génération analyse synthétique

**State:**
```python
{
    "question": str,
    "documents": List[Document],
    "animals": Dict[nom, {role, contexts, symbolism, frequency}],
    "healing_types": Dict[nom, {objective, process, animals, frequency}],
    "answer": str
}
```

### Fichiers Clés

```
src/graphs/profiles/
└── shamanic_healing_graph.py    # Graphe extraction entités

scripts/
├── analyze_shamanic_records.py  # Analyse corpus complet
└── generate_shamanic_cards.py   # Génération fiches
```

## Workflow Complet

### Étape 1: Ingestion Corpus

```batch
# Ingérer récits depuis D:\Resultats\Soins Chamaniques
python scripts\ingest_documents.py ^
    --input "D:\Resultats\Soins Chamaniques" ^
    --profile shamanic_healing ^
    --reset
```

**Résultat:**
- Récits chargés (.txt)
- Découpage en chunks (1000 caractères)
- Indexation ChromaDB (collection filtrée par profile)

### Étape 2: Analyse Corpus

```batch
# Analyser tous les récits et extraire entités
python scripts\analyze_shamanic_records.py ^
    --corpus "D:\Resultats\Soins Chamaniques" ^
    --output data\shamanic_analysis
```

**Résultat:**
- `animals_raw_data.json` - Tous animaux extraits
- `healing_types_raw_data.json` - Tous types soins
- `global_statistics.json` - Stats globales
- `analysis_report.md` - Rapport Markdown

**Exemple animals_raw_data.json:**
```json
{
  "Aigle": {
    "role": "Guide spirituel et messager",
    "contexts": [
      "Vision d'ensemble",
      "Clarté mentale",
      "Connexion au divin"
    ],
    "symbolism": "Vision de haut, perspective globale",
    "frequency": 15
  },
  "Ours": {
    "role": "Guérisseur et protecteur",
    "contexts": [
      "Guérison physique",
      "Force intérieure",
      "Hibernation/transformation"
    ],
    "symbolism": "Force, introspection, médecine",
    "frequency": 12
  }
}
```

### Étape 3: Génération Fiches

```batch
# Générer fiches individuelles exhaustives
python scripts\generate_shamanic_cards.py ^
    --input data\shamanic_analysis
```

**Résultat:**
```
data\shamanic_analysis\cards\
├── animals\
│   ├── aigle.md           # Fiche complète Aigle
│   ├── aigle.json         # Données brutes
│   ├── ours.md
│   ├── ours.json
│   └── ...
├── healing_types\
│   ├── extraction_entite.md
│   ├── extraction_entite.json
│   └── ...
└── INDEX.md               # Index global
```

**Exemple fiche aigle.md:**
```markdown
---
animal: Aigle
role: Guide spirituel et messager
frequency: 15
generated: 2025-12-25T...
---

# Fiche Animal Totem: AIGLE

## 1. Nom et Description Générale
L'Aigle est un rapace majestueux symbolisant...

## 2. Rôle Chamanique
**Rôle principal:** Guide spirituel et messager
L'Aigle intervient pour apporter vision claire...

## 3. Contextes d'Apparition
- Vision d'ensemble sur situation complexe
- Besoin clarté mentale et discernement
- Connexion aux plans spirituels élevés

## 4. Symbolique et Significations
**Symbolisme traditionnel:** ...
**Messages:** ...
**Qualités:** Vision, courage, liberté

## 5. Associations
- **Élément:** Air
- **Direction:** Est
- **Saison:** Printemps
- **Chakras:** 6ème (3ème œil), 7ème (couronne)

## 6. Statistiques
- **Fréquence:** 15 apparitions dans corpus
- **Contextes récurrents:** Vision, guidance, clarté

## 7. Conseils Pratiques
**Invoquer l'Aigle:**
- Méditation en hauteur (montagne, colline)
- Plumes comme offrandes
- Moments de décision importante

**Quand faire appel:**
- Besoin de perspective globale
- Confusion mentale
- Recherche de vision spirituelle
```

### Étape 4: Query Interactif

```batch
# Interroger corpus avec profil chamanique
python scripts\query_rag.py --profile shamanic_healing
```

**Exemples questions:**
- "Quels animaux interviennent pour les soins de libération émotionnelle ?"
- "Quel est le rôle du loup dans les récits ?"
- "Quels sont les types de soins les plus fréquents ?"
- "Comment l'ours intervient-il dans les guérisons physiques ?"

## Cas d'Usage

### 1. Constitution Base de Connaissances

**Objectif:** Créer encyclopédie personnelle des animaux totems rencontrés

**Workflow:**
1. Ingérer 100+ récits
2. Analyser corpus complet
3. Générer 50+ fiches animaux
4. Organiser par catégorie (guides, guérisseurs, protecteurs...)

### 2. Formation Praticiens

**Objectif:** Enseigner symbolique animaux et protocoles soins

**Workflow:**
1. Générer fiches pédagogiques
2. Créer supports de cours
3. Identifier patterns récurrents
4. Documenter best practices

### 3. Analyse Statistique

**Objectif:** Comprendre fréquences et associations

**Questions:**
- Quels animaux apparaissent ensemble ?
- Quels soins pour quelles problématiques ?
- Évolution des pratiques dans le temps ?

### 4. Référence Rapide

**Objectif:** Consulter fiches pendant séances

**Workflow:**
1. Query rapide : "Rôle de l'araignée ?"
2. Accès fiche exhaustive
3. Conseils pratiques immédiats

## Configuration Avancée

### Prompts Personnalisés

Modifier `src/graphs/profiles/shamanic_healing_graph.py` :

```python
# Prompt extraction (ligne 70+)
extraction_prompt = f"""...
INSTRUCTIONS SPÉCIFIQUES:
- Identifier aussi les lieux sacrés
- Noter les rituels spécifiques
- Capturer les visions symboliques
..."""
```

### Métadonnées Enrichies

Ajouter lors de l'ingestion :

```python
metadata.update({
    "practitioner": "Nom praticien",
    "date_session": "2025-12-25",
    "patient_context": "Type problématique"
})
```

### Filtres de Recherche

```python
# Rechercher seulement soins 2024
filter_dict = {
    "profile": "shamanic_healing",
    "date_session": {"$gte": "2024-01-01"}
}
```

## Limitations et Évolutions

### Limitations Actuelles

1. **Extraction JSON** : Dépend qualité LLM (température, prompt)
2. **Langue** : Optimisé pour français
3. **Format récits** : Texte libre (.txt) uniquement

### Évolutions Futures (v0.2)

1. **Multi-langues** : Support anglais, espagnol
2. **OCR** : Ingestion récits manuscrits scannés
3. **Audio** : Transcription récits oraux (Whisper)
4. **Visualisations** : Graphes associations animaux-soins
5. **Export** : PDF, EPUB pour fiches

## Support et Dépannage

### Erreur: "Aucun document pertinent"

**Cause:** Collection vide ou mauvais filtre

**Solution:**
```batch
# Vérifier collection
python -c "from src.core.vectorstore_manager import *; from src.core.embedding_manager import *; vs = VectorStoreManager(EmbeddingManager()); print(vs.get_collection_stats())"

# Réingérer si nécessaire
python scripts\ingest_documents.py --input "D:\..." --profile shamanic_healing --reset
```

### Erreur: "JSON parsing failed"

**Cause:** LLM retourne texte au lieu de JSON

**Solution:**
- Augmenter `max_tokens` dans `shamanic_healing_graph.py`
- Baisser `temperature` (0.1-0.3 pour extraction)
- Utiliser modèle plus performant (70B vs 8B)

### Fiches génériques/vides

**Cause:** Pas assez de contexte récupéré

**Solution:**
- Augmenter `TOP_K_RETRIEVAL` dans config.py
- Vérifier qualité chunking (taille, overlap)

## Exemples Concrets

### Corpus Exemple

```
D:\Resultats\Soins Chamaniques\
├── 2024-01-15_liberation_colere.txt
├── 2024-02-03_guerison_physique.txt
├── 2024-03-12_accompagnement_deuil.txt
└── ...
```

**Contenu récit exemple:**

```
Voyage chamanique du 15/01/2024 - Libération colère refoulée

Client: Femme 45 ans, colère envers ex-conjoint

Intention: Libérer la colère, retrouver paix intérieure

Déroulement:
Au tambour, je descends dans la Terre Mère. Un loup gris m'attend,
guide protecteur. Il me conduit à une grotte sombre où se trouve
un feu violet. La cliente y jette symboliquement sa colère (pierre noire).
Le feu transmute l'énergie. Un aigle apparaît, apporte plume blanche
= symbole de paix retrouvée. Le loup guide retour.

Résultat: Cliente apaisée, sensation légèreté. Conseil: rituel feu
chez elle pour ancrer libération.
```

**Extraction attendue:**
- **Animaux:** Loup (guide protecteur), Aigle (messager paix)
- **Soin:** Libération émotionnelle par transmutation
- **Contextes:** Colère refoulée, relation toxique

## Références

- **Traditions chamaniques** : Néo-chamanisme, Core Shamanism (Michael Harner)
- **Animaux totems** : "Animal Speak" (Ted Andrews)
- **Soins énergétiques** : Pratiques extraction/recouvrement d'âme

---

*Documentation v1.0 - Profil Shamanic Healing*
*LangRag - Système RAG 100% Local*
