"""Génération données test pour démo RAG

Télécharge articles Wikipedia pour créer corpus de test.
Articles: AI, Python, Machine Learning, RAG
"""
from pathlib import Path
import sys

# Ajout chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config


def generate_simple_test_data():
    """Générer données test simples (sans Wikipedia API)

    Crée fichiers texte avec contenu basique pour tester le système.
    Alternative à Wikipedia si pas de connexion internet.
    """
    output_dir = config.RAW_DATA_DIR / "demo"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  GÉNÉRATION DONNÉES TEST (Mode Simple)")
    print("=" * 60)
    print(f"Output: {output_dir}\n")

    # === Fichier 1: Intelligence Artificielle ===
    ai_content = """# Intelligence Artificielle

## Définition

L'intelligence artificielle (IA) est un domaine de l'informatique qui se concentre sur la création de systèmes capables d'effectuer des tâches qui nécessitent normalement l'intelligence humaine.

Ces tâches incluent:
- La reconnaissance vocale
- La prise de décision
- La traduction linguistique
- La reconnaissance visuelle
- Le raisonnement logique

## Histoire

L'IA a été fondée en tant que discipline académique en 1956. Les pionniers incluent Alan Turing, John McCarthy, Marvin Minsky et Herbert Simon.

## Types d'IA

1. **IA Faible**: Systèmes conçus pour une tâche spécifique (ex: assistants virtuels)
2. **IA Forte**: Systèmes avec intelligence générale comparable à l'humain (théorique)

## Applications Modernes

- Assistants virtuels (Siri, Alexa)
- Véhicules autonomes
- Recommandations personnalisées
- Diagnostic médical
- Trading financier automatisé

## Enjeux Éthiques

L'IA soulève des questions importantes:
- Biais algorithmiques
- Vie privée et surveillance
- Impact sur l'emploi
- Autonomie des systèmes d'armes
- Responsabilité légale

## Perspectives

L'IA continue d'évoluer rapidement avec des avancées en deep learning, traitement du langage naturel et vision par ordinateur.
"""

    # === Fichier 2: Machine Learning ===
    ml_content = """# Machine Learning

## Introduction

Le machine learning (apprentissage automatique) est une branche de l'intelligence artificielle qui permet aux systèmes d'apprendre et de s'améliorer automatiquement à partir de l'expérience sans être explicitement programmés.

## Types de Machine Learning

### 1. Apprentissage Supervisé
Utilise des données étiquetées pour entraîner les modèles.

Exemples:
- Classification d'images
- Détection de spam
- Prédiction de prix

### 2. Apprentissage Non Supervisé
Découvre des patterns dans des données non étiquetées.

Exemples:
- Clustering de clients
- Détection d'anomalies
- Réduction de dimensionnalité

### 3. Apprentissage par Renforcement
L'agent apprend en interagissant avec un environnement.

Exemples:
- Jeux (AlphaGo, échecs)
- Robotique
- Optimisation de processus

## Algorithmes Populaires

- Régression linéaire et logistique
- Arbres de décision et forêts aléatoires
- Réseaux de neurones
- SVM (Support Vector Machines)
- K-means clustering
- Gradient boosting

## Pipeline ML Typique

1. Collecte de données
2. Nettoyage et préparation
3. Feature engineering
4. Entraînement du modèle
5. Évaluation (précision, recall, F1-score)
6. Déploiement
7. Monitoring

## Défis

- Qualité et quantité de données
- Surapprentissage (overfitting)
- Biais dans les données
- Explicabilité des modèles
- Coût computationnel
"""

    # === Fichier 3: Python Programming ===
    python_content = """# Python Programming

## Introduction

Python est un langage de programmation de haut niveau, interprété et à usage général. Créé par Guido van Rossum et publié en 1991.

## Caractéristiques Principales

- **Syntaxe claire et lisible**: Code facile à lire et maintenir
- **Typage dynamique**: Pas besoin de déclarer les types de variables
- **Multi-paradigme**: Supporte programmation procédurale, orientée objet et fonctionnelle
- **Riche bibliothèque standard**: Nombreux modules intégrés
- **Large écosystème**: PyPI contient plus de 400,000 packages

## Syntaxe de Base

### Variables et Types
```python
# Nombres
age = 25
price = 19.99

# Chaînes
name = "Python"
message = 'Hello World'

# Listes
numbers = [1, 2, 3, 4, 5]

# Dictionnaires
person = {"name": "Alice", "age": 30}
```

### Boucles
```python
# Boucle for
for i in range(5):
    print(i)

# Boucle while
count = 0
while count < 5:
    print(count)
    count += 1
```

### Fonctions
```python
def greet(name):
    return f"Hello, {name}!"

result = greet("World")
print(result)
```

## Applications

Python est utilisé dans de nombreux domaines:

1. **Data Science & ML**: NumPy, Pandas, Scikit-learn, TensorFlow
2. **Web Development**: Django, Flask, FastAPI
3. **Automation**: Scripts, DevOps, testing
4. **Scientific Computing**: SciPy, Matplotlib
5. **AI & NLP**: NLTK, spaCy, Transformers

## Avantages

- Courbe d'apprentissage douce
- Grande communauté active
- Excellente documentation
- Versatilité
- Intégration facile avec autres langages

## Popularité

Python est l'un des langages de programmation les plus populaires au monde, particulièrement apprécié pour l'IA, le machine learning et la data science.
"""

    # === Fichier 4: RAG Architecture ===
    rag_content = """# RAG (Retrieval-Augmented Generation)

## Définition

RAG (Retrieval-Augmented Generation) est une architecture qui combine la recherche d'information et la génération de texte pour créer des systèmes d'IA plus précis et contextuels.

## Architecture

Le système RAG typique comprend:

### 1. Base de Connaissances
- Documents indexés sous forme vectorielle
- Base de données vectorielle (ex: ChromaDB, Pinecone, FAISS)
- Embeddings sémantiques

### 2. Retriever (Récupérateur)
- Convertit la query en vecteur
- Recherche les documents similaires (similarité cosine)
- Retourne top-k documents pertinents

### 3. Generator (Générateur)
- LLM (Large Language Model)
- Prend query + contexte récupéré
- Génère réponse basée sur le contexte

## Workflow RAG

1. **Indexation** (offline):
   - Charger documents
   - Découper en chunks
   - Générer embeddings
   - Stocker dans base vectorielle

2. **Requête** (online):
   - Utilisateur pose question
   - Question → embedding
   - Recherche similarité
   - Récupération top-k documents
   - LLM génère réponse avec contexte
   - Retour réponse à utilisateur

## Avantages RAG

- **Précision**: Réponses basées sur documents réels
- **Actualité**: Mise à jour base de connaissances sans réentraîner LLM
- **Traçabilité**: Citations de sources
- **Réduction hallucinations**: Ancré dans données réelles
- **Coût**: Moins cher que fine-tuning complet

## Cas d'Usage

- Chatbots d'entreprise (FAQ, support)
- Assistants juridiques
- Recherche documentaire scientifique
- Analyse de code
- Support client personnalisé

## Composants Techniques

- **Embeddings**: nomic-embed, OpenAI embeddings, SBERT
- **Vectorstores**: ChromaDB, Pinecone, Weaviate, FAISS
- **LLMs**: GPT-4, Claude, Llama, Mistral
- **Frameworks**: LangChain, LlamaIndex, Haystack

## Optimisations

- **Chunking stratégique**: Taille optimale, overlap
- **Re-ranking**: Modèles cross-encoder pour affiner résultats
- **Hybrid search**: Combine recherche vectorielle + keyword
- **Query rewriting**: Reformulation automatique requête
- **Compression contexte**: Résumer documents longs

## Défis

- Qualité embeddings
- Gestion contexte long
- Latence retrieval + génération
- Coût computationnel
- Cohérence réponses multi-documents
"""

    # === Écriture fichiers ===
    files = {
        "artificial_intelligence.txt": ai_content,
        "machine_learning.txt": ml_content,
        "python_programming.txt": python_content,
        "rag_architecture.txt": rag_content
    }

    for filename, content in files.items():
        filepath = output_dir / filename
        filepath.write_text(content, encoding="utf-8")
        print(f"✓ {filename} créé ({len(content)} caractères)")

    # === Stats ===
    total_chars = sum(len(c) for c in files.values())
    total_words = sum(len(c.split()) for c in files.values())

    print(f"\n{'=' * 60}")
    print("  RÉSUMÉ")
    print("=" * 60)
    print(f"Fichiers créés:  {len(files)}")
    print(f"Total caractères: {total_chars:,}")
    print(f"Total mots:       {total_words:,}")
    print(f"Répertoire:       {output_dir}")
    print("=" * 60)
    print()
    print("✓ Données test générées avec succès!")
    print()
    print("Prochaines étapes:")
    print("  1. Ingérer documents:")
    print(f"     python scripts/ingest_documents.py --input {output_dir} --profile generic")
    print()


def main():
    """Point d'entrée"""
    try:
        generate_simple_test_data()
        return 0
    except Exception as e:
        print(f"\n❌ Erreur: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
