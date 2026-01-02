"""Analyse complète des récits de soins chamaniques

Ce script :
1. Ingère tous les récits depuis D:\Resultats\Soins Chamaniques
2. Extrait tous les animaux totems et types de soins
3. Génère des statistiques globales
4. Prépare les données pour génération de fiches
"""
import argparse
import logging
from pathlib import Path
import sys
import json
from collections import defaultdict
from datetime import datetime

# Ajout chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager
from src.core.llm_client import LMStudioClient
from src.ingestion.document_loader import DocumentLoader
from src.ingestion.text_splitter import TextSplitterManager
from src.ingestion.indexer import IngestionPipeline
from src.graphs.profiles.shamanic_healing_graph import ShamanicHealingGraph

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def analyze_corpus(
    corpus_path: Path,
    vectorstore_manager,
    llm_client,
    output_dir: Path
):
    """Analyser corpus complet de récits chamaniques

    Args:
        corpus_path: Chemin répertoire récits
        vectorstore_manager: Instance VectorStoreManager
        llm_client: Instance LMStudioClient
        output_dir: Répertoire output analyses

    Returns:
        Dict avec statistiques globales
    """
    logger.info(f"=== ANALYSE CORPUS CHAMANIQUE ===")
    logger.info(f"Corpus: {corpus_path}")
    logger.info(f"Output: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialiser graphe chamanique
    graph = ShamanicHealingGraph(vectorstore_manager, llm_client)

    # === Phase 1: Extraction globale Animaux de Pouvoir ===
    logger.info("\n[1/4] Extraction Animaux de Pouvoir (Frères/Sœurs Jumeaux)...")

    question_animals = """Identifie TOUS les Animaux de Pouvoir (Frères/Sœurs Jumeaux) dans l'ensemble des récits.
Pour chaque animal, documente:
- Relation au consultant (allié immédiat, retrouvailles, enseignant)
- État miroir (état physique reflétant le blocage du consultant)
- Mode d'action (fusion, protection, indicateur, guérison)
- Filiation âge (âge du fragment d'âme associé)
- Symbolique spécifique dans le contexte"""

    result_animals = graph.analyze(question_animals)

    animaux_pouvoir_data = result_animals["animaux_pouvoir"]
    logger.info(f"✓ {len(animaux_pouvoir_data)} Animaux de Pouvoir identifiés")

    # Sauvegarder données brutes
    animals_file = output_dir / "animaux_pouvoir_raw_data.json"
    with open(animals_file, "w", encoding="utf-8") as f:
        json.dump(animaux_pouvoir_data, f, indent=2, ensure_ascii=False)
    logger.info(f"✓ Sauvegardé: {animals_file}")

    # === Phase 2: Extraction globale Types de Soins ===
    logger.info("\n[2/4] Extraction Types de Soins (Cosmogonie Flamingo)...")

    question_healing = """Identifie TOUS les types de soins selon la cosmogonie de Christophe Flamingo.
Pour chaque soin, documente:
- Catégorie (recouvrement_ame, extraction_entite, soin_vie_passee, nettoyage_egregore, guidance_action)
- Monde astral (monde_bas, monde_milieu, monde_haut)
- Nature du blocage (fortuit vs organisé)
- Âges ciblés des fragments récupérés
- Processus clefs (digestion_par_sol, nettoyage_serpent, reecriture_histoire, etc.)
- Animaux intervenants
- Couplages systématiques (recouvrement_animal, extraction_comblement)"""

    result_healing = graph.analyze(question_healing)

    types_soins_data = result_healing["types_soins"]
    logger.info(f"✓ {len(types_soins_data)} types de soins identifiés")

    # Sauvegarder données brutes soins
    healing_file = output_dir / "types_soins_raw_data.json"
    with open(healing_file, "w", encoding="utf-8") as f:
        json.dump(types_soins_data, f, indent=2, ensure_ascii=False)
    logger.info(f"✓ Sauvegardé: {healing_file}")

    # === Phase 3: Statistiques globales ===
    logger.info("\n[3/4] Calcul statistiques...")

    # Statistiques Animaux de Pouvoir
    animal_stats = {
        "total_unique_animals": len(animaux_pouvoir_data),
        "by_relation_type": defaultdict(list),
        "by_mode_action": defaultdict(list),
        "most_frequent": []
    }

    for animal, info in animaux_pouvoir_data.items():
        relation = info.get("relation_type", "unknown")
        animal_stats["by_relation_type"][relation].append(animal)

        # Modes d'action (peut être liste)
        modes = info.get("mode_action", [])
        if isinstance(modes, list):
            for mode in modes:
                animal_stats["by_mode_action"][mode].append(animal)

    # Trier par fréquence
    animals_sorted = sorted(
        animaux_pouvoir_data.items(),
        key=lambda x: x[1].get("frequency", 0),
        reverse=True
    )
    animal_stats["most_frequent"] = [
        {
            "name": name,
            "frequency": info.get("frequency", 0),
            "relation_type": info.get("relation_type", "N/A"),
            "etat_miroir": info.get("etat_miroir", "N/A")[:50] + "..." if len(info.get("etat_miroir", "")) > 50 else info.get("etat_miroir", "N/A")
        }
        for name, info in animals_sorted[:10]
    ]

    # Statistiques Types de Soins
    healing_stats = {
        "total_unique_types": len(types_soins_data),
        "by_categorie": defaultdict(list),
        "by_monde_astral": defaultdict(list),
        "most_frequent": []
    }

    for soin, info in types_soins_data.items():
        categorie = info.get("categorie", "unknown")
        monde = info.get("monde_astral", "unknown")
        healing_stats["by_categorie"][categorie].append(soin)
        healing_stats["by_monde_astral"][monde].append(soin)

    # Trier par fréquence
    healing_sorted = sorted(
        types_soins_data.items(),
        key=lambda x: x[1].get("frequency", 0),
        reverse=True
    )
    healing_stats["most_frequent"] = [
        {
            "name": name,
            "frequency": info.get("frequency", 0),
            "categorie": info.get("categorie", "N/A"),
            "monde_astral": info.get("monde_astral", "N/A")
        }
        for name, info in healing_sorted[:10]
    ]

    # Statistiques globales
    global_stats = {
        "analysis_date": datetime.now().isoformat(),
        "corpus_path": str(corpus_path),
        "total_documents": result_animals["metadata"].get("retrieval_count", 0),
        "animals": animal_stats,
        "healing_types": healing_stats
    }

    stats_file = output_dir / "global_statistics.json"
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(global_stats, f, indent=2, ensure_ascii=False)
    logger.info(f"✓ Sauvegardé: {stats_file}")

    # === Phase 4: Rapport texte ===
    logger.info("\n[4/4] Génération rapport...")

    report = f"""# RAPPORT D'ANALYSE - SOINS CHAMANIQUES (Cosmogonie Christophe Flamingo)
Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}
Corpus: {corpus_path}

## STATISTIQUES GLOBALES

### Animaux de Pouvoir (Frères/Sœurs Jumeaux)
- **Total animaux uniques:** {len(animaux_pouvoir_data)}
- **Documents analysés:** {result_animals["metadata"].get("retrieval_count", 0)}

#### Top 10 Animaux (par fréquence):
"""

    for i, animal in enumerate(animal_stats["most_frequent"], 1):
        report += f"{i}. **{animal['name']}** - Fréquence: {animal['frequency']} - Relation: {animal['relation_type']}\n   État miroir: {animal['etat_miroir']}\n"

    report += f"""
#### Répartition par Type de Relation:
"""
    for relation, animals_list in animal_stats["by_relation_type"].items():
        report += f"- **{relation}:** {len(animals_list)} animaux ({', '.join(animals_list[:5])}{'...' if len(animals_list) > 5 else ''})\n"

    report += f"""
#### Répartition par Mode d'Action:
"""
    for mode, animals_list in animal_stats["by_mode_action"].items():
        report += f"- **{mode}:** {len(animals_list)} animaux ({', '.join(animals_list[:5])}{'...' if len(animals_list) > 5 else ''})\n"

    report += f"""
### Types de Soins (Cosmogonie Flamingo)
- **Total types uniques:** {len(types_soins_data)}

#### Top 10 Types de Soins (par fréquence):
"""

    for i, healing in enumerate(healing_stats["most_frequent"], 1):
        report += f"{i}. **{healing['name']}** - Fréquence: {healing['frequency']}\n   Catégorie: {healing['categorie']} | Monde: {healing['monde_astral']}\n"

    report += f"""
#### Répartition par Catégorie:
"""
    for categorie, soins_list in healing_stats["by_categorie"].items():
        report += f"- **{categorie}:** {len(soins_list)} soins ({', '.join(soins_list[:3])}{'...' if len(soins_list) > 3 else ''})\n"

    report += f"""
#### Répartition par Monde Astral:
"""
    for monde, soins_list in healing_stats["by_monde_astral"].items():
        report += f"- **{monde}:** {len(soins_list)} soins ({', '.join(soins_list[:3])}{'...' if len(soins_list) > 3 else ''})\n"

    report += f"""
## FICHIERS GÉNÉRÉS

1. `animaux_pouvoir_raw_data.json` - Données brutes Animaux de Pouvoir
2. `types_soins_raw_data.json` - Données brutes Types de Soins
3. `global_statistics.json` - Statistiques complètes
4. `analysis_report.md` - Ce rapport

## PROCHAINES ÉTAPES

Générer les fiches individuelles :
```
python scripts/generate_shamanic_cards.py --input {output_dir}
```
"""

    report_file = output_dir / "analysis_report.md"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info(f"✓ Sauvegardé: {report_file}")

    return global_stats


def main():
    """Point d'entrée CLI"""

    parser = argparse.ArgumentParser(
        description="Analyse récits de soins chamaniques",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples d'usage:
  # Analyse corpus avec ingestion
  python scripts/analyze_shamanic_records.py --corpus "D:\\Resultats\\Soins Chamaniques" --ingest

  # Analyse corpus déjà ingéré
  python scripts/analyze_shamanic_records.py --corpus "D:\\Resultats\\Soins Chamaniques"
        """
    )

    parser.add_argument(
        "--corpus",
        type=str,
        required=True,
        help="Chemin répertoire corpus récits (.txt)"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="data/shamanic_analysis",
        help="Répertoire output analyses (défaut: data/shamanic_analysis)"
    )

    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Ingérer corpus avant analyse"
    )

    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset collection chamanique avant ingestion"
    )

    args = parser.parse_args()

    corpus_path = Path(args.corpus)
    output_path = Path(args.output)

    if not corpus_path.exists():
        logger.error(f"Corpus introuvable: {corpus_path}")
        print(f"\n❌ Erreur: Le corpus '{corpus_path}' n'existe pas.")
        return 1

    # === Affichage configuration ===
    print("=" * 70)
    print("  ANALYSE RÉCITS SOINS CHAMANIQUES")
    print("=" * 70)
    print(f"Corpus:       {corpus_path}")
    print(f"Output:       {output_path}")
    print(f"Ingestion:    {'OUI' if args.ingest else 'Non (utilise collection existante)'}")
    print(f"Reset:        {'OUI' if args.reset else 'Non'}")
    print("=" * 70)
    print()

    # === Initialisation composants ===
    print("[1/3] Initialisation composants...")
    try:
        embedding_manager = EmbeddingManager()
        vectorstore = create_vectorstore_manager(embedding_manager)
        llm_client = LMStudioClient()
        print("✓ Composants initialisés\n")
    except Exception as e:
        logger.error(f"Erreur initialisation: {e}", exc_info=True)
        print(f"\n❌ Erreur initialisation: {e}")
        return 1

    # === Test LM Studio ===
    if not llm_client.test_connection():
        print("\n❌ LM Studio inaccessible. Lancez LM Studio avec un modèle chargé.")
        return 1

    # === Ingestion si demandée ===
    if args.ingest:
        print("[2/3] Ingestion corpus...")

        if args.reset:
            # Reset collection chamanique uniquement
            logger.info("Reset collection shamanic_healing...")
            # Filtrer et supprimer seulement les docs du profil shamanic_healing
            print("⚠️  Reset collection shamanic_healing...")

        try:
            loader = DocumentLoader()
            splitter = TextSplitterManager()
            pipeline = IngestionPipeline(vectorstore, loader, splitter)

            stats = pipeline.ingest_directory(
                corpus_path,
                profile="shamanic_healing",
                batch_size=50,
                recursive=True
            )

            if stats["status"] == "error":
                print(f"\n❌ Erreur ingestion: {stats.get('message', 'unknown')}")
                return 1

            print(f"✓ Ingestion: {stats['chunks_created']} chunks créés\n")

        except Exception as e:
            logger.error(f"Erreur ingestion: {e}", exc_info=True)
            print(f"\n❌ Erreur ingestion: {e}")
            return 1
    else:
        print("[2/3] Skip ingestion (utilise collection existante)\n")

    # === Analyse ===
    print("[3/3] Analyse corpus...")
    try:
        global_stats = analyze_corpus(
            corpus_path,
            vectorstore,
            llm_client,
            output_path
        )

        print("\n" + "=" * 70)
        print("  ANALYSE TERMINÉE")
        print("=" * 70)
        print(f"Animaux identifiés:     {global_stats['animals']['total_unique_animals']}")
        print(f"Types de soins:         {global_stats['healing_types']['total_unique_types']}")
        print(f"Documents analysés:     {global_stats['total_documents']}")
        print(f"\nRapport: {output_path / 'analysis_report.md'}")
        print("=" * 70)
        print()
        print("Prochaine étape: Générer fiches individuelles")
        print(f"  python scripts/generate_shamanic_cards.py --input {output_path}")
        print()

        return 0

    except Exception as e:
        logger.error(f"Erreur analyse: {e}", exc_info=True)
        print(f"\n❌ Erreur analyse: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
