"""Analyse EXHAUSTIVE du corpus chamanique - Tous les récits traités

Différence avec analyze_shamanic_records.py:
- analyze_shamanic_records.py : Analyse par similarité (TOP_K chunks)
- analyze_shamanic_corpus_full.py : Analyse TOUS les récits par batches (Map-Reduce)

Usage:
  python scripts/analyze_shamanic_corpus_full.py --corpus "D:\\Resultats\\corpus_chamanique"
"""
import argparse
import logging
from pathlib import Path
import sys
import json
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Any
import time

# Ajout chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager
from src.core.llm_client import LMStudioClient
from src.graphs.profiles.shamanic_healing_graph import ShamanicHealingGraph

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def analyze_batch(
    batch_chunks: List[str],
    batch_index: int,
    llm_client: LMStudioClient,
    graph: ShamanicHealingGraph
) -> Dict:
    """Analyser un batch de chunks

    Args:
        batch_chunks: Liste de chunks texte à analyser
        batch_index: Index du batch (pour logging)
        llm_client: Client LLM
        graph: Graphe chamanique

    Returns:
        Dict avec animaux_pouvoir et types_soins extraits du batch
    """
    logger.info(f"\n=== BATCH {batch_index} - Analyse {len(batch_chunks)} chunks ===")

    # Construire contexte à partir des chunks
    context = "\n\n---\n\n".join([f"RÉCIT {i+1}:\n{chunk}" for i, chunk in enumerate(batch_chunks)])

    # Extraction via graphe (mode direct, pas retrieval)
    # On construit un "fake" state avec documents déjà fournis
    from src.graphs.profiles.shamanic_healing_graph import ShamanicState
    from langchain.schema import Document

    # Simuler retrieval avec chunks fournis
    documents = [Document(page_content=chunk, metadata={"batch": batch_index, "chunk_idx": i})
                 for i, chunk in enumerate(batch_chunks)]

    # Créer state initial
    state: ShamanicState = {
        "question": "Extraction batch",
        "documents": documents,
        "animaux_pouvoir": {},
        "types_soins": {},
        "answer": "",
        "metadata": {"batch_index": batch_index}
    }

    # Exécuter extraction (skip retrieval, direct extract)
    state = graph._extract_entities(state)

    logger.info(f"✓ Batch {batch_index}: {len(state['animaux_pouvoir'])} animaux, {len(state['types_soins'])} soins")

    return {
        "animaux_pouvoir": state["animaux_pouvoir"],
        "types_soins": state["types_soins"]
    }


def merge_results(all_results: List[Dict]) -> Dict:
    """Merger les résultats de tous les batches

    Args:
        all_results: Liste des résultats de chaque batch

    Returns:
        Dict consolidé avec toutes les entités
    """
    logger.info("\n=== CONSOLIDATION RÉSULTATS ===")

    merged_animaux = {}
    merged_soins = {}

    # Merger animaux
    for batch_result in all_results:
        for animal_name, animal_data in batch_result["animaux_pouvoir"].items():
            if animal_name in merged_animaux:
                # Déjà vu, augmenter frequency
                merged_animaux[animal_name]["frequency"] += animal_data.get("frequency", 1)

                # Merger citations
                if "citations" in animal_data:
                    if "citations" not in merged_animaux[animal_name]:
                        merged_animaux[animal_name]["citations"] = []
                    merged_animaux[animal_name]["citations"].extend(animal_data["citations"])

                # Merger récits sources
                if "recits_sources" in animal_data:
                    if "recits_sources" not in merged_animaux[animal_name]:
                        merged_animaux[animal_name]["recits_sources"] = []
                    merged_animaux[animal_name]["recits_sources"].extend(animal_data["recits_sources"])
            else:
                # Nouveau, ajouter
                merged_animaux[animal_name] = animal_data.copy()
                if "frequency" not in merged_animaux[animal_name]:
                    merged_animaux[animal_name]["frequency"] = 1

    # Merger soins (même logique)
    for batch_result in all_results:
        for soin_name, soin_data in batch_result["types_soins"].items():
            if soin_name in merged_soins:
                merged_soins[soin_name]["frequency"] += soin_data.get("frequency", 1)

                if "citations" in soin_data:
                    if "citations" not in merged_soins[soin_name]:
                        merged_soins[soin_name]["citations"] = []
                    merged_soins[soin_name]["citations"].extend(soin_data["citations"])

                if "recits_sources" in soin_data:
                    if "recits_sources" not in merged_soins[soin_name]:
                        merged_soins[soin_name]["recits_sources"] = []
                    merged_soins[soin_name]["recits_sources"].extend(soin_data["recits_sources"])
            else:
                merged_soins[soin_name] = soin_data.copy()
                if "frequency" not in merged_soins[soin_name]:
                    merged_soins[soin_name]["frequency"] = 1

    # Dédupliquer citations et récits sources
    for animal_data in merged_animaux.values():
        if "citations" in animal_data:
            # Dédupliquer par texte citation
            seen_texts = set()
            unique_citations = []
            for citation in animal_data["citations"]:
                text = citation.get("texte", "")
                if text and text not in seen_texts:
                    seen_texts.add(text)
                    unique_citations.append(citation)
            animal_data["citations"] = unique_citations[:10]  # Garder top 10

        if "recits_sources" in animal_data:
            animal_data["recits_sources"] = list(set(animal_data["recits_sources"]))

    for soin_data in merged_soins.values():
        if "citations" in soin_data:
            seen_texts = set()
            unique_citations = []
            for citation in soin_data["citations"]:
                text = citation.get("texte", "")
                if text and text not in seen_texts:
                    seen_texts.add(text)
                    unique_citations.append(citation)
            soin_data["citations"] = unique_citations[:10]

        if "recits_sources" in soin_data:
            soin_data["recits_sources"] = list(set(soin_data["recits_sources"]))

    logger.info(f"✓ Consolidation: {len(merged_animaux)} animaux uniques, {len(merged_soins)} soins uniques")

    return {
        "animaux_pouvoir": merged_animaux,
        "types_soins": merged_soins
    }


def analyze_corpus_exhaustive(
    vectorstore_manager: Any,
    llm_client: LMStudioClient,
    output_dir: Path,
    batch_size: int = 20,
    max_batches: int = None
) -> Dict:
    """Analyse EXHAUSTIVE du corpus par batches

    Args:
        vectorstore_manager: VectorStore avec tous les chunks
        llm_client: Client LLM
        output_dir: Répertoire output
        batch_size: Nombre de chunks par batch (défaut: 20)
        max_batches: Limite nombre de batches (None = tous)

    Returns:
        Résultats consolidés
    """
    logger.info(f"=== ANALYSE EXHAUSTIVE CORPUS ===")
    logger.info(f"Batch size: {batch_size} chunks")
    logger.info(f"Max batches: {max_batches or 'Tous'}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Récupérer TOUS les chunks du profil shamanic_healing
    logger.info("\n[1/4] Récupération tous les chunks...")

    # ChromaDB : get() avec filter pour récupérer tous les docs du profil
    collection = vectorstore_manager.collection

    # Récupérer par batches (ChromaDB limite à ~40k par requête)
    all_chunks = []
    offset = 0
    fetch_batch_size = 1000

    while True:
        result = collection.get(
            where={"profile": "shamanic_healing"},
            limit=fetch_batch_size,
            offset=offset,
            include=["documents", "metadatas"]
        )

        if not result["documents"]:
            break

        all_chunks.extend(result["documents"])
        offset += fetch_batch_size

        logger.info(f"  Récupéré {len(all_chunks)} chunks...")

        if max_batches and offset >= (max_batches * batch_size):
            logger.info(f"  Limite {max_batches} batches atteinte, arrêt récupération")
            break

    logger.info(f"✓ Total: {len(all_chunks)} chunks récupérés")

    # Créer graphe
    graph = ShamanicHealingGraph(vectorstore_manager, llm_client)

    # Traiter par batches
    logger.info(f"\n[2/4] Analyse par batches ({batch_size} chunks/batch)...")

    all_results = []
    num_batches = (len(all_chunks) + batch_size - 1) // batch_size

    if max_batches:
        num_batches = min(num_batches, max_batches)

    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(all_chunks))
        batch_chunks = all_chunks[start_idx:end_idx]

        try:
            batch_result = analyze_batch(batch_chunks, batch_idx + 1, llm_client, graph)
            all_results.append(batch_result)

            # Pause entre batches pour éviter surcharge LM Studio
            time.sleep(2)

        except Exception as e:
            logger.error(f"Erreur batch {batch_idx + 1}: {e}")
            continue

        # Checkpoint tous les 10 batches
        if (batch_idx + 1) % 10 == 0:
            checkpoint_file = output_dir / f"checkpoint_batch_{batch_idx + 1}.json"
            with open(checkpoint_file, "w", encoding="utf-8") as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)
            logger.info(f"  Checkpoint sauvegardé: {checkpoint_file}")

    # Merger résultats
    logger.info(f"\n[3/4] Consolidation {len(all_results)} batches...")
    merged_results = merge_results(all_results)

    # Sauvegarder résultats consolidés
    logger.info("\n[4/4] Sauvegarde résultats...")

    animaux_file = output_dir / "animaux_pouvoir_raw_data.json"
    with open(animaux_file, "w", encoding="utf-8") as f:
        json.dump(merged_results["animaux_pouvoir"], f, indent=2, ensure_ascii=False)
    logger.info(f"✓ Sauvegardé: {animaux_file}")

    soins_file = output_dir / "types_soins_raw_data.json"
    with open(soins_file, "w", encoding="utf-8") as f:
        json.dump(merged_results["types_soins"], f, indent=2, ensure_ascii=False)
    logger.info(f"✓ Sauvegardé: {soins_file}")

    # Statistiques globales
    global_stats = {
        "analysis_date": datetime.now().isoformat(),
        "total_chunks_analyzed": len(all_chunks),
        "num_batches": len(all_results),
        "batch_size": batch_size,
        "total_animaux": len(merged_results["animaux_pouvoir"]),
        "total_soins": len(merged_results["types_soins"]),
        "animals": {
            "total_unique_animals": len(merged_results["animaux_pouvoir"]),
            "by_relation_type": defaultdict(list),
            "by_mode_action": defaultdict(list),
            "most_frequent": []
        },
        "healing_types": {
            "total_unique_types": len(merged_results["types_soins"]),
            "by_categorie": defaultdict(list),
            "by_monde_astral": defaultdict(list),
            "most_frequent": []
        }
    }

    # Calculer stats animaux
    for animal, info in merged_results["animaux_pouvoir"].items():
        relation = info.get("relation_type", "unknown")
        global_stats["animals"]["by_relation_type"][relation].append(animal)

        modes = info.get("mode_action", [])
        if isinstance(modes, list):
            for mode in modes:
                global_stats["animals"]["by_mode_action"][mode].append(animal)

    # Top 20 animaux par fréquence
    animals_sorted = sorted(
        merged_results["animaux_pouvoir"].items(),
        key=lambda x: x[1].get("frequency", 0),
        reverse=True
    )
    global_stats["animals"]["most_frequent"] = [
        {
            "name": name,
            "frequency": info.get("frequency", 0),
            "relation_type": info.get("relation_type", "N/A"),
            "etat_miroir": info.get("etat_miroir", "N/A")[:100]
        }
        for name, info in animals_sorted[:20]
    ]

    # Calculer stats soins
    for soin, info in merged_results["types_soins"].items():
        categorie = info.get("categorie", "unknown")
        monde = info.get("monde_astral", "unknown")
        global_stats["healing_types"]["by_categorie"][categorie].append(soin)
        global_stats["healing_types"]["by_monde_astral"][monde].append(soin)

    # Top 20 soins par fréquence
    soins_sorted = sorted(
        merged_results["types_soins"].items(),
        key=lambda x: x[1].get("frequency", 0),
        reverse=True
    )
    global_stats["healing_types"]["most_frequent"] = [
        {
            "name": name,
            "frequency": info.get("frequency", 0),
            "categorie": info.get("categorie", "N/A"),
            "monde_astral": info.get("monde_astral", "N/A")
        }
        for name, info in soins_sorted[:20]
    ]

    stats_file = output_dir / "global_statistics.json"
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(global_stats, f, indent=2, ensure_ascii=False)
    logger.info(f"✓ Sauvegardé: {stats_file}")

    # Rapport texte
    report = f"""# RAPPORT D'ANALYSE EXHAUSTIVE - SOINS CHAMANIQUES

Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}

## STATISTIQUES GLOBALES

### Corpus Analysé
- **Chunks analysés**: {len(all_chunks):,}
- **Batches traités**: {len(all_results)}
- **Taille batch**: {batch_size} chunks

### Animaux de Pouvoir (Frères/Sœurs Jumeaux)
- **Total unique**: {len(merged_results['animaux_pouvoir'])}

#### Top 20 Animaux (par fréquence):
"""

    for i, animal in enumerate(global_stats["animals"]["most_frequent"], 1):
        report += f"{i}. **{animal['name']}** - Fréquence: {animal['frequency']} - Relation: {animal['relation_type']}\n"

    report += f"""
#### Répartition par Type de Relation:
"""
    for relation, animals_list in global_stats["animals"]["by_relation_type"].items():
        report += f"- **{relation}**: {len(animals_list)} animaux\n"

    report += f"""
### Types de Soins (Cosmogonie Flamingo)
- **Total unique**: {len(merged_results['types_soins'])}

#### Top 20 Types de Soins (par fréquence):
"""

    for i, soin in enumerate(global_stats["healing_types"]["most_frequent"], 1):
        report += f"{i}. **{soin['name']}** - Fréquence: {soin['frequency']} - Catégorie: {soin['categorie']}\n"

    report += f"""
## FICHIERS GÉNÉRÉS

1. `animaux_pouvoir_raw_data.json` - Tous les animaux identifiés
2. `types_soins_raw_data.json` - Tous les types de soins
3. `global_statistics.json` - Statistiques complètes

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
        description="Analyse EXHAUSTIVE corpus chamanique (tous les récits)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples:
  # Analyse exhaustive (tous les récits)
  python scripts/analyze_shamanic_corpus_full.py --corpus "D:\\Resultats\\corpus_chamanique"

  # Analyse avec batch size réduit (si OOM)
  python scripts/analyze_shamanic_corpus_full.py --corpus "D:\\..." --batch-size 10

  # Test avec limite batches
  python scripts/analyze_shamanic_corpus_full.py --corpus "D:\\..." --max-batches 50
        """
    )

    parser.add_argument(
        "--corpus",
        type=str,
        required=True,
        help="Chemin répertoire corpus (pour métadonnées uniquement)"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="data/shamanic_analysis_full",
        help="Répertoire output (défaut: data/shamanic_analysis_full)"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Nombre chunks par batch (défaut: 20)"
    )

    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Limite nombre batches (défaut: tous)"
    )

    args = parser.parse_args()

    corpus_path = Path(args.corpus)
    output_path = Path(args.output)

    # Affichage config
    print("=" * 70)
    print("  ANALYSE EXHAUSTIVE CORPUS CHAMANIQUE")
    print("=" * 70)
    print(f"Corpus:       {corpus_path}")
    print(f"Output:       {output_path}")
    print(f"Batch size:   {args.batch_size} chunks")
    print(f"Max batches:  {args.max_batches or 'Tous'}")
    print("=" * 70)
    print()

    # Initialisation
    print("[1/3] Initialisation composants...")
    try:
        embedding_manager = EmbeddingManager()
        vectorstore = create_vectorstore_manager(embedding_manager)
        llm_client = LMStudioClient()
        print("✓ Composants initialisés\n")
    except Exception as e:
        logger.error(f"Erreur initialisation: {e}", exc_info=True)
        print(f"\n❌ Erreur: {e}")
        return 1

    # Test LM Studio
    if not llm_client.test_connection():
        print("\n❌ LM Studio inaccessible")
        return 1

    # Analyse exhaustive
    print("[2/3] Analyse exhaustive...")
    try:
        global_stats = analyze_corpus_exhaustive(
            vectorstore,
            llm_client,
            output_path,
            batch_size=args.batch_size,
            max_batches=args.max_batches
        )

        print("\n" + "=" * 70)
        print("  ANALYSE EXHAUSTIVE TERMINÉE")
        print("=" * 70)
        print(f"Animaux identifiés:     {global_stats['total_animaux']}")
        print(f"Types de soins:         {global_stats['total_soins']}")
        print(f"Chunks analysés:        {global_stats['total_chunks_analyzed']:,}")
        print(f"Batches traités:        {global_stats['num_batches']}")
        print(f"\nRapport: {output_path / 'analysis_report.md'}")
        print("=" * 70)
        print()
        print("Prochaine étape: Générer fiches")
        print(f"  python scripts/generate_shamanic_cards.py --input {output_path}")
        print()

        return 0

    except Exception as e:
        logger.error(f"Erreur analyse: {e}", exc_info=True)
        print(f"\n❌ Erreur: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
