"""Analyse exhaustive de thème astral - Tous les chunks du corpus

Différence avec analyze_astrology_chart.py:
- analyze_astrology_chart.py : Analyse par similarité (TOP_K=100 chunks)
- analyze_astrology_exhaustive.py : Analyse TOUS les chunks par batches (Map-Reduce)

Usage:
  python scripts/analyze_astrology_exhaustive.py --chart data/christophe.json --output data/christophe_exhaustive.md
"""
import argparse
import logging
from pathlib import Path
import sys
import json
from datetime import datetime
from typing import Dict, List, Any

# Ajout chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager
from src.core.llm_client import LMStudioClient
from langchain.schema import Document

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_chart_from_json(chart_path: Path) -> Dict:
    """Charger thème astral depuis fichier JSON"""
    with open(chart_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def analyze_batch_astro(
    batch_chunks: List[str],
    batch_index: int,
    chart_elements: Dict,
    birth_data: Dict,
    llm_client: LMStudioClient
) -> Dict:
    """Analyser un batch de chunks astrологiques

    Args:
        batch_chunks: Liste chunks à analyser
        batch_index: Index du batch
        chart_elements: Éléments du thème (planètes, aspects)
        birth_data: Données de naissance
        llm_client: Client LLM

    Returns:
        Dict avec interprétations extraites du batch
    """
    logger.info(f"\n=== BATCH {batch_index} - Analyse {len(batch_chunks)} chunks ===")

    # Construire contexte
    context = "\n\n---\n\n".join([f"EXTRAIT {i+1}:\n{chunk}" for i, chunk in enumerate(batch_chunks)])

    # Formater éléments du thème
    planets_text = "\n".join([
        f"- {planet}: {data.get('sign', '?')} (Maison {data.get('house', '?')})"
        for planet, data in chart_elements.get("planets", {}).items()
    ])

    aspects_text = "\n".join([
        f"- {asp.get('planet1', '?')} {asp.get('aspect_type', '?')} {asp.get('planet2', '?')}"
        for asp in chart_elements.get("aspects", [])
    ])

    # Prompt extraction
    extraction_prompt = f"""DONNÉES DE NAISSANCE:
Date: {birth_data.get('date', '?')}
Heure: {birth_data.get('time', '?')}
Lieu: {birth_data.get('location', '?')}

PLANÈTES:
{planets_text}

ASPECTS:
{aspects_text}

EXTRAITS DU CORPUS ASTROLOGIQUE:
{context}

MISSION: Extrais UNIQUEMENT les interprétations pertinentes pour ce thème natal depuis les extraits ci-dessus.

RÈGLES ABSOLUES:
- COPIE exactement les passages pertinents (ne reformule pas)
- Si un élément n'est pas mentionné dans ces extraits, ignore-le
- Concentre-toi sur ce qui est EXPLICITEMENT dans le corpus
- Format JSON structuré

STRUCTURE JSON ATTENDUE:
{{
  "interpretations": [
    {{
      "element": "Soleil Balance",
      "interpretation": "texte exact du corpus",
      "source_chunk": numéro_extrait
    }},
    {{
      "element": "Lune Scorpion maison 2",
      "interpretation": "texte exact du corpus",
      "source_chunk": numéro_extrait
    }}
  ]
}}

RETOURNE UNIQUEMENT LE JSON.
"""

    system_prompt = """Tu es un extracteur d'interprétations astrologiques rigoureux.
Tu COPIES exactement ce qui est dans le corpus fourni.
Type NotebookLM - 100% fidèle au corpus."""

    try:
        response = llm_client.generate(
            prompt=extraction_prompt,
            system_prompt=system_prompt,
            temperature=0.1,
            max_tokens=4096
        )

        # Parser JSON
        import re
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group(0))
            logger.info(f"✓ Batch {batch_index}: {len(result.get('interpretations', []))} interprétations extraites")
            return result
        else:
            logger.warning(f"Batch {batch_index}: JSON non trouvé")
            return {"interpretations": []}

    except Exception as e:
        logger.error(f"Erreur batch {batch_index}: {e}")
        return {"interpretations": []}


def merge_interpretations(all_results: List[Dict]) -> List[Dict]:
    """Merger les interprétations de tous les batches

    Args:
        all_results: Liste résultats de chaque batch

    Returns:
        Liste consolidée d'interprétations
    """
    logger.info("\n=== CONSOLIDATION INTERPRÉTATIONS ===")

    all_interpretations = []
    seen_texts = set()  # Pour dédupliquer

    for batch_result in all_results:
        for interp in batch_result.get("interpretations", []):
            text = interp.get("interpretation", "").strip()
            # Dédupliquer par texte
            if text and text not in seen_texts:
                seen_texts.add(text)
                all_interpretations.append(interp)

    logger.info(f"✓ {len(all_interpretations)} interprétations uniques consolidées")

    return all_interpretations


def generate_final_analysis(
    interpretations: List[Dict],
    chart_data: Dict,
    llm_client: LMStudioClient
) -> str:
    """Générer analyse finale depuis interprétations consolidées"""

    # Formater interprétations
    interp_text = "\n\n".join([
        f"**{interp.get('element', '?')}**\n{interp.get('interpretation', 'N/A')}"
        for interp in interpretations
    ])

    birth_data = chart_data.get("birth_data", {})
    question = chart_data.get("question", "Analyse complète du thème natal")

    generation_prompt = f"""QUESTION: {question}

DONNÉES DE NAISSANCE:
Date: {birth_data.get('date', '?')}
Heure: {birth_data.get('time', '?')}
Lieu: {birth_data.get('location', '?')}

INTERPRÉTATIONS EXTRAITES DU CORPUS (EXHAUSTIF):
{interp_text}

MISSION: Génère une analyse astrologique complète basée UNIQUEMENT sur les interprétations ci-dessus.

RÈGLES:
- Base-toi UNIQUEMENT sur les interprétations fournies
- Cite les passages entre guillemets
- Organise par sections claires
- Style pédagogique et bienveillant

Génère l'analyse:
"""

    system_prompt = """Tu es un astrologue expert analysant un thème natal.
Tu bases ton analyse UNIQUEMENT sur les interprétations extraites du corpus.
Type NotebookLM - 100% fidèle aux sources.
Style: pédagogique, bienveillant, structuré."""

    response = llm_client.generate(
        prompt=generation_prompt,
        system_prompt=system_prompt,
        temperature=0.4,
        max_tokens=8000  # Analyse très détaillée possible
    )

    return response


def analyze_exhaustive(
    vectorstore_manager: Any,
    llm_client: LMStudioClient,
    chart_data: Dict,
    batch_size: int = 20
) -> Dict:
    """Analyse exhaustive du corpus astrologique

    Args:
        vectorstore_manager: VectorStore avec corpus astro
        llm_client: Client LLM
        chart_data: Données thème natal
        batch_size: Chunks par batch (défaut: 20)

    Returns:
        Dict avec analyse finale
    """
    logger.info("=== ANALYSE EXHAUSTIVE CORPUS ASTROLOGIQUE ===")
    logger.info(f"Batch size: {batch_size} chunks\n")

    # Récupérer TOUS les chunks astro
    logger.info("[1/4] Récupération tous les chunks astrologique...")

    collection = vectorstore_manager.collection
    all_chunks = []
    offset = 0
    fetch_batch_size = 1000

    while True:
        result = collection.get(
            where={"profile": "astrology"},
            limit=fetch_batch_size,
            offset=offset,
            include=["documents"]
        )

        if not result["documents"]:
            break

        all_chunks.extend(result["documents"])
        offset += fetch_batch_size

        logger.info(f"  Récupéré {len(all_chunks)} chunks...")

    logger.info(f"✓ Total: {len(all_chunks)} chunks récupérés\n")

    # Analyser par batches
    logger.info(f"[2/4] Analyse par batches ({batch_size} chunks/batch)...")

    chart_elements = chart_data.get("chart_elements", {})
    birth_data = chart_data.get("birth_data", {})

    all_results = []
    num_batches = (len(all_chunks) + batch_size - 1) // batch_size

    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(all_chunks))
        batch_chunks = all_chunks[start_idx:end_idx]

        try:
            batch_result = analyze_batch_astro(
                batch_chunks,
                batch_idx + 1,
                chart_elements,
                birth_data,
                llm_client
            )
            all_results.append(batch_result)

        except Exception as e:
            logger.error(f"Erreur batch {batch_idx + 1}: {e}")
            continue

    # Merger
    logger.info(f"\n[3/4] Consolidation {len(all_results)} batches...")
    interpretations = merge_interpretations(all_results)

    # Générer analyse finale
    logger.info(f"\n[4/4] Génération analyse finale...")
    final_analysis = generate_final_analysis(interpretations, chart_data, llm_client)

    return {
        "answer": final_analysis,
        "num_interpretations": len(interpretations),
        "num_chunks_analyzed": len(all_chunks),
        "num_batches": len(all_results),
        "interpretations": interpretations
    }


def main():
    """Point d'entrée CLI"""

    parser = argparse.ArgumentParser(
        description="Analyse EXHAUSTIVE thème astral (tous les chunks)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples:
  # Analyse exhaustive complète
  python scripts/analyze_astrology_exhaustive.py --chart data/christophe.json --output data/christophe_exhaustive.md

  # Avec batch size réduit (si problème mémoire)
  python scripts/analyze_astrology_exhaustive.py --chart data/christophe.json --batch-size 10
        """
    )

    parser.add_argument(
        "--chart",
        type=str,
        required=True,
        help="Chemin fichier JSON thème natal"
    )

    parser.add_argument(
        "--output",
        type=str,
        help="Chemin fichier output Markdown (optionnel)"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Nombre chunks par batch (défaut: 20)"
    )

    args = parser.parse_args()

    chart_path = Path(args.chart)

    # Affichage config
    print("=" * 70)
    print("  ANALYSE EXHAUSTIVE THÈME ASTRAL")
    print("=" * 70)
    print(f"Thème:        {chart_path}")
    print(f"Output:       {args.output or '(console)'}")
    print(f"Batch size:   {args.batch_size} chunks")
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
    print("[2/3] Test connexion LM Studio...")
    if not llm_client.test_connection():
        print("\n❌ LM Studio inaccessible")
        return 1
    print("✓ LM Studio OK\n")

    # Charger thème
    if not chart_path.exists():
        print(f"\n❌ Fichier introuvable: {chart_path}")
        return 1

    chart_data = load_chart_from_json(chart_path)

    # Analyse exhaustive
    print("[3/3] Analyse exhaustive corpus...")
    try:
        result = analyze_exhaustive(
            vectorstore,
            llm_client,
            chart_data,
            batch_size=args.batch_size
        )

        # Formater rapport
        birth_data = chart_data.get("birth_data", {})

        report = f"""# ANALYSE THÈME ASTRAL (EXHAUSTIVE)

**Date d'analyse**: {datetime.now().strftime('%Y-%m-%d %H:%M')}
**Méthode**: Analyse exhaustive du corpus complet

## Données de Naissance

- **Date**: {birth_data.get('date', 'Non spécifiée')}
- **Heure**: {birth_data.get('time', 'Non spécifiée')}
- **Lieu**: {birth_data.get('location', 'Non spécifié')}

## Analyse Astrologique Complète

{result['answer']}

---

*Analyse basée sur **{result['num_interpretations']} interprétations** extraites de **{result['num_chunks_analyzed']} chunks** du corpus astrologique (analyse exhaustive en {result['num_batches']} batches)*

*Méthode: Tous les chunks du corpus ont été analysés, pas seulement les plus similaires*
"""

        # Sauvegarder si output spécifié
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(report)
            logger.info(f"✓ Rapport sauvegardé: {output_path}")

        # Afficher
        print("\n" + "=" * 70)
        print("  ANALYSE EXHAUSTIVE TERMINÉE")
        print("=" * 70)
        print(f"Chunks analysés:        {result['num_chunks_analyzed']}")
        print(f"Batches traités:        {result['num_batches']}")
        print(f"Interprétations:        {result['num_interpretations']}")
        print("=" * 70)
        print()
        print(report)
        print()

        return 0

    except Exception as e:
        logger.error(f"Erreur analyse: {e}", exc_info=True)
        print(f"\n❌ Erreur: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
