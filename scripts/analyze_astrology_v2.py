"""Analyse de thème astral V2 avec métadonnées enrichies

VERSION AMÉLIORÉE exploitant:
- Planètes rétrogrades
- Aspects exacts vs normaux
- Aspects appliquants vs séparants
- Contexte temporel (âge, phase de vie)
- Stelliums pré-calculés

Usage:
  # Avec fichier JSON enrichi
  python scripts/analyze_astrology_v2.py --chart data/Christophe_1971-10-20.json --output data/christophe_v2.md

  # Mode verbose (affiche métadonnées enrichies)
  python scripts/analyze_astrology_v2.py --chart data/Christophe_1971-10-20.json --verbose
"""
import argparse
import logging
from pathlib import Path
import sys
import json
from datetime import datetime

# Ajout chemin parent
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager
from src.core.llm_client import LMStudioClient
from src.graphs.profiles.astrology_graph import AstrologyGraph  # Import V1 comme fallback
from src.graphs.profiles.astrology_graph_v2 import AstrologyGraphV2  # Import V2

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_chart_from_json(chart_path: Path) -> dict:
    """Charger thème astral depuis JSON"""
    with open(chart_path, "r", encoding="utf-8") as f:
        return json.load(f)


def display_enriched_metadata(enriched: dict):
    """Afficher métadonnées enrichies en mode verbose"""
    print("\n" + "=" * 70)
    print("  MÉTADONNÉES ENRICHIES DÉTECTÉES")
    print("=" * 70)

    # Rétrogrades
    retrogrades = enriched.get("retrogrades", [])
    if retrogrades:
        print(f"\n[RÉTROGRADES] {len(retrogrades)} planète(s):")
        for r in retrogrades:
            print(f"  - {r['name']}: {r['sign']} (Maison {r['house']})")
    else:
        print("\n[RÉTROGRADES] Aucune planète rétrograde")

    # Aspects exacts
    aspects_exact = enriched.get("aspects_exact", [])
    if aspects_exact:
        print(f"\n[ASPECTS EXACTS] {len(aspects_exact)} aspect(s) (orbe < 1°):")
        for asp in aspects_exact[:5]:  # Top 5
            print(f"  - {asp['planet1']} {asp['aspect_type']} {asp['planet2']} (orbe {asp['orb']:.2f}°)")
    else:
        print("\n[ASPECTS EXACTS] Aucun aspect exact")

    # Aspects appliquants
    aspects_applying = enriched.get("aspects_applying", [])
    if aspects_applying:
        print(f"\n[ASPECTS APPLIQUANTS] {len(aspects_applying)} aspect(s):")
        for asp in aspects_applying[:5]:  # Top 5
            print(f"  - {asp['planet1']} {asp['aspect_type']} {asp['planet2']} (orbe {asp['orb']:.2f}°)")

    # Stelliums
    stelliums = enriched.get("stelliums", [])
    if stelliums:
        print(f"\n[STELLIUMS] {len(stelliums)} configuration(s):")
        for stell in stelliums:
            print(f"  - {stell}")

    # Contexte temporel
    age = enriched.get("age_actuel")
    phase = enriched.get("phase_vie")
    if age:
        print(f"\n[CONTEXTE] Âge: {age} ans | Phase: {phase}")

    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Analyse astrologique V2 avec métadonnées enrichies"
    )

    parser.add_argument(
        "--chart",
        type=str,
        required=True,
        help="Fichier JSON du thème astral (format enrichi recommandé)"
    )

    parser.add_argument(
        "--output",
        type=str,
        help="Fichier output (rapport Markdown, optionnel)"
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Mode verbose: affiche métadonnées enrichies + prompts LLM"
    )

    parser.add_argument(
        "--use-v1",
        action="store_true",
        help="Forcer utilisation graphe V1 (sans métadonnées enrichies)"
    )

    args = parser.parse_args()

    # Affichage config
    print("=" * 70)
    print("  ANALYSE ASTROLOGIQUE V2")
    print("=" * 70)
    print(f"Thème:        {args.chart}")
    if args.output:
        print(f"Output:       {args.output}")
    if args.verbose:
        print(f"Verbose:      ACTIVÉ")
    if args.use_v1:
        print(f"Version:      V1 (fallback)")
    else:
        print(f"Version:      V2 (métadonnées enrichies)")
    print("=" * 70)
    print()

    # Initialisation
    print("[1/4] Initialisation composants...")
    try:
        embedding_manager = EmbeddingManager()
        vectorstore = create_vectorstore_manager(embedding_manager)
        llm_client = LMStudioClient(verbose=args.verbose)

        if args.use_v1:
            # Fallback V1
            graph = AstrologyGraph(vectorstore, llm_client)
            print("[OK] Composants initialisés (V1)\n")
        else:
            # V2 avec métadonnées enrichies - COMPLET
            graph = AstrologyGraphV2(vectorstore, llm_client)
            print("[OK] Composants initialisés (V2 - métadonnées enrichies)\n")

    except Exception as e:
        logger.error(f"Erreur initialisation: {e}", exc_info=True)
        print(f"\n[ERROR] Erreur: {e}")
        return 1

    # Test LM Studio
    print("[2/4] Test connexion LM Studio...")
    if not llm_client.test_connection():
        print("\n[ERROR] LM Studio inaccessible")
        return 1
    print("[OK] LM Studio OK\n")

    # Chargement thème
    print("[3/4] Chargement thème astral...")
    chart_path = Path(args.chart)
    if not chart_path.exists():
        print(f"\n[ERROR] Fichier introuvable: {chart_path}")
        return 1

    chart_data = load_chart_from_json(chart_path)
    birth_data = chart_data.get("birth_data", {})
    chart_elements = chart_data.get("chart_elements", {})
    question_data = chart_data.get("question", {})

    # Construire question
    if isinstance(question_data, dict):
        question = question_data.get("main", "Analyse complète")
        focus = question_data.get("focus_areas", [])
        if focus:
            question += f". Focus: {', '.join(focus)}"
    else:
        question = question_data or "Analyse complète du thème natal"

    print(f"[OK] Thème chargé: {birth_data.get('date', '?')}\n")

    # Afficher métadonnées enrichies si verbose
    if args.verbose and not args.use_v1:
        # Détecter métadonnées enrichies
        enriched_detected = {
            "retrogrades": [],
            "aspects_exact": [],
            "aspects_applying": [],
            "stelliums": [],
            "age_actuel": None,
            "phase_vie": None
        }

        # Rétrogrades
        planets = chart_elements.get("planets", {})
        for name, data in planets.items():
            if data.get("retrograde"):
                enriched_detected["retrogrades"].append({
                    "name": name,
                    "sign": data.get("sign", ""),
                    "house": data.get("house", 0)
                })

        # Aspects exacts
        aspects = chart_elements.get("aspects", [])
        for asp in aspects:
            if asp.get("priority") == "exact" or asp.get("orb", 10) < 1.0:
                enriched_detected["aspects_exact"].append(asp)
            if asp.get("applying"):
                enriched_detected["aspects_applying"].append(asp)

        # Stelliums
        dominants = chart_elements.get("dominants", {})
        enriched_detected["stelliums"] = dominants.get("stelliums", [])

        # Contexte
        context = birth_data.get("context", {})
        enriched_detected["age_actuel"] = context.get("age_actuel")
        enriched_detected["phase_vie"] = context.get("phase_vie")

        display_enriched_metadata(enriched_detected)

    # Analyse
    print("[4/4] Analyse thème...")
    try:
        result = graph.query(
            question=question,
            birth_data=birth_data,
            chart_elements=chart_elements
        )

        # Sauvegarder rapport si output spécifié
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            report = f"""# ANALYSE THÈME ASTRAL V2

**Date d'analyse**: {datetime.now().strftime('%Y-%m-%d %H:%M')}

## Données de Naissance

- **Date**: {birth_data.get('date', '?')}
- **Heure**: {birth_data.get('time', '?')}
- **Lieu**: {birth_data.get('location', '?')}

{result.get('answer', '')}

---

*Analyse basée sur {result.get('num_documents', 0)} extraits du corpus astrologique*
*Version: V2 (métadonnées enrichies)*
"""

            with open(output_path, "w", encoding="utf-8") as f:
                f.write(report)

            print(f"\n[OK] Rapport sauvegardé: {output_path}")

        # Afficher résultat
        print("\n" + "=" * 70)
        print("  ANALYSE TERMINÉE")
        print("=" * 70)
        print()
        print(result.get("answer", ""))
        print()

        # Stats si verbose
        if args.verbose:
            llm_client.print_stats()

        return 0

    except Exception as e:
        logger.error(f"Erreur analyse: {e}", exc_info=True)
        print(f"\n[ERROR] Erreur: {e}")

        if args.verbose:
            try:
                llm_client.print_stats()
            except:
                pass

        return 1


if __name__ == "__main__":
    exit(main())
