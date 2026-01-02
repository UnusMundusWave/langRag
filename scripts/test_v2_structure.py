"""Test structure V2 sans LM Studio

Valide que le graphe V2 peut s'initialiser et que toutes les méthodes sont implémentées
"""
import sys
from pathlib import Path
import json

# Ajout chemin parent
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager
from src.core.llm_client import LMStudioClient
from src.graphs.profiles.astrology_graph_v2 import AstrologyGraphV2


def test_v2_structure():
    """Test structure V2"""
    print("=" * 70)
    print("  TEST STRUCTURE ASTROLOGY GRAPH V2")
    print("=" * 70)
    print()

    # Test 1: Import V2
    print("[1/5] Test import AstrologyGraphV2...")
    try:
        from src.graphs.profiles.astrology_graph_v2 import AstrologyGraphV2
        print("  [OK] Import réussi\n")
    except Exception as e:
        print(f"  [ERROR] Import échoué: {e}\n")
        return False

    # Test 2: Vérifier méthodes implémentées
    print("[2/5] Vérification méthodes implémentées...")
    required_methods = [
        "_enrich_metadata",
        "_retrieve_references",
        "_extract_retrogrades",
        "_extract_planets_personal",
        "_extract_planets_transpersonal",
        "_extract_aspects_exact",
        "_extract_aspects_applying",
        "_extract_houses",
        "_extract_karmic",
        "_extract_dominants",
        "_merge_interpretations",
        "_generate_contextual_analysis",
        "_select_relevant_docs",
        "_extract_with_llm"
    ]

    missing_methods = []
    for method_name in required_methods:
        if not hasattr(AstrologyGraphV2, method_name):
            missing_methods.append(method_name)

    if missing_methods:
        print(f"  [ERROR] Méthodes manquantes: {missing_methods}\n")
        return False
    else:
        print(f"  [OK] {len(required_methods)} méthodes implémentées\n")

    # Test 3: Charger JSON enrichi
    print("[3/5] Chargement JSON enrichi...")
    chart_path = Path("data/Christophe_1971-10-20.json")
    if not chart_path.exists():
        print(f"  [WARN] Fichier test introuvable: {chart_path}\n")
        return True  # Structure OK même si pas de test data

    with open(chart_path, "r", encoding="utf-8") as f:
        chart_data = json.load(f)

    print(f"  [OK] JSON chargé: {chart_path.name}\n")

    # Test 4: Vérifier métadonnées enrichies
    print("[4/5] Vérification métadonnées enrichies...")

    checks = {
        "context": chart_data.get("birth_data", {}).get("context"),
        "retrograde": any(
            p.get("retrograde") for p in chart_data.get("chart_elements", {}).get("planets", {}).values()
        ),
        "priority": any(
            asp.get("priority") for asp in chart_data.get("chart_elements", {}).get("aspects", [])
        ),
        "applying": any(
            "applying" in asp for asp in chart_data.get("chart_elements", {}).get("aspects", [])
        ),
        "dominants": bool(chart_data.get("chart_elements", {}).get("dominants"))
    }

    enriched_count = sum(1 for v in checks.values() if v)
    print(f"  Métadonnées enrichies détectées: {enriched_count}/5")

    for key, present in checks.items():
        status = "[OK]" if present else "[MISSING]"
        print(f"    {status} {key}")

    print()

    # Test 5: Initialiser composants (sans LM Studio)
    print("[5/5] Test initialisation composants...")
    try:
        embedding_manager = EmbeddingManager()
        vectorstore = create_vectorstore_manager(embedding_manager)
        llm_client = LMStudioClient(verbose=False)

        # Initialiser V2 (cela compile le graphe LangGraph)
        graph = AstrologyGraphV2(vectorstore, llm_client)

        print("  [OK] AstrologyGraphV2 initialisé avec succès\n")

    except Exception as e:
        print(f"  [ERROR] Erreur initialisation: {e}\n")
        return False

    # Résumé
    print("=" * 70)
    print("  RÉSUMÉ")
    print("=" * 70)
    print()
    print("[OK] Structure V2 validée")
    print(f"  - {len(required_methods)} méthodes implémentées")
    print(f"  - {enriched_count}/5 métadonnées enrichies détectées")
    print("  - Graphe LangGraph compilé avec succès")
    print()
    print("PROCHAINE ÉTAPE:")
    print("  1. Démarrer LM Studio")
    print("  2. Lancer: python scripts/analyze_astrology_v2.py --chart data/Christophe_1971-10-20.json --verbose")
    print()
    print("=" * 70)

    return True


if __name__ == "__main__":
    success = test_v2_structure()
    sys.exit(0 if success else 1)
