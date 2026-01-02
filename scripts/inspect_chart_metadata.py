"""Inspecteur de métadonnées enrichies JSON astro

Affiche rapidement quelles métadonnées enrichies sont présentes dans un JSON

Usage:
  python scripts/inspect_chart_metadata.py data/Christophe_1971-10-20.json
  python scripts/inspect_chart_metadata.py data/example_astrology_chart.json
"""
import json
import sys
from pathlib import Path


def inspect_chart(json_path: Path):
    """Inspecter métadonnées enrichies"""

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("=" * 70)
    print(f"  INSPECTION: {json_path.name}")
    print("=" * 70)

    # === BIRTH DATA ===
    birth_data = data.get("birth_data", {})
    print("\n[BIRTH DATA]")
    print(f"  Date: {birth_data.get('date', '?')}")
    print(f"  Time: {birth_data.get('time', '?')}")
    print(f"  Location: {birth_data.get('location', '?')}")

    # Context
    context = birth_data.get("context", {})
    if context:
        print(f"  [OK] Context enrichi:")
        print(f"     - Âge actuel: {context.get('age_actuel', '?')} ans")
        print(f"     - Phase de vie: {context.get('phase_vie', '?')}")
        print(f"     - Transits: {len(context.get('transits_actuels', []))} transits")
    else:
        print(f"  [MISSING] Pas de context")

    # === PLANETS ===
    planets = data.get("chart_elements", {}).get("planets", {})
    print(f"\n[PLANETS] {len(planets)} planète(s)")

    # Détecter rétrogrades
    retrogrades = [
        name for name, data in planets.items()
        if data.get("retrograde", False)
    ]

    if retrogrades:
        print(f"  [OK] Rétrogrades: {len(retrogrades)}")
        for name in retrogrades:
            p = planets[name]
            print(f"     - {name}: {p.get('sign', '?')} (Maison {p.get('house', '?')}) [R]")
    else:
        print(f"  [MISSING] Pas de champ 'retrograde'")

    # Ruler_of
    has_ruler = any(
        "ruler_of" in data for data in planets.values()
    )
    if has_ruler:
        print(f"  [OK] Champ 'ruler_of' présent")
    else:
        print(f"  [MISSING] Pas de champ 'ruler_of'")

    # === ASPECTS ===
    aspects = data.get("chart_elements", {}).get("aspects", [])
    print(f"\n[ASPECTS] {len(aspects)} aspect(s)")

    # Priority
    has_priority = any(
        "priority" in asp for asp in aspects
    )
    if has_priority:
        exact = [asp for asp in aspects if asp.get("priority") == "exact"]
        normal = [asp for asp in aspects if asp.get("priority") == "normal"]
        print(f"  [OK] Champ 'priority':")
        print(f"     - Exacts: {len(exact)}")
        print(f"     - Normaux: {len(normal)}")
    else:
        print(f"  [MISSING] Pas de champ 'priority'")

    # Applying
    has_applying = any(
        "applying" in asp for asp in aspects
    )
    if has_applying:
        applying = [asp for asp in aspects if asp.get("applying") == True]
        separating = [asp for asp in aspects if asp.get("applying") == False]
        print(f"  [OK] Champ 'applying':")
        print(f"     - Appliquants: {len(applying)}")
        print(f"     - Séparants: {len(separating)}")
    else:
        print(f"  [MISSING] Pas de champ 'applying'")

    # === HOUSES ===
    houses = data.get("chart_elements", {}).get("houses", {})
    print(f"\n[HOUSES] {len(houses)} maison(s)")

    has_intercepted = any(
        "intercepted" in house_data
        for house_data in houses.values()
    )
    if has_intercepted:
        print(f"  [OK] Champ 'intercepted' présent")
    else:
        print(f"  [MISSING] Pas de champ 'intercepted'")

    # === DOMINANTS ===
    dominants = data.get("chart_elements", {}).get("dominants", {})
    if dominants:
        print(f"\n[DOMINANTS] [OK] Section dominants présente")
        stelliums = dominants.get("stelliums", [])
        conjunctions = dominants.get("conjunctions_importantes", [])
        notes = dominants.get("notes", [])
        print(f"  - Stelliums: {len(stelliums)}")
        print(f"  - Conjonctions importantes: {len(conjunctions)}")
        print(f"  - Notes: {len(notes)}")
    else:
        print(f"\n[DOMINANTS] [MISSING] Pas de section dominants")

    # === QUESTION ===
    question = data.get("question", {})
    print(f"\n[QUESTION]")
    if isinstance(question, dict):
        print(f"  [OK] Format objet:")
        print(f"     - Main: {question.get('main', '?')}")
        print(f"     - Focus areas: {len(question.get('focus_areas', []))}")
        print(f"     - Priorities: {len(question.get('priorities', []))}")
        print(f"     - Depth: {question.get('depth', '?')}")
    else:
        print(f"  [MISSING] Format simple (string)")
        print(f"     - Question: {question}")

    # === SYNTHÈSE ===
    print("\n" + "=" * 70)
    print("  SYNTHÈSE COMPATIBILITÉ")
    print("=" * 70)

    score = 0
    total = 7

    if context: score += 1
    if retrogrades: score += 1
    if has_priority: score += 1
    if has_applying: score += 1
    if has_intercepted: score += 1
    if dominants: score += 1
    if isinstance(question, dict): score += 1

    print(f"\nFormat enrichi: {score}/{total} métadonnées présentes")
    print(f"Compatibilité V2: {'[OK] EXCELLENT' if score >= 5 else '[WARN]  PARTIEL' if score >= 3 else '[MISSING] BASIQUE'}")

    if score < 5:
        print(f"\n[INFO] Recommandation:")
        print(f"   Utiliser scripts/convert_astro_json.py pour format basique")
        print(f"   Ou enrichir le JSON avec process astro complet")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/inspect_chart_metadata.py <fichier.json>")
        print("\nExemples:")
        print("  python scripts/inspect_chart_metadata.py data/Christophe_1971-10-20.json")
        print("  python scripts/inspect_chart_metadata.py data/example_astrology_chart.json")
        sys.exit(1)

    json_path = Path(sys.argv[1])

    if not json_path.exists():
        print(f"[ERROR] Fichier introuvable: {json_path}")
        sys.exit(1)

    inspect_chart(json_path)
