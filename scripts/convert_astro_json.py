"""Convertir JSON astro détaillé vers format RAG simplifié

Usage:
  python scripts/convert_astro_json.py --input data/Christophe_1971-10-20.json --output data/christophe_simple.json

  # Ou conversion automatique (garde le même nom avec _simple)
  python scripts/convert_astro_json.py --input data/Christophe_1971-10-20.json
"""
import argparse
import json
from pathlib import Path


def simplify_location(location_str: str) -> str:
    """Extraire nom ville depuis location GPS

    Exemples:
      "Paris, FR (2.32, 48.83)" -> "Paris, France"
      "London, UK (0.12, 51.50)" -> "London, UK"
    """
    if "(" in location_str:
        # Extraire partie avant les coordonnées GPS
        return location_str.split("(")[0].strip()
    return location_str


def convert_chart(input_data: dict) -> dict:
    """Convertir format astro détaillé vers format RAG simple

    Args:
        input_data: JSON avec champs étendus

    Returns:
        JSON simplifié compatible RAG
    """
    output = {
        "birth_data": {},
        "chart_elements": {},
        "question": ""
    }

    # === BIRTH DATA ===
    birth_data_in = input_data.get("birth_data", {})
    output["birth_data"]["date"] = birth_data_in.get("date", "")
    output["birth_data"]["time"] = birth_data_in.get("time", "")

    # Simplifier location (enlever GPS)
    location = birth_data_in.get("location", "")
    output["birth_data"]["location"] = simplify_location(location)

    # === PLANETS ===
    planets_in = input_data.get("chart_elements", {}).get("planets", {})
    planets_out = {}

    for planet_name, planet_data in planets_in.items():
        # Garder seulement sign, house, degree
        planets_out[planet_name] = {
            "sign": planet_data.get("sign", ""),
            "house": planet_data.get("house", 0),
            "degree": planet_data.get("degree", 0.0)
        }

    output["chart_elements"]["planets"] = planets_out

    # === ASPECTS ===
    aspects_in = input_data.get("chart_elements", {}).get("aspects", [])
    aspects_out = []

    for aspect in aspects_in:
        # Garder seulement planet1, planet2, aspect_type, orb
        aspects_out.append({
            "planet1": aspect.get("planet1", ""),
            "planet2": aspect.get("planet2", ""),
            "aspect_type": aspect.get("aspect_type", ""),
            "orb": aspect.get("orb", 0.0)
        })

    output["chart_elements"]["aspects"] = aspects_out

    # === HOUSES ===
    houses_in = input_data.get("chart_elements", {}).get("houses", {})
    houses_out = {}

    for house_num, house_data in houses_in.items():
        # Garder seulement sign, cusp_degree
        houses_out[house_num] = {
            "sign": house_data.get("sign", ""),
            "cusp_degree": house_data.get("cusp_degree", 0.0)
        }

    output["chart_elements"]["houses"] = houses_out

    # === QUESTION ===
    question_in = input_data.get("question", {})

    if isinstance(question_in, dict):
        # Nouveau format (objet)
        main = question_in.get("main", "Analyse complète")
        focus = question_in.get("focus_areas", [])

        # Construire question textuelle
        if focus:
            focus_str = ", ".join(focus)
            output["question"] = f"{main}. Focus: {focus_str}"
        else:
            output["question"] = main
    else:
        # Ancien format (string)
        output["question"] = question_in or "Analyse complète du thème natal"

    return output


def main():
    parser = argparse.ArgumentParser(
        description="Convertir JSON astro détaillé vers format RAG simplifié"
    )

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Fichier JSON d'entrée (format détaillé)"
    )

    parser.add_argument(
        "--output",
        type=str,
        help="Fichier JSON de sortie (optionnel, par défaut: <input>_simple.json)"
    )

    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Formater JSON avec indentation (défaut: compact)"
    )

    args = parser.parse_args()

    # Chemins
    input_path = Path(args.input)

    if not input_path.exists():
        print(f"[ERROR] Fichier introuvable: {input_path}")
        return 1

    # Output path
    if args.output:
        output_path = Path(args.output)
    else:
        # Auto: <nom>_simple.json
        stem = input_path.stem  # Sans extension
        output_path = input_path.parent / f"{stem}_simple.json"

    # Charger JSON d'entrée
    print(f"Chargement: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        input_data = json.load(f)

    # Convertir
    print("Conversion en cours...")
    output_data = convert_chart(input_data)

    # Statistiques
    planets_in = len(input_data.get("chart_elements", {}).get("planets", {}))
    planets_out = len(output_data.get("chart_elements", {}).get("planets", {}))
    aspects_in = len(input_data.get("chart_elements", {}).get("aspects", []))
    aspects_out = len(output_data.get("chart_elements", {}).get("aspects", []))

    print(f"  Planètes: {planets_in} -> {planets_out}")
    print(f"  Aspects: {aspects_in} -> {aspects_out}")

    # Sauvegarder
    print(f"Sauvegarde: {output_path}")

    with open(output_path, "w", encoding="utf-8") as f:
        if args.pretty:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        else:
            json.dump(output_data, f, ensure_ascii=False)

    print(f"\n[OK] Conversion réussie!")
    print(f"  Fichier de sortie: {output_path}")
    print(f"  Taille: {output_path.stat().st_size / 1024:.1f} KB")

    return 0


if __name__ == "__main__":
    exit(main())
