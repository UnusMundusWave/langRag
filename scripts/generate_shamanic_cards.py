"""Génération fiches exhaustives animaux totems et types de soins

Ce script génère :
1. Fiches individuelles animaux (Markdown + JSON)
2. Fiches individuelles types de soins (Markdown + JSON)
3. Index global
"""
import argparse
import logging
from pathlib import Path
import sys
import json
from datetime import datetime

# Ajout chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.llm_client import LMStudioClient

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def generate_animal_card(
    animal_name: str,
    animal_data: dict,
    llm_client: LMStudioClient,
    output_dir: Path
) -> Path:
    """Générer fiche exhaustive animal totem

    Args:
        animal_name: Nom animal
        animal_data: Données extraites
        llm_client: Client LLM
        output_dir: Répertoire output

    Returns:
        Path vers fiche générée
    """
    logger.info(f"Génération fiche: {animal_name}")

    # Formater citations pour affichage
    citations_text = ""
    if "citations" in animal_data and len(animal_data["citations"]) > 0:
        citations_text = "\n\nCITATIONS TEXTUELLES DU CORPUS:\n"
        for i, citation in enumerate(animal_data["citations"], 1):
            citations_text += f"{i}. \"{citation.get('texte', 'N/A')}\"\n   Contexte: {citation.get('contexte', 'N/A')}\n\n"
    else:
        citations_text = "\n(Aucune citation extraite)\n"

    # Prompt génération fiche STRICTEMENT BASÉE CORPUS
    prompt = f"""Tu es un analyste documentaire STRICT. Génère une fiche FACTUELLE basée UNIQUEMENT sur les données du corpus.

ANIMAL: {animal_name}

DONNÉES EXTRAITES DES RÉCITS (COSMOGONIE CHRISTOPHE FLAMINGO):
{json.dumps(animal_data, indent=2, ensure_ascii=False)}
{citations_text}

🚫 RÈGLES ABSOLUES - INTERDICTION STRICTE:
- N'invente AUCUNE information non présente dans les données ci-dessus
- Ne complète PAS avec des connaissances générales sur les animaux totems
- Ne mentionne PAS d'éléments, chakras, directions, saisons si NON documentés dans les données
- Ne propose PAS de rituels, invocations, offrandes si NON mentionnés dans les récits
- N'ajoute PAS de "symbolisme traditionnel" externe au corpus

✅ AUTORISÉ UNIQUEMENT:
- Reformuler ce qui est EXPLICITEMENT dans les données extraites
- Citer les extraits textuels fournis
- Synthétiser les patterns observés dans les récits sources

STRUCTURE DE LA FICHE (sections basées SUR CORPUS UNIQUEMENT):

## 1. Identification
- Nom: {animal_name}
- Fréquence: {animal_data.get('frequency', 0)} apparitions documentées
- Récits sources: {len(animal_data.get('recits_sources', []))} récits

## 2. Rôle Observé dans le Corpus (Cosmogonie Flamingo)
- **Relation au consultant**: {animal_data.get('relation_type', 'N/A')}
- **Mode d'action**: {', '.join(animal_data.get('mode_action', []))}
- **Filiation âge**: {animal_data.get('filiation_age', 'N/A')}

## 3. État Miroir Observé
> {animal_data.get('etat_miroir', 'Non documenté dans le corpus')}

*Rappel: L'état miroir reflète la pathologie/blocage du consultant (pratique Flamingo)*

## 4. Symbolique dans le Corpus
{animal_data.get('symbolique_specifique', 'Non documentée dans le corpus analysé')}

## 5. Citations Textuelles du Corpus
[Liste les citations EXACTES fournies ci-dessus avec leurs contextes]

## 6. Récits Sources
[Liste les récits où cet animal apparaît: {', '.join(animal_data.get('recits_sources', ['Non documenté']))}]

⚠️ Si une section manque de données, écris: "Non documenté dans le corpus analysé"

IMPORTANT: Génère UNIQUEMENT le contenu Markdown structuré (sections 1 à 6). Ne répète pas le titre principal."""

    system_prompt = """Tu es un analyste documentaire rigoureux, type NotebookLM.
Tu NE génères JAMAIS de contenu non sourcé dans les données fournies.
Tu restes STRICTEMENT fidèle aux données extraites du corpus.
Si une information n'est pas dans les données, tu écris "Non documenté dans le corpus analysé".
Tu NE complètes PAS avec des connaissances externes sur les animaux totems."""

    try:
        # Génération fiche
        card_content = llm_client.generate(
            prompt,
            system_prompt=system_prompt,
            temperature=0.3,  # Basse température pour rester factuel
            max_tokens=3072  # Augmenté pour citations
        )

        # Header fiche
        header = f"""---
animal: {animal_name}
relation_type: {animal_data.get('relation_type', 'N/A')}
frequency: {animal_data.get('frequency', 0)}
recits_sources: {len(animal_data.get('recits_sources', []))}
generated: {datetime.now().isoformat()}
source: Corpus Christophe Flamingo
---

# Fiche Animal de Pouvoir: {animal_name.upper()}

**⚠️ Fiche basée uniquement sur le corpus analysé - Aucune donnée externe ajoutée**

"""

        full_card = header + card_content

        # Sauvegarder Markdown
        safe_name = animal_name.lower().replace(' ', '_').replace('/', '_')
        card_file = output_dir / "animals" / f"{safe_name}.md"
        card_file.parent.mkdir(parents=True, exist_ok=True)

        with open(card_file, "w", encoding="utf-8") as f:
            f.write(full_card)

        # Sauvegarder JSON
        json_file = output_dir / "animals" / f"{safe_name}.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump({
                "animal": animal_name,
                "raw_data": animal_data,
                "card_content": card_content,
                "generated_at": datetime.now().isoformat()
            }, f, indent=2, ensure_ascii=False)

        logger.info(f"✓ Fiche générée: {card_file}")

        return card_file

    except Exception as e:
        logger.error(f"Erreur génération fiche {animal_name}: {e}")
        return None


def generate_healing_card(
    healing_name: str,
    healing_data: dict,
    llm_client: LMStudioClient,
    output_dir: Path
) -> Path:
    """Générer fiche exhaustive type de soin

    Args:
        healing_name: Nom type soin
        healing_data: Données extraites
        llm_client: Client LLM
        output_dir: Répertoire output

    Returns:
        Path vers fiche générée
    """
    logger.info(f"Génération fiche soin: {healing_name}")

    # Formater citations pour affichage
    citations_text = ""
    if "citations" in healing_data and len(healing_data["citations"]) > 0:
        citations_text = "\n\nCITATIONS TEXTUELLES DU CORPUS:\n"
        for i, citation in enumerate(healing_data["citations"], 1):
            citations_text += f"{i}. \"{citation.get('texte', 'N/A')}\"\n   Contexte: {citation.get('contexte', 'N/A')}\n\n"
    else:
        citations_text = "\n(Aucune citation extraite)\n"

    # Prompt génération fiche STRICTEMENT BASÉE CORPUS
    prompt = f"""Tu es un analyste documentaire STRICT. Génère une fiche FACTUELLE basée UNIQUEMENT sur les données du corpus.

TYPE DE SOIN: {healing_name}

DONNÉES EXTRAITES DES RÉCITS (COSMOGONIE CHRISTOPHE FLAMINGO):
{json.dumps(healing_data, indent=2, ensure_ascii=False)}
{citations_text}

🚫 RÈGLES ABSOLUES - INTERDICTION STRICTE:
- N'invente AUCUNE information non présente dans les données ci-dessus
- Ne complète PAS avec des connaissances générales sur les soins chamaniques
- Ne propose PAS de protocoles, préparations, contre-indications si NON documentés
- N'ajoute PAS de "durée typique", "variations", "adaptations" si non mentionnés dans les récits
- N'invente PAS d'indications thérapeutiques non présentes dans les données

✅ AUTORISÉ UNIQUEMENT:
- Reformuler ce qui est EXPLICITEMENT dans les données extraites
- Citer les extraits textuels fournis
- Synthétiser les patterns observés dans les récits sources

STRUCTURE DE LA FICHE (sections basées SUR CORPUS UNIQUEMENT):

## 1. Identification
- Nom: {healing_name}
- Fréquence: {healing_data.get('frequency', 0)} occurrences documentées
- Récits sources: {len(healing_data.get('recits_sources', []))} récits

## 2. Typologie Flamingo
- **Catégorie**: {healing_data.get('categorie', 'N/A')}
- **Monde astral**: {healing_data.get('monde_astral', 'N/A')}
- **Nature blocage**: {healing_data.get('nature_blocage', 'N/A')}
- **Couplage**: {healing_data.get('couplage', 'N/A')}

## 3. Âges Ciblés (Fragments d'Âme)
{', '.join(healing_data.get('ages_cibles', ['Non documenté']))}

## 4. Processus Clefs Observés
{', '.join(healing_data.get('processus_clefs', ['Non documenté']))}

## 5. Animaux Intervenants
{', '.join(healing_data.get('animaux_intervenants', ['Non documenté']))}

## 6. Citations Textuelles du Corpus
[Liste les citations EXACTES fournies ci-dessus avec leurs contextes]

## 7. Récits Sources
[Liste les récits où ce type de soin apparaît: {', '.join(healing_data.get('recits_sources', ['Non documenté']))}]

⚠️ Si une section manque de données, écris: "Non documenté dans le corpus analysé"

IMPORTANT: Génère UNIQUEMENT le contenu Markdown structuré (sections 1 à 7). Ne répète pas le titre principal."""

    system_prompt = """Tu es un analyste documentaire rigoureux, type NotebookLM.
Tu NE génères JAMAIS de contenu non sourcé dans les données fournies.
Tu restes STRICTEMENT fidèle aux données extraites du corpus.
Si une information n'est pas dans les données, tu écris "Non documenté dans le corpus analysé".
Tu NE complètes PAS avec des connaissances externes sur les soins chamaniques."""

    try:
        # Génération fiche
        card_content = llm_client.generate(
            prompt,
            system_prompt=system_prompt,
            temperature=0.3,  # Basse température pour rester factuel
            max_tokens=3072  # Augmenté pour citations
        )

        # Header fiche
        header = f"""---
healing_type: {healing_name}
categorie: {healing_data.get('categorie', 'N/A')}
monde_astral: {healing_data.get('monde_astral', 'N/A')}
frequency: {healing_data.get('frequency', 0)}
recits_sources: {len(healing_data.get('recits_sources', []))}
generated: {datetime.now().isoformat()}
source: Corpus Christophe Flamingo
---

# Fiche Type de Soin: {healing_name.upper()}

**⚠️ Fiche basée uniquement sur le corpus analysé - Aucune donnée externe ajoutée**

"""

        full_card = header + card_content

        # Sauvegarder Markdown
        safe_name = healing_name.lower().replace(' ', '_').replace('/', '_')
        card_file = output_dir / "healing_types" / f"{safe_name}.md"
        card_file.parent.mkdir(parents=True, exist_ok=True)

        with open(card_file, "w", encoding="utf-8") as f:
            f.write(full_card)

        # Sauvegarder JSON
        json_file = output_dir / "healing_types" / f"{safe_name}.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump({
                "healing_type": healing_name,
                "raw_data": healing_data,
                "card_content": card_content,
                "generated_at": datetime.now().isoformat()
            }, f, indent=2, ensure_ascii=False)

        logger.info(f"✓ Fiche générée: {card_file}")

        return card_file

    except Exception as e:
        logger.error(f"Erreur génération fiche {healing_name}: {e}")
        return None


def generate_index(
    animals_cards: list,
    healing_cards: list,
    output_dir: Path
):
    """Générer index global des fiches

    Args:
        animals_cards: Liste paths fiches animaux
        healing_cards: Liste paths fiches soins
        output_dir: Répertoire output
    """
    logger.info("Génération index global...")

    index_content = f"""# INDEX FICHES CHAMANIQUES
*Généré le {datetime.now().strftime('%Y-%m-%d %H:%M')}*

## Animaux Totems ({len(animals_cards)} fiches)

"""

    for card_path in sorted(animals_cards):
        if card_path:
            animal_name = card_path.stem.replace('_', ' ').title()
            rel_path = card_path.relative_to(output_dir)
            index_content += f"- [{animal_name}]({rel_path})\n"

    index_content += f"""
## Types de Soins ({len(healing_cards)} fiches)

"""

    for card_path in sorted(healing_cards):
        if card_path:
            healing_name = card_path.stem.replace('_', ' ').title()
            rel_path = card_path.relative_to(output_dir)
            index_content += f"- [{healing_name}]({rel_path})\n"

    index_content += """
---

*Ces fiches ont été générées automatiquement à partir de l'analyse des récits de soins chamaniques.*
"""

    index_file = output_dir / "INDEX.md"
    with open(index_file, "w", encoding="utf-8") as f:
        f.write(index_content)

    logger.info(f"✓ Index généré: {index_file}")


def main():
    """Point d'entrée CLI"""

    parser = argparse.ArgumentParser(
        description="Génération fiches animaux totems et types de soins",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemple d'usage:
  python scripts/generate_shamanic_cards.py --input data/shamanic_analysis
        """
    )

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Répertoire données analyse (animaux_pouvoir_raw_data.json, types_soins_raw_data.json)"
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Répertoire output fiches (défaut: <input>/cards)"
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else (input_path / "cards")

    # Vérifications
    animals_file = input_path / "animaux_pouvoir_raw_data.json"
    healing_file = input_path / "types_soins_raw_data.json"

    if not animals_file.exists() or not healing_file.exists():
        print(f"\n❌ Erreur: Fichiers de données manquants dans {input_path}")
        print(f"Attendu: animaux_pouvoir_raw_data.json, types_soins_raw_data.json")
        print(f"\nLancez d'abord: python scripts/analyze_shamanic_records.py")
        return 1

    # === Affichage configuration ===
    print("=" * 70)
    print("  GÉNÉRATION FICHES CHAMANIQUES")
    print("=" * 70)
    print(f"Input:        {input_path}")
    print(f"Output:       {output_path}")
    print("=" * 70)
    print()

    # Charger données
    with open(animals_file, "r", encoding="utf-8") as f:
        animals_data = json.load(f)

    with open(healing_file, "r", encoding="utf-8") as f:
        healing_data = json.load(f)

    print(f"Animaux à traiter:  {len(animals_data)}")
    print(f"Soins à traiter:    {len(healing_data)}")
    print()

    # === Initialisation LLM ===
    print("[1/3] Initialisation LLM...")
    try:
        llm_client = LMStudioClient()
        if not llm_client.test_connection():
            print("\n❌ LM Studio inaccessible. Lancez LM Studio avec un modèle chargé.")
            return 1
        print("✓ LM Studio connecté\n")
    except Exception as e:
        print(f"\n❌ Erreur initialisation LLM: {e}")
        return 1

    # === Génération fiches animaux ===
    print(f"[2/3] Génération {len(animals_data)} fiches animaux...")
    animals_cards = []
    for i, (animal_name, animal_info) in enumerate(animals_data.items(), 1):
        print(f"  [{i}/{len(animals_data)}] {animal_name}...")
        card_path = generate_animal_card(animal_name, animal_info, llm_client, output_path)
        if card_path:
            animals_cards.append(card_path)

    print(f"✓ {len(animals_cards)} fiches animaux générées\n")

    # === Génération fiches soins ===
    print(f"[3/3] Génération {len(healing_data)} fiches soins...")
    healing_cards = []
    for i, (healing_name, healing_info) in enumerate(healing_data.items(), 1):
        print(f"  [{i}/{len(healing_data)}] {healing_name}...")
        card_path = generate_healing_card(healing_name, healing_info, llm_client, output_path)
        if card_path:
            healing_cards.append(card_path)

    print(f"✓ {len(healing_cards)} fiches soins générées\n")

    # === Génération index ===
    generate_index(animals_cards, healing_cards, output_path)

    # === Résumé ===
    print("\n" + "=" * 70)
    print("  GÉNÉRATION TERMINÉE")
    print("=" * 70)
    print(f"Fiches animaux:     {len(animals_cards)} (→ {output_path}/animals/)")
    print(f"Fiches soins:       {len(healing_cards)} (→ {output_path}/healing_types/)")
    print(f"Index:              {output_path}/INDEX.md")
    print("=" * 70)
    print()

    return 0


if __name__ == "__main__":
    exit(main())
