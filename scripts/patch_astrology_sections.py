"""Script pour appliquer l'architecture à 8 sections dans astrology_graph.py

Usage:
    python scripts/patch_astrology_sections.py
"""
import sys
from pathlib import Path

# Ajout chemin parent
sys.path.insert(0, str(Path(__file__).parent.parent))

def main():
    print("=" * 70)
    print("  PATCH ASTROLOGY GRAPH - GÉNÉRATION EN 8 SECTIONS")
    print("=" * 70)
    print()

    astro_file = Path("src/graphs/profiles/astrology_graph.py")
    sections_file = Path("src/graphs/profiles/astrology_graph_sections.py")

    if not astro_file.exists():
        print(f"[ERROR] Fichier introuvable: {astro_file}")
        return 1

    if not sections_file.exists():
        print(f"[ERROR] Fichier sections introuvable: {sections_file}")
        return 1

    # Backup
    backup_file = astro_file.with_suffix(".py.backup")
    print(f"[1/4] Backup: {astro_file} -> {backup_file}")
    with open(astro_file, "r", encoding="utf-8") as f:
        content = f.read()
    with open(backup_file, "w", encoding="utf-8") as f:
        f.write(content)

    # Lire fonctions sections
    print(f"[2/4] Lecture fonctions sections...")
    with open(sections_file, "r", encoding="utf-8") as f:
        sections_code = f.read()

    # Extraire les fonctions (après la docstring)
    start_marker = 'def _generate_section_1_vue_ensemble'
    if start_marker not in sections_code:
        print(f"[ERROR] Marker introuvable: {start_marker}")
        return 1

    functions_code = sections_code[sections_code.find(start_marker):]

    # Insérer après _merge_interpretations
    print(f"[3/4] Insertion fonctions sections dans astrology_graph.py...")

    # Trouver position d'insertion (après _merge_interpretations)
    insert_marker = "    def _generate_analysis(self, state: AstrologyState) -> AstrologyState:"

    if insert_marker not in content:
        print(f"[ERROR] Fonction _generate_analysis introuvable")
        return 1

    # Remplacer _generate_analysis par les 8 sections + assemblage
    parts = content.split(insert_marker)
    if len(parts) != 2:
        print(f"[ERROR] Split failed")
        return 1

    before = parts[0]

    # Trouver la fin de _generate_analysis (prochaine fonction ou fin de classe)
    after_func = parts[1]
    # Chercher prochaine fonction de même niveau (4 espaces d'indentation)
    next_func_marker = "\n    def _"
    if next_func_marker in after_func:
        end_pos = after_func.find(next_func_marker)
        after = after_func[end_pos:]
    else:
        # Sinon, fin de classe
        after = ""

    # Insérer nouvelles fonctions
    new_content = before + "\n\n    # ========================================\n"
    new_content += "    # GÉNÉRATION PAR SECTIONS (8 sections)\n"
    new_content += "    # ========================================\n\n"

    # Indenter les fonctions (4 espaces car méthodes de classe)
    indented_functions = "\n".join([
        "    " + line if line.strip() else line
        for line in functions_code.split("\n")
    ])

    new_content += indented_functions
    new_content += after

    # Modifier le workflow du graphe
    print(f"[4/4] Modification workflow du graphe...")

    # Chercher _build_graph
    build_graph_marker = "    def _build_graph(self) -> StateGraph:"
    if build_graph_marker in new_content:
        # Remplacer l'ancien workflow par le nouveau
        workflow_old = """        # Flow
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "extract_planets_personal")
        workflow.add_edge("extract_planets_personal", "extract_planets_transpersonal")
        workflow.add_edge("extract_planets_transpersonal", "extract_aspects")
        workflow.add_edge("extract_aspects", "extract_houses_angles")
        workflow.add_edge("extract_houses_angles", "extract_karmic")
        workflow.add_edge("extract_karmic", "extract_dominants")
        workflow.add_edge("extract_dominants", "merge")
        workflow.add_edge("merge", "generate")
        workflow.add_edge("generate", END)"""

        workflow_new = """        # Flow avec 8 sections de génération
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "extract_planets_personal")
        workflow.add_edge("extract_planets_personal", "extract_planets_transpersonal")
        workflow.add_edge("extract_planets_transpersonal", "extract_aspects")
        workflow.add_edge("extract_aspects", "extract_houses_angles")
        workflow.add_edge("extract_houses_angles", "extract_karmic")
        workflow.add_edge("extract_karmic", "extract_dominants")
        workflow.add_edge("extract_dominants", "merge")

        # Génération séquentielle des 8 sections
        workflow.add_edge("merge", "generate_section_1")
        workflow.add_edge("generate_section_1", "generate_section_2")
        workflow.add_edge("generate_section_2", "generate_section_3")
        workflow.add_edge("generate_section_3", "generate_section_4")
        workflow.add_edge("generate_section_4", "generate_section_5")
        workflow.add_edge("generate_section_5", "generate_section_6")
        workflow.add_edge("generate_section_6", "generate_section_7")
        workflow.add_edge("generate_section_7", "generate_section_8")
        workflow.add_edge("generate_section_8", "assemble_report")
        workflow.add_edge("assemble_report", END)"""

        new_content = new_content.replace(workflow_old, workflow_new)

        # Ajouter les nodes au workflow
        nodes_old = """        workflow.add_node("merge", self._merge_interpretations)
        workflow.add_node("generate", self._generate_analysis)"""

        nodes_new = """        workflow.add_node("merge", self._merge_interpretations)

        # Nodes de génération par section
        workflow.add_node("generate_section_1", self._generate_section_1_vue_ensemble)
        workflow.add_node("generate_section_2", self._generate_section_2_configurations)
        workflow.add_node("generate_section_3", self._generate_section_3_planetes_personnelles)
        workflow.add_node("generate_section_4", self._generate_section_4_planetes_transpersonnelles)
        workflow.add_node("generate_section_5", self._generate_section_5_dynamiques_relationnelles)
        workflow.add_node("generate_section_6", self._generate_section_6_secteurs_vie)
        workflow.add_node("generate_section_7", self._generate_section_7_chemin_karmique)
        workflow.add_node("generate_section_8", self._generate_section_8_synthese)
        workflow.add_node("assemble_report", self._assemble_final_report)"""

        new_content = new_content.replace(nodes_old, nodes_new)

    # Sauvegarder
    with open(astro_file, "w", encoding="utf-8") as f:
        f.write(new_content)

    print()
    print("=" * 70)
    print("  PATCH APPLIQUE AVEC SUCCES")
    print("=" * 70)
    print()
    print(f"[OK] Backup sauvegarde: {backup_file}")
    print(f"[OK] Fichier patche: {astro_file}")
    print()
    print("NOUVELLE ARCHITECTURE:")
    print("  - 8 sections de génération (max 4096 tokens chacune)")
    print("  - Total possible: ~32,000 tokens (vs 8,192 avant)")
    print("  - Assemblage final automatique")
    print()
    print("PROCHAINE ÉTAPE:")
    print("  python scripts/analyze_astrology_chart.py --chart data/Christophe_1971-10-20.json --output data/christophe_full.md")
    print()
    print("=" * 70)

    return 0


if __name__ == "__main__":
    exit(main())
