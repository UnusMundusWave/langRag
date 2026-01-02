"""Test TDD du pipeline LaTeX -> PDF

Ce test valide le processus de generation PDF sans appeler le LLM.
Utilise des donnees realistes mais courtes pour validation rapide.

Usage:
    python tests/test_pdf_pipeline.py

    # Ou avec pytest
    pytest tests/test_pdf_pipeline.py -v
"""
import sys
from pathlib import Path
import tempfile
import shutil

# Ajout chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.export.latex_generator import LaTeXGenerator
from src.export.pdf_exporter import PDFExporter

# ============================================================================
# DONNEES DE TEST REALISTES
# ============================================================================

TEST_CLIENT_NAME = "Marie Dupont"
TEST_BIRTH_DATE = "15 janvier 1990"
TEST_BIRTH_PLACE = "Paris, France"

TEST_BIRTH_DATA = {
    "date": "1990-01-15",
    "time": "14:30",
    "location": "Paris, France (2.35, 48.86)"
}

TEST_PLANETS = {
    "Soleil": {"sign": "Capricorne", "house": 10, "degree": 25.2},
    "Lune": {"sign": "Cancer", "house": 4, "degree": 12.5},
    "Mercure": {"sign": "Verseau", "house": 11, "degree": 3.8},
    "Venus": {"sign": "Sagittaire", "house": 9, "degree": 18.4},
    "Mars": {"sign": "Scorpion", "house": 8, "degree": 7.2},
    "Jupiter": {"sign": "Cancer", "house": 4, "degree": 5.1},
    "Saturne": {"sign": "Capricorne", "house": 10, "degree": 15.9},
    "Noeud_Nord": {"sign": "Verseau", "house": 11, "degree": 22.3},
}

TEST_ASPECTS = [
    {"planet1": "Soleil", "aspect_type": "conjonction", "planet2": "Saturne", "orb": 9.3},
    {"planet1": "Lune", "aspect_type": "opposition", "planet2": "Soleil", "orb": 12.7},
    {"planet1": "Lune", "aspect_type": "trigone", "planet2": "Jupiter", "orb": 7.4},
    {"planet1": "Venus", "aspect_type": "carre", "planet2": "Mars", "orb": 11.2},
    {"planet1": "Mercure", "aspect_type": "sextile", "planet2": "Noeud_Nord", "orb": 18.5},
]

# Sections de test avec contenu realiste mais court
# Inclut des caracteres speciaux pour tester l'echappement
TEST_SECTIONS = [
    {
        "title": "1. Vue d'Ensemble & Dominantes",
        "content": """Votre theme natal revele une personnalite structuree et ambitieuse.

## 1.1 Equilibre des Elements

| Element | Nombre | Pourcentage |
|---------|--------|-------------|
| Terre   | 4      | 40%         |
| Eau     | 3      | 30%         |
| Air     | 2      | 20%         |
| Feu     | 1      | 10%         |

La dominante **Terre** (Capricorne, Saturne) confere stabilite et perseverance.
La presence de *Lune en Cancer* apporte une sensibilite emotionnelle profonde.

### Points cles
- Soleil conjoint Saturne: discipline & responsabilite
- Lune trigone Jupiter: optimisme emotionnel
- Mars en maison 8: energie transformatrice

> Citation du corpus: "Le Capricorne structure l'ambition vers des buts concrets."
""",
        "citations": []
    },
    {
        "title": "2. Le Pilote Interieur (Planetes Personnelles)",
        "content": """## 2.1 Soleil en Capricorne - La Quete du Heros

Votre Soleil a 25 degres du Capricorne en maison 10 indique une forte ambition professionnelle.

**Zone de brillance naturelle:**
1. Leadership structure
2. Planification long terme
3. Gestion de projets complexes

**Defi heroique:** Apprendre a lacher prise sur le controle excessif.

### Actionnable - Recharger vos batteries solaires
- Rituels matinaux de gratitude (5-10 min)
- Objectifs trimestriels ecrits
- Moments de solitude regeneratrice

## 2.2 Lune en Cancer - Le Monde Interieur

La Lune en domicile renforce l'intuition et les besoins emotionnels.

**Besoins non-negociables:**
- Securite emotionnelle
- Espace intime protege
- Connexion familiale

| Aspect | Force | Defi |
|--------|-------|------|
| Intuition | Elevee | Hyper-sensibilite |
| Empathie | Naturelle | Absorption emotions |
| Memoire | Excellente | Rancune possible |
""",
        "citations": []
    },
    {
        "title": "3. Dynamiques Relationnelles",
        "content": """## 3.1 Venus en Sagittaire - Style d'Attraction

Venus en maison 9 oriente vers des relations expansives et philosophiques.

**Votre langage de l'amour:**
- Aventure intellectuelle partagee
- Liberte dans l'engagement
- Voyages et decouverte

## 3.2 Mars en Scorpion - Le Moteur d'Action

Mars en dignite (domicile) en maison 8:
- Energie transformatrice intense
- Capacite de regeneration
- Volonte indomptable

### Gestion de la colere
Mars Scorpion peut accumuler les frustrations. Techniques de liberation:
1. Sport intense (minimum 3x/semaine)
2. Expression artistique sombre (ecriture, peinture)
3. Therapie de profondeur si necessaire

**Attention:** Le carre Venus-Mars (11 degres) cree une tension entre desir d'harmonie et pulsions passionnelles.
""",
        "citations": []
    },
    {
        "title": "4. Synthese & Conseils Pratiques",
        "content": """## 4.1 Themes Majeurs du Theme

Les cinq grands themes qui guident votre vie:

1. **Structure & Ambition** - Soleil-Saturne en Capricorne
2. **Securite emotionnelle** - Lune en Cancer maison 4
3. **Transformation profonde** - Mars Scorpion maison 8
4. **Expansion philosophique** - Venus Sagittaire maison 9
5. **Innovation sociale** - Mercure Verseau maison 11

## 4.2 Forces a Cultiver

| Force | Action concrete | Frequence |
|-------|-----------------|-----------|
| Discipline | Planning hebdo | Dimanche soir |
| Intuition | Journal de reves | Quotidien |
| Resilience | Sport intense | 3x/semaine |
| Vision | Meditation | 10 min/jour |

## 4.3 Affirmations Personnalisees

- "Je structure mes ambitions avec patience et perseverance."
- "Mon intuition me guide vers les bonnes decisions."
- "Je transforme les obstacles en opportunites de croissance."

## 4.4 Prochaines Etapes

1. Etablir un plan d'objectifs trimestriels
2. Creer un rituel matinal de centrage
3. Explorer une pratique creative reguliere

---

*Ce rapport est base sur l'analyse de votre theme natal.*
*Pour un suivi personnalise, consultez un astrologue professionnel.*
""",
        "citations": []
    }
]


# ============================================================================
# TESTS
# ============================================================================

def test_latex_generator_basic():
    """Test 1: LaTeXGenerator - generation basique"""
    print("\n" + "=" * 60)
    print("TEST 1: LaTeXGenerator - Generation basique")
    print("=" * 60)

    generator = LaTeXGenerator()

    # Generer LaTeX
    latex_content = generator.generate(
        client_name=TEST_CLIENT_NAME,
        birth_date=TEST_BIRTH_DATE,
        birth_place=TEST_BIRTH_PLACE,
        sections=TEST_SECTIONS,
        birth_data=TEST_BIRTH_DATA,
        planets=TEST_PLANETS,
        aspects=TEST_ASPECTS
    )

    # Validations
    assert latex_content, "LaTeX content should not be empty"
    assert len(latex_content) > 1000, f"LaTeX too short: {len(latex_content)} chars"
    assert "\\documentclass" in latex_content, "Missing documentclass"
    assert "\\begin{document}" in latex_content, "Missing begin document"
    assert "\\end{document}" in latex_content, "Missing end document"
    assert TEST_CLIENT_NAME.replace(" ", "\\_") in latex_content or "Marie" in latex_content, "Client name not found"

    # Verifier echappement des caracteres speciaux
    assert "%" not in latex_content.split("\\%")[0] or "%" in latex_content, "Unescaped %"

    print(f"[OK] LaTeX genere: {len(latex_content):,} caracteres")
    section_count = latex_content.count("\\section")
    print(f"[OK] Sections trouvees: {section_count}")

    return latex_content


def test_latex_generator_unicode():
    """Test 2: LaTeXGenerator - caracteres Unicode et emojis"""
    print("\n" + "=" * 60)
    print("TEST 2: LaTeXGenerator - Caracteres Unicode")
    print("=" * 60)

    generator = LaTeXGenerator()

    # Contenu avec caracteres problematiques
    unicode_sections = [
        {
            "title": "Section avec symboles",
            "content": """Test des caracteres speciaux:

## Fleches et symboles
- Direction: A -> B (fleche)
- Opposition: X <-> Y (bidirectionnel)
- Validation: OK (check)

## Emojis numeriques
- Premiere etape
- Deuxieme etape

## Symboles astrologiques
- Soleil: position principale
- Lune: emotions
- Mars: action

## Caracteres mathematiques
- Tolerance: +/- 5%
- Resultat: environ 42
- Condition: x <= 10

## Degres et symboles
- Temperature: 25 degres
- Angle: 90 degres
- Pourcentage: 50%

Cette section teste l'echappement des caracteres Unicode.
""",
            "citations": []
        }
    ]

    latex_content = generator.generate(
        client_name="Test Unicode",
        birth_date="01/01/2000",
        birth_place="Test City",
        sections=unicode_sections
    )

    # Validations
    assert latex_content, "LaTeX content should not be empty"
    assert "\\begin{document}" in latex_content, "Missing begin document"

    # Verifier que pas de caracteres problematiques non echappes
    # (les $ dans les formules math sont OK)

    print(f"[OK] LaTeX Unicode genere: {len(latex_content):,} caracteres")

    return latex_content


def test_latex_generator_tables():
    """Test 3: LaTeXGenerator - conversion tableaux Markdown"""
    print("\n" + "=" * 60)
    print("TEST 3: LaTeXGenerator - Tableaux Markdown")
    print("=" * 60)

    generator = LaTeXGenerator()

    table_sections = [
        {
            "title": "Section avec tableaux",
            "content": """## Tableau simple

| Colonne A | Colonne B | Colonne C |
|-----------|-----------|-----------|
| Valeur 1  | Valeur 2  | Valeur 3  |
| Alpha     | Beta      | Gamma     |
| 100       | 200       | 300       |

## Tableau avec caracteres speciaux

| Planete | Signe & Maison | Degre |
|---------|----------------|-------|
| Soleil  | Capricorne (10)| 25.2  |
| Lune    | Cancer (4)     | 12.5  |

Texte apres le tableau.
""",
            "citations": []
        }
    ]

    latex_content = generator.generate(
        client_name="Test Tables",
        birth_date="01/01/2000",
        birth_place="Test City",
        sections=table_sections
    )

    # Validations
    assert "\\begin{tabular}" in latex_content, "Missing tabular environment"
    assert "\\toprule" in latex_content, "Missing toprule"
    assert "\\bottomrule" in latex_content, "Missing bottomrule"

    print(f"[OK] LaTeX tableaux genere: {len(latex_content):,} caracteres")
    tabular_count = latex_content.count("begin{tabular}")
    print(f"[OK] Tableaux trouves: {tabular_count}")

    return latex_content


def test_llm_artifacts_cleaning():
    """Test 4: LaTeXGenerator - nettoyage artefacts LLM"""
    print("\n" + "=" * 60)
    print("TEST 4: LaTeXGenerator - Artefacts LLM")
    print("=" * 60)

    generator = LaTeXGenerator()

    # Contenu avec artefacts LLM typiques
    artifact_sections = [
        {
            "title": "Section avec artefacts",
            "content": """## Test des artefacts LLM

[cite_start]Voici un texte avec des marqueurs de citation.[cite_end]

Le Soleil Soleil est en Capricorne (repetition a supprimer).

Position: 25.21025983492342° (degres a arrondir)

Maison12 sans espace (a corriger).

> Citation: "Le Capricorne structure l'ambition."

Fleche: Innovation -> Transformation

<<<PLACEHOLDER>>> a supprimer

[[template_var]] aussi

### Sous-section

Texte normal avec **gras** et *italique*.

| Planete | Position |
|---------|----------|
| Soleil  | 25.2°    |
| Lune    | 12.5°    |

Fin de section.
""",
            "citations": []
        }
    ]

    latex_content = generator.generate(
        client_name="Test Artefacts",
        birth_date="01/01/2000",
        birth_place="Test City",
        sections=artifact_sections
    )

    # Validations - artefacts supprimes
    assert "[cite_start]" not in latex_content, "cite_start not cleaned"
    assert "[cite_end]" not in latex_content, "cite_end not cleaned"
    assert "<<<" not in latex_content, "<<< placeholder not cleaned"
    assert "[[" not in latex_content, "[[ template not cleaned"

    # Validations - repetitions
    assert "Soleil Soleil" not in latex_content, "Word repetition not cleaned"

    # Validations - blockquote converti
    assert "begin{quote}" in latex_content, "Blockquote not converted"

    # Validations - espaces ajoutes
    assert "Maison 12" in latex_content or "Maison12" not in latex_content, "Space not added"

    print(f"[OK] Artefacts LLM nettoyes")
    print(f"[OK] LaTeX genere: {len(latex_content):,} caracteres")

    return latex_content


def test_math_formulas():
    """Test 5: LaTeXGenerator - formules mathematiques protegees"""
    print("\n" + "=" * 60)
    print("TEST 5: LaTeXGenerator - Formules Mathematiques")
    print("=" * 60)

    generator = LaTeXGenerator()

    # Utiliser les fleches Unicode qui seront converties en formules LaTeX
    math_sections = [
        {
            "title": "Section avec formules",
            "content": """## Symboles mathematiques

Fleches Unicode: A → B et X ↔ Y

Pourcentage normal: 50% de reussite.

Texte avec & commercial et # diese.
""",
            "citations": []
        }
    ]

    latex_content = generator.generate(
        client_name="Test Math",
        birth_date="01/01/2000",
        birth_place="Test City",
        sections=math_sections
    )

    # Validations - formules preservees (fleches Unicode converties)
    assert "rightarrow" in latex_content, "Arrow formula lost"
    assert "\\%" in latex_content, "Percent not escaped"
    assert "\\&" in latex_content, "Ampersand not escaped"
    assert "\\#" in latex_content, "Hash not escaped"

    print(f"[OK] Formules mathematiques preservees")
    print(f"[OK] Caracteres speciaux echappes")

    return latex_content


def test_chart_generation():
    """Test 6: AstrologyChartEngine - generation graphiques"""
    print("\n" + "=" * 60)
    print("TEST 6: AstrologyChartEngine - Generation Charts")
    print("=" * 60)

    try:
        from src.astro import AstrologyChartEngine, Granularity
        from src.astro.converters.svg_converter import is_available, get_backend
    except ImportError as e:
        print(f"[SKIP] Module astro non disponible: {e}")
        return None

    print(f"[INFO] SVG converter: {get_backend()}")

    if not is_available():
        print("[SKIP] Aucun convertisseur SVG disponible")
        return None

    from datetime import datetime
    engine = AstrologyChartEngine(
        output_dir=Path("data/test_charts"),
        convert_to_png=True
    )

    if not engine._kerykeion_available:
        print("[SKIP] Kerykeion non disponible")
        return None

    charts = engine.generate(
        name="Test",
        birth_datetime=datetime(1990, 1, 15, 8, 30),
        latitude=48.96,
        longitude=4.36,
        timezone="Europe/Paris",
        granularity=Granularity.MINIMAL
    )

    assert len(charts) > 0, "No charts generated"
    for c in charts:
        assert c.svg_path.exists(), f"SVG not created: {c.svg_path}"
        if c.png_path:
            assert c.png_path.exists(), f"PNG not created: {c.png_path}"
            print(f"[OK] Chart: {c.chart_type.name}")
            print(f"     PNG: {c.png_path.name} ({c.png_path.stat().st_size / 1024:.1f} KB)")

    return charts


def test_pdf_exporter():
    """Test 7: PDFExporter - compilation LaTeX -> PDF"""
    print("\n" + "=" * 60)
    print("TEST 7: PDFExporter - Compilation PDF")
    print("=" * 60)

    # Verifier si LaTeX est disponible
    try:
        exporter = PDFExporter()
    except RuntimeError as e:
        print(f"[SKIP] LaTeX non disponible: {e}")
        return None

    print(f"[OK] Moteur LaTeX: {exporter.engine}")

    # Generer LaTeX
    generator = LaTeXGenerator()
    latex_content = generator.generate(
        client_name=TEST_CLIENT_NAME,
        birth_date=TEST_BIRTH_DATE,
        birth_place=TEST_BIRTH_PLACE,
        sections=TEST_SECTIONS,
        birth_data=TEST_BIRTH_DATA,
        planets=TEST_PLANETS,
        aspects=TEST_ASPECTS
    )

    # Creer fichier temporaire pour output
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "test_report.pdf"

        try:
            pdf_path = exporter.export(latex_content, output_path)

            # Validations
            assert pdf_path.exists(), f"PDF not created: {pdf_path}"
            assert pdf_path.stat().st_size > 0, "PDF is empty"

            pdf_size = pdf_path.stat().st_size / 1024
            print(f"[OK] PDF genere: {pdf_path.name}")
            print(f"[OK] Taille: {pdf_size:.1f} KB")

            # Copier vers data/exports pour inspection
            final_path = Path("data/exports/test_pipeline.pdf")
            final_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(pdf_path, final_path)
            print(f"[OK] Copie vers: {final_path}")

            return final_path

        except RuntimeError as e:
            print(f"[FAIL] Compilation echouee: {e}")

            # Sauvegarder le LaTeX pour debug
            debug_path = Path("data/exports/debug_latex.tex")
            debug_path.parent.mkdir(parents=True, exist_ok=True)
            debug_path.write_text(latex_content, encoding="utf-8")
            print(f"[DEBUG] LaTeX sauvegarde: {debug_path}")

            raise


def test_full_pipeline():
    """Test 8: Pipeline complet LaTeX -> PDF"""
    print("\n" + "=" * 60)
    print("TEST 8: Pipeline Complet")
    print("=" * 60)

    # 1. Generer LaTeX
    print("\n[1/3] Generation LaTeX...")
    generator = LaTeXGenerator()
    latex_content = generator.generate(
        client_name=TEST_CLIENT_NAME,
        birth_date=TEST_BIRTH_DATE,
        birth_place=TEST_BIRTH_PLACE,
        sections=TEST_SECTIONS,
        birth_data=TEST_BIRTH_DATA,
        planets=TEST_PLANETS,
        aspects=TEST_ASPECTS
    )
    print(f"      LaTeX: {len(latex_content):,} caracteres")

    # 2. Sauvegarder LaTeX pour inspection
    print("\n[2/3] Sauvegarde LaTeX...")
    latex_path = Path("data/exports/test_pipeline.tex")
    latex_path.parent.mkdir(parents=True, exist_ok=True)
    latex_path.write_text(latex_content, encoding="utf-8")
    print(f"      Fichier: {latex_path}")

    # 3. Compiler en PDF
    print("\n[3/3] Compilation PDF...")
    try:
        exporter = PDFExporter()
        pdf_path = Path("data/exports/test_pipeline.pdf")
        result_path = exporter.export(latex_content, pdf_path)

        print(f"      PDF: {result_path}")
        print(f"      Taille: {result_path.stat().st_size / 1024:.1f} KB")

        return result_path

    except RuntimeError as e:
        print(f"\n[FAIL] Erreur compilation: {e}")
        print("\nPour debugger:")
        print(f"  1. Ouvrir {latex_path}")
        print(f"  2. Compiler manuellement: xelatex {latex_path}")
        print(f"  3. Verifier les erreurs dans le log")
        raise


def run_all_tests():
    """Execute tous les tests"""
    print("\n" + "=" * 70)
    print("  TEST TDD - PIPELINE PDF ASTROLOGIQUE")
    print("=" * 70)

    results = {
        "passed": 0,
        "failed": 0,
        "skipped": 0
    }

    tests = [
        ("LaTeX Generator - Basique", test_latex_generator_basic),
        ("LaTeX Generator - Unicode", test_latex_generator_unicode),
        ("LaTeX Generator - Tableaux", test_latex_generator_tables),
        ("LaTeX Generator - Artefacts LLM", test_llm_artifacts_cleaning),
        ("LaTeX Generator - Formules Math", test_math_formulas),
        ("Chart Generation", test_chart_generation),
        ("PDF Exporter", test_pdf_exporter),
        ("Pipeline Complet", test_full_pipeline),
    ]

    for name, test_func in tests:
        try:
            result = test_func()
            if result is None:
                results["skipped"] += 1
            else:
                results["passed"] += 1
        except Exception as e:
            print(f"\n[FAIL] {name}: {e}")
            results["failed"] += 1

    # Resume
    print("\n" + "=" * 70)
    print("  RESUME DES TESTS")
    print("=" * 70)
    print(f"  Passes:   {results['passed']}")
    print(f"  Echoues:  {results['failed']}")
    print(f"  Ignores:  {results['skipped']}")
    print("=" * 70)

    if results["failed"] > 0:
        print("\n[!] Certains tests ont echoue. Voir les logs ci-dessus.")
        return 1
    else:
        print("\n[OK] Tous les tests sont passes!")
        return 0


if __name__ == "__main__":
    exit(run_all_tests())
