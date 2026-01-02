"""Test PDF Export - Sans LLM, données mockées"""
import sys
import os
from pathlib import Path

# Fix Windows encoding
if sys.platform == "win32":
    os.environ["PYTHONIOENCODING"] = "utf-8"
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Setup path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.export.latex_generator import LaTeXGenerator
from src.export.pdf_exporter import PDFExporter


def test_latex_escape():
    """Test échappement caractères spéciaux LaTeX"""
    gen = LaTeXGenerator()

    # Cas problématiques
    test_cases = [
        ("Noeud_Nord", r"Noeud\_Nord"),
        ("100%", r"100\%"),
        ("Mars & Vénus", r"Mars \& Vénus"),
        ("$500", r"\$500"),
        ("C#", r"C\#"),
        ("a^2", r"a\textasciicircum{}2"),
        ("25°", r"25\textdegree{}"),
        ("test_var_name", r"test\_var\_name"),
    ]

    print("=" * 60)
    print("TEST: Echappement LaTeX")
    print("=" * 60)

    all_passed = True
    for input_text, expected in test_cases:
        result = gen._escape_latex(input_text)
        status = "[OK]" if result == expected else "[FAIL]"
        if result != expected:
            all_passed = False
        print(f"{status} '{input_text}' -> '{result}' (attendu: '{expected}')")

    return all_passed


def test_footnotes_embedding():
    """Test intégration des footnotes académiques"""
    gen = LaTeXGenerator()

    print("\n" + "=" * 60)
    print("TEST: Footnotes Academiques")
    print("=" * 60)

    # Contenu simple avec citations
    content = "Ceci est un texte de test. Suite du paragraphe."
    citations = [
        {"source": "Livre Test", "details": "p. 42"},
        {"source": "Autre Source", "details": "Ch. 3"}
    ]

    result = gen._embed_citations_as_footnotes(content, citations)

    # Vérifier que les footnotes sont présentes
    if r"\footnote{" in result:
        print("[OK] Footnotes inserees dans le contenu")
    else:
        print("[FAIL] Footnotes non inserees!")
        return False

    # Vérifier le nombre de footnotes
    footnote_count = result.count(r"\footnote{")
    if footnote_count == 2:
        print(f"[OK] {footnote_count} footnotes trouvees (attendu: 2)")
    else:
        print(f"[FAIL] {footnote_count} footnotes trouvees (attendu: 2)")
        return False

    # Vérifier le contenu des footnotes
    if "Livre Test" in result and "p. 42" in result:
        print("[OK] Contenu citation 1 correct")
    else:
        print("[FAIL] Contenu citation 1 incorrect")
        return False

    print(f"Resultat: {result[:100]}...")
    return True


def test_latex_generation():
    """Test génération LaTeX avec données mockées"""
    gen = LaTeXGenerator()

    # Données de test avec caractères problématiques
    mock_planets = {
        "Soleil": {"sign": "Capricorne", "house": 12, "degree": 25.2},
        "Lune": {"sign": "Bélier", "house": 2, "degree": 18.8},
        "Noeud_Nord": {"sign": "Balance", "house": 8, "degree": 1.2},  # _ problématique
        "Chiron": {"sign": "Scorpion", "house": 8, "degree": 1.2},
    }

    mock_aspects = [
        {"planet1": "Mercure", "aspect_type": "carré", "planet2": "Mars", "orb": 0.1},
        {"planet1": "Noeud_Nord", "aspect_type": "conjonction", "planet2": "Mars", "orb": 2.1},
    ]

    # Contenu avec VRAI Markdown comme le LLM genere
    mock_sections = [
        {
            "title": "Section 1 - Vue d'ensemble",
            "content": """Ceci est un test avec du **texte en gras** et *italique*.

### Sous-titre important

Voici une liste:
- Premier element avec **gras**
- Deuxieme element
- Troisieme avec 100% de confiance

| Planete | Signe | Maison |
|---------|-------|--------|
| Soleil | Capricorne | 12 |
| Lune | Belier | 2 |
| Noeud_Nord | Balance | 8 |

Et une liste numerotee:
1. Premiere etape
2. Deuxieme etape
3. Troisieme etape""",
            "citations": []
        },
        {
            "title": "Section 2 - Les Noeuds & Chiron",
            "content": """Le **Noeud_Nord** en Balance indique une mission d'equilibre.

---

### Points cles

- Mission: *harmonie relationnelle*
- Defi: eviter le conflit
- Force: diplomatie

| Aspect | Planete 1 | Planete 2 | Orbe |
|--------|-----------|-----------|------|
| Carre | Mars | Saturne | 1.1 |
| Trigone | Jupiter | Neptune | 2.5 |""",
            "citations": [
                {"source": "L'Astrologie Karmique", "details": "Ch. 3, p. 127"},
                {"source": "Les Noeuds Lunaires", "details": "p. 42-45"}
            ]
        },
        {
            "title": "Section 3 - Synthese",
            "content": """Cette configuration astrologique revele un potentiel exceptionnel.

Le natif possede une capacite naturelle a equilibrer les energies opposees.

### Recommandations

1. Cultiver la patience
2. Developper l'intuition
3. Pratiquer la meditation""",
            "citations": [
                {"source": "Manuel d'Astrologie Moderne", "details": "2e edition, p. 234"},
                {"source": "Traite des Aspects Planetaires", "details": "Ch. 7"},
                {"source": "Jung & l'Astrologie", "details": "p. 89"}
            ]
        }
    ]

    mock_birth_data = {
        "date": "1997-01-15",
        "time": "08:48",
        "location": "Châlons-en-Champagne, FR"
    }

    print("\n" + "=" * 60)
    print("TEST: Generation LaTeX")
    print("=" * 60)

    try:
        latex = gen.generate(
            client_name="Test_Client",
            birth_date="15 janvier 1997",
            birth_place="Châlons-en-Champagne",
            sections=mock_sections,
            birth_data=mock_birth_data,
            planets=mock_planets,
            aspects=mock_aspects
        )

        print(f"[OK] LaTeX genere: {len(latex)} caracteres")

        # Vérifier que les _ sont échappés
        if r"Noeud\_Nord" in latex:
            print("[OK] Noeud_Nord correctement echappe")
        else:
            print("[FAIL] Noeud_Nord NON echappe!")
            return False

        if r"Test\_Client" in latex:
            print("[OK] Test_Client correctement echappe")
        else:
            print("[FAIL] Test_Client NON echappe!")
            return False

        # Sauvegarder pour inspection
        output_path = Path(__file__).parent.parent / "data" / "test_output.tex"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(latex, encoding="utf-8")
        print(f"[OK] LaTeX sauvegarde: {output_path}")

        return True

    except Exception as e:
        print(f"[FAIL] Erreur generation LaTeX: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_pdf_compilation():
    """Test compilation PDF"""
    print("\n" + "=" * 60)
    print("TEST: Compilation PDF")
    print("=" * 60)

    # Lire le LaTeX généré
    tex_path = Path(__file__).parent.parent / "data" / "test_output.tex"
    if not tex_path.exists():
        print("[FAIL] Fichier LaTeX non trouve, lancez test_latex_generation d'abord")
        return False

    latex_content = tex_path.read_text(encoding="utf-8")

    try:
        exporter = PDFExporter()
        pdf_path = Path(__file__).parent.parent / "data" / "test_output.pdf"

        # La methode export() retourne le path ou leve une exception
        result_path = exporter.export(
            latex_content=latex_content,
            output_path=pdf_path
        )

        if result_path and result_path.exists():
            print(f"[OK] PDF genere: {result_path} ({result_path.stat().st_size} bytes)")
            return True
        else:
            print("[FAIL] Compilation PDF echouee - fichier non cree")
            return False

    except RuntimeError as e:
        print(f"[FAIL] Compilation LaTeX echouee: {e}")
        return False
    except Exception as e:
        print(f"[FAIL] Erreur compilation PDF: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """Execute tous les tests"""
    print("\n" + "=" * 60)
    print("  TESTS PDF EXPORT - Mode TDD")
    print("=" * 60)

    results = []

    # Test 1: Echappement
    results.append(("Echappement LaTeX", test_latex_escape()))

    # Test 2: Footnotes académiques
    results.append(("Footnotes Academiques", test_footnotes_embedding()))

    # Test 3: Generation LaTeX
    results.append(("Generation LaTeX", test_latex_generation()))

    # Test 4: Compilation PDF
    results.append(("Compilation PDF", test_pdf_compilation()))

    # Resume
    print("\n" + "=" * 60)
    print("  RESUME")
    print("=" * 60)

    all_passed = True
    for name, passed in results:
        status = "[PASS]" if passed else "[FAIL]"
        print(f"{status}: {name}")
        if not passed:
            all_passed = False

    print("=" * 60)
    if all_passed:
        print("[OK] TOUS LES TESTS PASSENT")
    else:
        print("[FAIL] CERTAINS TESTS ECHOUENT")
    print("=" * 60)

    return all_passed


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
