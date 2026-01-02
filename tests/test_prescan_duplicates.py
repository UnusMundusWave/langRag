"""Tests unitaires pour prescan_files_for_duplicates()

Vérifie que la détection de doublons :
1. Fonctionne indépendamment des extensions (.pdf vs .md)
2. Détecte les doublons CROSS-PROFILE (pas seulement même profil)
3. Identifie correctement les nouveaux fichiers
"""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


class MockDocStore:
    """Mock DocStore pour tests"""

    def __init__(self, storage_dir: Path):
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def add_document(self, doc_id: str, source: str, profile: str):
        """Ajoute un document de test"""
        doc_path = self.storage_dir / f"{doc_id}.json"
        doc_data = {
            "doc_id": doc_id,
            "metadata": {
                "source": source,
                "profile": profile,
                "doc_id": doc_id
            },
            "chunks": []
        }
        with open(doc_path, 'w', encoding='utf-8') as f:
            json.dump(doc_data, f)


def prescan_files_for_duplicates(files, profile, docstore):
    """Version testable de prescan_files_for_duplicates()

    Copie de la fonction de app.py avec DOCSTORE passé en paramètre
    """
    if not docstore:
        return {
            "new_files": files,
            "duplicate_files": [],
            "duplicate_count": 0,
            "duplicate_profiles": {}
        }

    # Build map of existing source files (ALL profiles)
    existing_sources = {}  # filename_stem -> profile
    json_files = list(docstore.storage_dir.glob("*.json"))

    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                doc_data = json.load(f)
            metadata = doc_data.get('metadata', {})
            source = metadata.get('source', '')
            if source:
                # Extract filename stem (without extension)
                source_stem = Path(source).stem
                existing_profile = metadata.get('profile', 'unknown')
                existing_sources[source_stem] = existing_profile
        except Exception:
            continue

    # Filter files based on stem comparison
    new_files = []
    duplicate_files = []
    duplicate_profiles = {}

    for file_path in files:
        file_stem = file_path.stem
        if file_stem in existing_sources:
            duplicate_files.append(file_path)
            duplicate_profiles[file_path.name] = existing_sources[file_stem]
        else:
            new_files.append(file_path)

    return {
        "new_files": new_files,
        "duplicate_files": duplicate_files,
        "duplicate_count": len(duplicate_files),
        "duplicate_profiles": duplicate_profiles
    }


class TestPrescanDuplicates:
    """Tests pour prescan_files_for_duplicates()"""

    def test_extension_agnostic_matching(self):
        """TEST 1: Détecte doublons indépendamment de l'extension

        Scénario:
        - DocStore contient "Astrology_Book.md" (profil: astrology)
        - User uploade "Astrology_Book.pdf" (profil: astrology)
        → Doit détecter comme doublon
        """
        with TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Setup: DocStore avec document .md
            docstore = MockDocStore(tmpdir / "docstore")
            docstore.add_document(
                doc_id="doc_001",
                source="converted_md/Astrology_Book.md",
                profile="astrology"
            )

            # Test: Upload fichier .pdf avec même nom
            files_to_upload = [tmpdir / "Astrology_Book.pdf"]
            files_to_upload[0].touch()  # Créer fichier vide

            result = prescan_files_for_duplicates(
                files=files_to_upload,
                profile="astrology",
                docstore=docstore
            )

            # Vérifications
            assert result["duplicate_count"] == 1, \
                f"Expected 1 duplicate, got {result['duplicate_count']}"
            assert len(result["new_files"]) == 0, \
                f"Expected 0 new files, got {len(result['new_files'])}"
            assert "Astrology_Book.pdf" in result["duplicate_profiles"], \
                "Astrology_Book.pdf should be in duplicate_profiles"
            assert result["duplicate_profiles"]["Astrology_Book.pdf"] == "astrology", \
                "Duplicate profile should be 'astrology'"

    def test_cross_profile_detection(self):
        """TEST 2: Détecte doublons CROSS-PROFILE

        Scénario:
        - DocStore contient "Generic_Doc.md" (profil: generic)
        - User uploade "Generic_Doc.pdf" (profil: astrology)
        → Doit détecter comme doublon ET signaler le profil original
        """
        with TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Setup: DocStore avec document profil "generic"
            docstore = MockDocStore(tmpdir / "docstore")
            docstore.add_document(
                doc_id="doc_002",
                source="converted_md/Generic_Doc.md",
                profile="generic"
            )

            # Test: Upload avec profil différent
            files_to_upload = [tmpdir / "Generic_Doc.pdf"]
            files_to_upload[0].touch()

            result = prescan_files_for_duplicates(
                files=files_to_upload,
                profile="astrology",  # Profil différent!
                docstore=docstore
            )

            # Vérifications
            assert result["duplicate_count"] == 1, \
                "Should detect duplicate even with different profile"
            assert result["duplicate_profiles"]["Generic_Doc.pdf"] == "generic", \
                "Should report original profile 'generic'"

    def test_multiple_files_mixed(self):
        """TEST 3: Mix de nouveaux fichiers et doublons

        Scénario:
        - DocStore contient: "Book_A.md", "Book_B.md"
        - User uploade: "Book_A.pdf" (doublon), "Book_C.pdf" (nouveau)
        → Doit séparer correctement
        """
        with TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Setup: DocStore avec 2 documents
            docstore = MockDocStore(tmpdir / "docstore")
            docstore.add_document("doc_a", "converted_md/Book_A.md", "astrology")
            docstore.add_document("doc_b", "converted_md/Book_B.md", "generic")

            # Test: 2 uploads (1 doublon, 1 nouveau)
            file_a = tmpdir / "Book_A.pdf"  # Doublon
            file_c = tmpdir / "Book_C.pdf"  # Nouveau
            file_a.touch()
            file_c.touch()

            result = prescan_files_for_duplicates(
                files=[file_a, file_c],
                profile="astrology",
                docstore=docstore
            )

            # Vérifications
            assert result["duplicate_count"] == 1
            assert len(result["new_files"]) == 1
            assert result["new_files"][0].name == "Book_C.pdf"
            assert result["duplicate_files"][0].name == "Book_A.pdf"

    def test_all_new_files(self):
        """TEST 4: Tous les fichiers sont nouveaux

        Scénario:
        - DocStore vide
        - User uploade 3 fichiers
        → Tous doivent être marqués "nouveaux"
        """
        with TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Setup: DocStore vide
            docstore = MockDocStore(tmpdir / "docstore")

            # Test: 3 nouveaux fichiers
            files = [tmpdir / f"New_{i}.pdf" for i in range(3)]
            for f in files:
                f.touch()

            result = prescan_files_for_duplicates(
                files=files,
                profile="astrology",
                docstore=docstore
            )

            # Vérifications
            assert result["duplicate_count"] == 0
            assert len(result["new_files"]) == 3
            assert result["duplicate_profiles"] == {}

    def test_case_sensitivity(self):
        """TEST 5: Sensibilité à la casse (OS-dependent)

        Scénario:
        - DocStore contient "astrology_book.md" (lowercase)
        - User uploade "Astrology_Book.pdf" (capitalized)
        → Comportement dépend de l'OS (Linux: différents, Windows: same)

        Note: Ce test documente le comportement actuel
        """
        with TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Setup
            docstore = MockDocStore(tmpdir / "docstore")
            docstore.add_document(
                "doc_lower",
                "converted_md/astrology_book.md",
                "astrology"
            )

            # Test
            file_upper = tmpdir / "Astrology_Book.pdf"
            file_upper.touch()

            result = prescan_files_for_duplicates(
                files=[file_upper],
                profile="astrology",
                docstore=docstore
            )

            # Documentation du comportement
            import platform
            if platform.system() == "Windows":
                # Windows: case-insensitive filesystem
                # Path.stem peut normaliser ou non selon implémentation
                print("Windows: comportement case-insensitive attendu")
            else:
                # Linux/Mac: case-sensitive
                assert result["duplicate_count"] == 0, \
                    "On Linux, different case = different files"


def run_all_tests():
    """Exécute tous les tests et affiche résumé"""
    import sys

    test_class = TestPrescanDuplicates()
    tests = [
        ("Extension Agnostic (.pdf vs .md)", test_class.test_extension_agnostic_matching),
        ("Cross-Profile Detection", test_class.test_cross_profile_detection),
        ("Mixed New + Duplicates", test_class.test_multiple_files_mixed),
        ("All New Files", test_class.test_all_new_files),
        ("Case Sensitivity", test_class.test_case_sensitivity)
    ]

    print("=" * 70)
    print("TESTS UNITAIRES: prescan_files_for_duplicates()")
    print("=" * 70)

    passed = 0
    failed = 0

    for test_name, test_func in tests:
        try:
            test_func()
            print(f"[PASS] {test_name}")
            passed += 1
        except AssertionError as e:
            print(f"[FAIL] {test_name}")
            print(f"       Error: {e}")
            failed += 1
        except Exception as e:
            print(f"[ERROR] {test_name}")
            print(f"        {type(e).__name__}: {e}")
            failed += 1

    print("=" * 70)
    print(f"RESULTATS: {passed} passed, {failed} failed")
    print("=" * 70)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
