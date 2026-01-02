"""Installation automatique de pandoc via pypandoc

Pandoc est requis pour lire les fichiers EPUB.
Ce script télécharge et installe pandoc automatiquement.
"""
import pypandoc
import sys

print("=" * 70)
print("  INSTALLATION PANDOC (pour support EPUB)")
print("=" * 70)
print()

print("[1/2] Téléchargement pandoc...")
print("Cela peut prendre 1-2 minutes...")
print()

try:
    # Télécharger pandoc dans le répertoire pypandoc
    pypandoc.download_pandoc()

    print()
    print("=" * 70)
    print("  INSTALLATION RÉUSSIE")
    print("=" * 70)
    print()
    print("Pandoc installé avec succès!")
    print()
    print("Vous pouvez maintenant ingérer des fichiers EPUB:")
    print("  python scripts\\ingest_astrology_corpus.py --input \"d:\\Resultats\\astro\" --reset")
    print()

except Exception as e:
    print()
    print("=" * 70)
    print("  ERREUR INSTALLATION")
    print("=" * 70)
    print()
    print(f"Erreur: {e}")
    print()
    print("Solution alternative:")
    print("  Téléchargez pandoc manuellement depuis:")
    print("  https://github.com/jgm/pandoc/releases/latest")
    print()
    sys.exit(1)
