"""Diagnostic rapide du corpus astrologique"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager
from collections import Counter

print("="*70)
print("  DIAGNOSTIC CORPUS ASTROLOGIQUE")
print("="*70)

# Init
print("\n[1/3] Initialisation...")
em = EmbeddingManager()
vs = create_vectorstore_manager(em)

# Compter total
collection = vs.collection
all_count = collection.count()
print(f"✓ Total documents ChromaDB: {all_count:,}")

# Récupérer métadonnées astro
print("\n[2/3] Analyse corpus astrology...")
offset = 0
sources = []
profiles = []

while True:
    batch = collection.get(
        limit=1000,
        offset=offset,
        include=['metadatas']
    )
    if not batch['metadatas']:
        break

    for meta in batch['metadatas']:
        profile = meta.get('profile', 'unknown')
        source = meta.get('source', 'unknown')
        profiles.append(profile)
        if profile == 'astrology':
            sources.append(source)

    offset += 1000

# Stats par profil
print(f"\n=== RÉPARTITION PAR PROFIL ===")
profile_counts = Counter(profiles)
for prof, count in sorted(profile_counts.items(), key=lambda x: x[1], reverse=True):
    pct = count / all_count * 100
    print(f"  {prof:20} {count:6,} chunks ({pct:5.1f}%)")

# Stats astro par source
print(f"\n=== CORPUS ASTROLOGY: {len(sources):,} chunks ===")
source_counts = Counter(sources)

epubs = 0
pdfs = 0
autres = 0

for source, count in sorted(source_counts.items(), key=lambda x: x[1], reverse=True):
    filename = source.split('\\')[-1] if '\\' in source else source.split('/')[-1]
    ext = filename.split('.')[-1].upper() if '.' in filename else '?'

    if ext == 'EPUB':
        epubs += count
    elif ext == 'PDF':
        pdfs += count
    else:
        autres += count

    print(f"  [{ext:4}] {filename:50} {count:5,} chunks")

print(f"\n=== RÉSUMÉ ===")
print(f"EPUBs:  {epubs:6,} chunks")
print(f"PDFs:   {pdfs:6,} chunks")
print(f"Autres: {autres:6,} chunks")
print(f"TOTAL:  {len(sources):6,} chunks")

# Test retrieval
print(f"\n[3/3] Test retrieval avec query complexe...")
test_query = """Analyse thème natal:
Planètes: Lune Scorpion maison 2, Mercure Scorpion maison 2, Vénus Scorpion maison 3, Soleil Balance maison 2
Aspects: Lune conjonction Mercure, Saturne opposition Neptune, Pluton conjonction Ascendant
"""

results = vs.similarity_search(
    query=test_query,
    k=10,
    filter_dict={"profile": "astrology"}
)

print(f"✓ Retrieval: {len(results['documents'][0])} documents")
print(f"\nTop-5 distances:")
for i, dist in enumerate(results['distances'][0][:5], 1):
    preview = results['documents'][0][i-1][:80].replace('\n', ' ')
    print(f"  {i}. {dist:.3f} - {preview}...")

print("\n" + "="*70)
print("  DIAGNOSTIC TERMINÉ")
print("="*70)
