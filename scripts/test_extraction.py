"""Test rapide extraction interprétations"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
logging.basicConfig(level=logging.INFO)

from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager
from src.core.llm_client import LMStudioClient

print("="*70)
print("  TEST EXTRACTION INTERPRÉTATIONS")
print("="*70)

# Init
print("\n[1/3] Init composants...")
em = EmbeddingManager()
vs = create_vectorstore_manager(em)
llm = LMStudioClient()

# Test query
test_query = """Analyse thème natal Scorpion:
Lune Scorpion maison 2 (4.6°)
Mercure Scorpion maison 2 (3.8°)
Vénus Scorpion maison 3 (10.2°)
Pluton Balance conjoint Ascendant Vierge
Saturne Gémeaux opposition Neptune Sagittaire
"""

print(f"\n[2/3] Retrieval top-100...")
results = vs.similarity_search(
    query=test_query,
    k=100,
    filter_dict={"profile": "astrology"}
)

print(f"✓ Récupéré {len(results['documents'][0])} documents")
print(f"  Distances: {results['distances'][0][:5]}")

# Trier par distance (comme dans le code)
docs_with_dist = [
    (doc, dist) for doc, dist in zip(results['documents'][0], results['distances'][0])
]
sorted_docs = sorted(docs_with_dist, key=lambda x: x[1])
top_20 = sorted_docs[:20]

print(f"\n[3/3] Top-20 documents pour extraction:")
for i, (doc, dist) in enumerate(top_20[:5], 1):
    preview = doc[:100].replace('\n', ' ')
    print(f"  {i}. {dist:.3f} - {preview}...")

# Calcul tokens approximatif
total_chars = sum(len(doc) for doc, _ in top_20)
approx_tokens = total_chars / 4  # ~4 chars/token

print(f"\n=== STATS EXTRACTION ===")
print(f"Documents extraction: 20 (sur 100 récupérés)")
print(f"Caractères total:     {total_chars:,}")
print(f"Tokens approx:        {approx_tokens:,.0f}")
print(f"Context LLM:          8,192 tokens")
print(f"Marge sécurité:       {8192 - approx_tokens:,.0f} tokens")

if approx_tokens > 6000:
    print("\n⚠️  WARNING: Prompt proche limite, risque troncature!")
else:
    print("\n✓ Prompt tient dans context window")

print("\n" + "="*70)
