"""Analyze Child Chunk Size Distribution Per Document

Shows detailed statistics about child chunk sizes for each document.
"""
import sys
from pathlib import Path
import json

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.vectorstore_factory import create_vectorstore_manager
from src.core.embedding_manager import EmbeddingManager
from src.core.docstore_manager import DocStoreManager
from config.config import config

print("Initializing components...")
emb = EmbeddingManager()
vs = create_vectorstore_manager(emb, collection_mode='hierarchical')
ds = DocStoreManager(config.DOCSTORE_DIR)

print("\n" + "="*100)
print("ANALYSE DES CHILD CHUNKS PAR DOCUMENT")
print("="*100)

# Get all documents
json_files = list(ds.storage_dir.glob("*.json"))

print(f"\nAnalyzing {len(json_files)} documents...")
print("\n{:<45} {:<10} {:<10} {:<10} {:<10} {:<10}".format(
    "Doc ID", "Children", "Min", "Max", "Avg", "Median"
))
print("-" * 100)

all_chunk_sizes = []
tiny_chunks = []  # Track chunks with size < 10

for json_file in json_files:
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            doc_data = json.load(f)
    except:
        # Try without encoding
        with open(json_file, 'r') as f:
            doc_data = json.load(f)

    doc_id = doc_data['doc_id']

    # Get child chunks for this document
    children_for_doc = vs.child_collection.get(
        where={"doc_id": doc_id},
        include=['documents']
    )

    if not children_for_doc['ids']:
        print(f"{doc_id[:43]:<45} {'NO CHILDREN':>10}")
        continue

    child_sizes = [len(d) for d in children_for_doc['documents']]
    all_chunk_sizes.extend(child_sizes)

    # Track tiny chunks
    for i, size in enumerate(child_sizes):
        if size < 10:
            chunk_content = children_for_doc['documents'][i]
            tiny_chunks.append({
                'doc_id': doc_id,
                'size': size,
                'content': chunk_content
            })

    min_size = min(child_sizes)
    max_size = max(child_sizes)
    avg_size = sum(child_sizes) / len(child_sizes)
    median_size = sorted(child_sizes)[len(child_sizes)//2]

    print(f"{doc_id[:43]:<45} {len(child_sizes):>10} {min_size:>10} {max_size:>10} {avg_size:>10.0f} {median_size:>10}")

# Overall statistics
print("\n" + "="*100)
print("STATISTIQUES GLOBALES")
print("="*100)

if all_chunk_sizes:
    print(f"\nTotal child chunks analyzed: {len(all_chunk_sizes):,}")
    print(f"Min size: {min(all_chunk_sizes)} chars")
    print(f"Max size: {max(all_chunk_sizes)} chars")
    print(f"Average size: {sum(all_chunk_sizes)/len(all_chunk_sizes):.0f} chars")
    print(f"Median size: {sorted(all_chunk_sizes)[len(all_chunk_sizes)//2]} chars")

    # Distribution
    print("\nDistribution:")
    print(f"  < 10 chars (TRES ETRANGE): {len([s for s in all_chunk_sizes if s < 10])}")
    print(f"  10-50 chars (trop petit): {len([s for s in all_chunk_sizes if 10 <= s < 50])}")
    print(f"  50-200 chars (petit): {len([s for s in all_chunk_sizes if 50 <= s < 200])}")
    print(f"  200-400 chars (correct): {len([s for s in all_chunk_sizes if 200 <= s < 400])}")
    print(f"  400-600 chars (correct): {len([s for s in all_chunk_sizes if 400 <= s < 600])}")
    print(f"  >= 600 chars (grand): {len([s for s in all_chunk_sizes if s >= 600])}")

# Show tiny chunks
if tiny_chunks:
    print("\n" + "="*100)
    print("CHUNKS TRES ETRANGES (< 10 chars)")
    print("="*100)
    print(f"\nTotal: {len(tiny_chunks)} chunks")
    print("\nExamples (first 20):")
    print(f"\n{'Doc ID':<50} {'Size':<10} {'Content'}")
    print("-" * 100)

    for chunk in tiny_chunks[:20]:
        content_repr = repr(chunk['content'])[:40]
        print(f"{chunk['doc_id'][:48]:<50} {chunk['size']:<10} {content_repr}")

print("\n" + "="*100)
print("DIAGNOSTIC")
print("="*100)

# Diagnosis
issues = []

tiny_count = len([s for s in all_chunk_sizes if s < 10])
if tiny_count > 0:
    issues.append(f"PROBLEME: {tiny_count} chunks sont TRES PETITS (<10 chars)")
    issues.append("   -> Cela indique un probleme dans le chunking")
    issues.append("   -> Ces chunks ne peuvent pas contenir d'information utile")

very_small_count = len([s for s in all_chunk_sizes if 10 <= s < 100])
if very_small_count > 100:
    issues.append(f"PROBLEME: {very_small_count} chunks sont tres petits (10-100 chars)")
    issues.append("   -> Beaucoup trop de micro-chunks")

if issues:
    print("\nPROBLEMES DETECTES:\n")
    for issue in issues:
        print(issue)

    print("\nCAUSE PROBABLE:")
    print("  Les parent chunks etant ENORMES (taille de livres entiers),")
    print("  le splitter enfant essaie de les decouper en 400-char chunks.")
    print("  Mais a la fin du parent, il reste des fragments <10 chars.")

    print("\nSOLUTION:")
    print("  1. Corriger le chunking des parents (breakpoint_threshold = 50)")
    print("  2. Re-ingerer les documents avec les nouveaux parametres")
    print("  3. Les parents seront 2k-20k chars -> moins de fragments residuels")
else:
    print("\nChunking semble correct!")

print("="*100)
