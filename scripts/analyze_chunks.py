"""Analyze Chunk Sizes and Distribution

Analyzes parent and child chunks to detect issues with chunking strategy.

Usage:
    python scripts/analyze_chunks.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.vectorstore_factory import create_vectorstore_manager
from src.core.embedding_manager import EmbeddingManager
from src.core.docstore_manager import DocStoreManager
from config.config import config

print("Initializing components...")
emb = EmbeddingManager()
vs = create_vectorstore_manager(emb, collection_mode='hierarchical')
ds = DocStoreManager(config.DOCSTORE_DIR)

print("\n" + "="*80)
print("ANALYSE DE LA DISTRIBUTION DES CHUNKS")
print("="*80)

# Overall stats
parent_count = vs.parent_collection.count()
child_count = vs.child_collection.count()

print(f"\nStatistiques Globales:")
print(f"  Total parent chunks: {parent_count:,}")
print(f"  Total child chunks: {child_count:,}")
print(f"  Ratio child:parent = {child_count/max(parent_count,1):.1f}:1")

# Get all parent chunks
print("\nAnalyse des Parent Chunks...")
parents = vs.parent_collection.get(include=['documents', 'metadatas'])

if parents['documents']:
    parent_sizes = [len(d) for d in parents['documents']]

    print(f"\nParent Chunks ({len(parent_sizes)} chunks):")
    print(f"  Min: {min(parent_sizes):,} chars")
    print(f"  Max: {max(parent_sizes):,} chars")
    print(f"  Moyenne: {sum(parent_sizes)/len(parent_sizes):,.0f} chars")
    print(f"  Mediane: {sorted(parent_sizes)[len(parent_sizes)//2]:,} chars")

    # Distribution
    very_small = len([s for s in parent_sizes if s < 1000])
    small = len([s for s in parent_sizes if 1000 <= s < 5000])
    medium = len([s for s in parent_sizes if 5000 <= s < 50000])
    large = len([s for s in parent_sizes if 50000 <= s < 200000])
    very_large = len([s for s in parent_sizes if s >= 200000])

    print(f"\n  Distribution:")
    print(f"    < 1,000 chars (tres petit): {very_small}")
    print(f"    1,000-5,000 chars (petit): {small}")
    print(f"    5,000-50,000 chars (moyen): {medium}")
    print(f"    50,000-200,000 chars (grand): {large}")
    print(f"    >= 200,000 chars (ENORME): {very_large}")

    if very_large > 0:
        print(f"\n  WARNING PROBLEME: {very_large} parents sont ENORMES (>=200k chars)")
        print(f"      Cela correspond a la taille d'un livre ENTIER!")

# Get all child chunks
print("\nAnalyse des Child Chunks...")
children = vs.child_collection.get(limit=10000, include=['documents', 'metadatas'])

if children['documents']:
    child_sizes = [len(d) for d in children['documents']]

    print(f"\nChild Chunks (echantillon de {len(child_sizes)} chunks):")
    print(f"  Min: {min(child_sizes):,} chars")
    print(f"  Max: {max(child_sizes):,} chars")
    print(f"  Moyenne: {sum(child_sizes)/len(child_sizes):,.0f} chars")
    print(f"  Mediane: {sorted(child_sizes)[len(child_sizes)//2]:,} chars")

    # Distribution
    very_small = len([s for s in child_sizes if s < 200])
    small = len([s for s in child_sizes if 200 <= s < 500])
    medium = len([s for s in child_sizes if 500 <= s < 1000])
    large = len([s for s in child_sizes if 1000 <= s < 2000])
    very_large = len([s for s in child_sizes if s >= 2000])

    print(f"\n  Distribution:")
    print(f"    < 200 chars (tres petit): {very_small}")
    print(f"    200-500 chars (petit): {small}")
    print(f"    500-1,000 chars (moyen): {medium}")
    print(f"    1,000-2,000 chars (grand): {large}")
    print(f"    >= 2,000 chars (tres grand): {very_large}")

# Document-level analysis
print("\nAnalyse par Document...")
print(f"\n{'Doc ID':<35} {'Doc Size':>12} {'Parents':>10} {'Children':>10} {'Ratio':>8}")
print("-" * 80)

json_files = list(ds.storage_dir.glob("*.json"))[:10]  # First 10 docs

for json_file in json_files:
    import json
    with open(json_file, 'r') as f:
        doc_data = json.load(f)

    doc_id = doc_data['doc_id']
    doc_size = len(doc_data['content'])

    # Count chunks for this doc
    parents_for_doc = vs.parent_collection.get(
        where={"doc_id": doc_id},
        include=['documents']
    )
    p_count = len(parents_for_doc['ids'])

    children_for_doc = vs.child_collection.get(
        where={"doc_id": doc_id},
        include=[]
    )
    c_count = len(children_for_doc['ids'])

    ratio = c_count / max(p_count, 1)

    # Check if parent size ≈ document size
    if parents_for_doc['documents']:
        parent_sizes_doc = [len(d) for d in parents_for_doc['documents']]
        avg_parent = sum(parent_sizes_doc) / len(parent_sizes_doc)

        if avg_parent > doc_size * 0.8:  # Parent is 80%+ of document
            warning = "WARNING PARENT ~ DOC!"
        else:
            warning = ""
    else:
        warning = "ERROR NO PARENTS"

    print(f"{doc_id[:33]:<35} {doc_size:>12,} {p_count:>10} {c_count:>10} {ratio:>7.0f}:1 {warning}")

print("\n" + "="*80)
print("DIAGNOSTIC")
print("="*80)

# Diagnosis
issues = []

avg_parent_size = sum(parent_sizes) / len(parent_sizes) if parent_sizes else 0
if avg_parent_size > 100000:
    issues.append("WARNING Parents TROP GROS (avg > 100k chars)")
    issues.append("   -> Le chunking semantique ne decoupe PAS correctement")
    issues.append("   -> Les parents devraient etre 2k-20k chars max")

ratio = child_count / max(parent_count, 1)
if ratio > 1000:
    issues.append(f"WARNING Ratio child:parent DESEQUILIBRE ({ratio:.0f}:1)")
    issues.append("   -> Trop peu de parents pour trop d'enfants")
    issues.append("   -> Ratio attendu: 10:1 a 100:1")

if issues:
    print("\nPROBLEMES DETECTES:\n")
    for issue in issues:
        print(issue)

    print("\nSOLUTION:")
    print("  1. Verifier config.ADAPTIVE_CHUNKING_DEFAULTS")
    print("  2. Ajuster SemanticChunkerSOTA breakpoint_threshold")
    print("  3. Forcer un re-chunking avec parametres corriges")
else:
    print("\nChunking semble correct!")

print("="*80)
