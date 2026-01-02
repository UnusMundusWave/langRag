"""Analyze small chunks in Qdrant collections"""
from qdrant_client import QdrantClient
import sys
sys.path.insert(0, ".")
from config.config import config

client = QdrantClient(url=config.QDRANT_URL)

print("=== Analyse des petits chunks ===")

MIN_TOKENS = 50  # Seuil minimum

for collection in ["parent_chunks", "child_chunks"]:
    print(f"\n{collection}:")

    small_chunks = []
    size_distribution = {"<20": 0, "20-50": 0, "50-100": 0, "100+": 0}
    total = 0
    offset = None

    while True:
        results, offset = client.scroll(
            collection_name=collection,
            limit=1000,
            offset=offset,
            with_payload=["text", "profile"],
            with_vectors=False
        )

        if not results:
            break

        for point in results:
            total += 1
            content = point.payload.get("text", "")
            profile = point.payload.get("profile", "unknown")
            char_len = len(content)
            token_est = char_len // 4

            # Distribution
            if token_est < 20:
                size_distribution["<20"] += 1
            elif token_est < 50:
                size_distribution["20-50"] += 1
            elif token_est < 100:
                size_distribution["50-100"] += 1
            else:
                size_distribution["100+"] += 1

            if token_est < MIN_TOKENS:
                small_chunks.append({
                    "id": point.id,
                    "chars": char_len,
                    "tokens_est": token_est,
                    "profile": profile,
                    "preview": content[:150] if content else "(empty)"
                })

        if offset is None:
            break

    print(f"  Total chunks: {total:,}")
    print(f"  Distribution:")
    for range_name, count in size_distribution.items():
        pct = (count / total * 100) if total > 0 else 0
        print(f"    {range_name} tokens: {count:,} ({pct:.1f}%)")

    print(f"\n  Petits chunks (<{MIN_TOKENS} tokens): {len(small_chunks)}")

    if small_chunks:
        # Group by profile
        by_profile = {}
        for chunk in small_chunks:
            p = chunk["profile"]
            by_profile[p] = by_profile.get(p, 0) + 1

        print(f"  Par profil:")
        for p, count in sorted(by_profile.items(), key=lambda x: -x[1]):
            print(f"    {p}: {count}")

        print(f"\n  Exemples (5 premiers):")
        for chunk in small_chunks[:5]:
            preview = chunk["preview"][:60].replace("\n", " ")
            print(f"    - ID: {chunk['id']}")
            print(f"      ~{chunk['tokens_est']} tokens, profile={chunk['profile']}")
            print(f"      \"{preview}...\"")
