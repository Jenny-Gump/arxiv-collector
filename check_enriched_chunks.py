#!/usr/bin/env python3
"""Check for enriched chunks in Qdrant"""

from qdrant_client import QdrantClient
from config import QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION_NAME
import json

client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

# Sample some points
points = client.scroll(
    collection_name=QDRANT_COLLECTION_NAME,
    limit=10,
    with_payload=True,
    with_vectors=False
)[0]

print(f"Total points in collection: {client.get_collection(QDRANT_COLLECTION_NAME).points_count}")
print("\nChecking first 10 points for enrichment:\n")

enriched_count = 0
for point in points:
    payload = point.payload
    has_enrichment = payload.get('section_context_added', False)
    has_llm = payload.get('llm_analyzed', False)
    expansion_ratio = payload.get('expansion_ratio', 0)
    
    if has_enrichment or has_llm or expansion_ratio > 1.2:
        enriched_count += 1
        print(f"✅ Point {point.id}: enriched")
        print(f"   - section_context_added: {has_enrichment}")
        print(f"   - llm_analyzed: {has_llm}")
        print(f"   - expansion_ratio: {expansion_ratio:.2f}")
        if 'section_path' in payload:
            print(f"   - section_path: {payload['section_path']}")
    else:
        print(f"❌ Point {point.id}: NOT enriched")

print(f"\n{enriched_count}/{len(points)} points are enriched")

# Check for sparse vectors
print("\nChecking for sparse vectors:")
point_with_vectors = client.retrieve(
    collection_name=QDRANT_COLLECTION_NAME,
    ids=[points[0].id],
    with_vectors=True
)[0]

if hasattr(point_with_vectors, 'vector') and point_with_vectors.vector:
    if isinstance(point_with_vectors.vector, dict):
        print(f"✅ Named vectors found: {list(point_with_vectors.vector.keys())}")
        for name, vec in point_with_vectors.vector.items():
            if hasattr(vec, 'indices') and hasattr(vec, 'values'):
                print(f"   - {name}: sparse vector with {len(vec.indices)} non-zero elements")
            elif isinstance(vec, list):
                print(f"   - {name}: dense vector with {len(vec)} dimensions")
    else:
        print("⚠️ Single vector (old format)")
else:
    print("❌ No vectors found")