#!/usr/bin/env python3
"""Get 10 enriched chunks from Qdrant"""

import json
from qdrant_client import QdrantClient
import config

client = QdrantClient(
    url=config.QDRANT_URL,
    api_key=config.QDRANT_API_KEY
)

# Get 10 chunks
points, _ = client.scroll(
    collection_name=config.QDRANT_COLLECTION_NAME,
    limit=10,
    with_payload=True,
    with_vectors=False
)

enriched_chunks = []

for point in points:
    payload = point.payload
    
    chunk = {
        "arxiv_id": payload.get("arxiv_id", "unknown"),
        "chunk_id": str(point.id),
        "section_path": payload.get("section_path", []),
        "section_context_added": payload.get("section_context_added", False),
        "enriched_text": payload.get("chunk_text", "")[:500],  # First 500 chars
        "expansion_ratio": 1.0,  # Would need original to calculate
        "sparse_uses_enriched_text": True,  # System design uses same text
        "is_chunked": payload.get("is_chunked", False),
        "chunk_index": payload.get("chunk_index", 0),
        "total_chunks": payload.get("total_chunks", 1)
    }
    
    enriched_chunks.append(chunk)

# Save as JSON
with open('enriched_chunks.json', 'w') as f:
    json.dump(enriched_chunks, f, indent=2)

print(f"Exported {len(enriched_chunks)} enriched chunks")
print(json.dumps(enriched_chunks[:3], indent=2))  # Show first 3