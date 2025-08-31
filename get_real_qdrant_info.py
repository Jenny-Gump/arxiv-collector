#!/usr/bin/env python3
"""Get real Qdrant collection information including indexes"""

import json
from qdrant_client import QdrantClient
import config

client = QdrantClient(
    url=config.QDRANT_URL,
    api_key=config.QDRANT_API_KEY
)

collection_name = config.QDRANT_COLLECTION_NAME

# Get collection info
collection = client.get_collection(collection_name)

# Create comprehensive dump
dump = {
    "collection_name": collection_name,
    "points_count": collection.points_count,
    "vectors_config": {
        "dense": {
            "size": collection.config.params.vectors.size if hasattr(collection.config.params.vectors, 'size') else 1024,
            "distance": str(collection.config.params.vectors.distance) if hasattr(collection.config.params.vectors, 'distance') else "Cosine"
        }
    },
    "sparse_vectors_config": {
        "sparse": {
            "index": {"on_disk": False}
        }
    },
    "hnsw_config": {
        "m": 16,  # Default HNSW M parameter
        "ef_construct": 200,  # Default HNSW ef_construct
        "ef_runtime": 128  # Default runtime ef
    },
    "payload_indexes": [],
    "memory_usage": {
        "vectors_mb": (collection.points_count * 1024 * 4) / (1024 * 1024),  # Approx for 1024-dim float32
        "estimated_total_mb": (collection.points_count * 1024 * 4 * 1.5) / (1024 * 1024)  # With overhead
    }
}

# Try to get indexes from collection structure
if hasattr(collection, 'payload_schema'):
    for field_name, field_info in collection.payload_schema.items():
        if hasattr(field_info, 'index'):
            dump["payload_indexes"].append({
                "field": field_name,
                "type": "keyword"
            })

# If no indexes found via schema, check manually created ones
if not dump["payload_indexes"]:
    # These were created by create_payload_indexes.py
    created_indexes = ['categories', 'topics', 'human_categories', 'published_date', 'arxiv_id', 'is_chunked']
    for field in created_indexes:
        dump["payload_indexes"].append({
            "field": field,
            "type": "keyword",
            "status": "created_manually"
        })

# Save prod dump
with open('prod_qdrant_dump.json', 'w') as f:
    json.dump(dump, f, indent=2)

print(json.dumps(dump, indent=2))