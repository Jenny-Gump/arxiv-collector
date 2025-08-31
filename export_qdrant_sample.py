#!/usr/bin/env python3
"""Export Qdrant data for verification"""

from qdrant_client import QdrantClient
from config import QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION_NAME
import json

client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

# Get 20 sample points with full metadata
points, _ = client.scroll(
    collection_name=QDRANT_COLLECTION_NAME,
    limit=20,
    with_payload=True,
    with_vectors=False  # Don't include vectors to keep file small
)

# Prepare data for export
export_data = []
for point in points:
    payload = point.payload
    export_data.append({
        'id': str(point.id),
        'arxiv_id': payload.get('arxiv_id'),
        'chunk_index': payload.get('chunk_index'),
        'title': payload.get('title', '')[:100] + '...',  # Truncate title
        'chunk_text': payload.get('chunk_text', '')[:200] + '...',  # First 200 chars
        
        # LLM enrichment fields - THESE ARE THE KEY FIELDS TO CHECK
        'section_context_added': payload.get('section_context_added', False),
        'llm_analyzed': payload.get('llm_analyzed', False),
        'section_path': payload.get('section_path', []),
        'content_description': payload.get('content_description', ''),
        'expansion_ratio': payload.get('expansion_ratio', 0),
        
        # Other metadata
        'has_enriched_text': payload.get('has_enriched_text', False),
        'embeddings_type': payload.get('embeddings_type'),
        'topics': payload.get('topics', [])
    })

# Save to file
with open('qdrant_sample.json', 'w', encoding='utf-8') as f:
    json.dump(export_data, f, indent=2, ensure_ascii=False)

# Print summary statistics
print(f"✅ Exported {len(export_data)} sample points to qdrant_sample.json")

# Calculate enrichment statistics
enriched_count = sum(1 for p in export_data if p['section_context_added'])
llm_analyzed_count = sum(1 for p in export_data if p['llm_analyzed'])
avg_expansion = sum(p['expansion_ratio'] for p in export_data) / len(export_data) if export_data else 0

print(f"\n📊 Enrichment Statistics:")
print(f"  - Points with context: {enriched_count}/{len(export_data)} ({enriched_count*100/len(export_data):.1f}%)")
print(f"  - LLM analyzed: {llm_analyzed_count}/{len(export_data)} ({llm_analyzed_count*100/len(export_data):.1f}%)")
print(f"  - Average expansion ratio: {avg_expansion:.2f}")

# Check if enrichment is working correctly
if enriched_count == len(export_data):
    print("✅ ALL points are enriched with LLM context!")
else:
    print(f"⚠️ Only {enriched_count} out of {len(export_data)} points are enriched")

# Show section paths found
section_paths = set()
for p in export_data:
    if p['section_path']:
        section_paths.add(' > '.join(p['section_path']))

if section_paths:
    print(f"\n📑 Section paths found ({len(section_paths)} unique):")
    for path in sorted(section_paths)[:10]:  # Show first 10
        print(f"  - {path}")