#!/usr/bin/env python3
"""Demo search functionality with enriched text and RRF fusion"""

from qdrant_manager import QdrantManager
from bge_m3_embedder import BGEM3Embedder
import json

print("=" * 80)
print("ARXIV COLLECTOR - HYBRID SEARCH DEMO")
print("=" * 80)

# Initialize components
print("\nInitializing components...")
manager = QdrantManager()
embedder = BGEM3Embedder()

# Test queries
queries = [
    "transformer models for natural language processing",
    "deep learning optimization techniques",
    "computer vision with neural networks",
    "reinforcement learning algorithms"
]

print(f"\nRunning {len(queries)} test queries...")
print("-" * 80)

for query in queries:
    print(f"\n📍 Query: '{query}'")
    
    # Generate embeddings for the query
    embeddings = embedder.encode_batch([query], return_dense=True, return_sparse=True, return_colbert=False)
    
    # Perform hybrid search
    try:
        results = manager.hybrid_search(
            dense_vector=embeddings['dense'][0],  # Get first vector
            sparse_vector=embeddings['lexical_weights'][0] if 'lexical_weights' in embeddings else embeddings.get('sparse', [{}])[0],
            top_k=5,
            fusion_mode='rrf'  # RRF fusion
        )
        
        print(f"   Found {len(results)} results:")
        
        for i, result in enumerate(results[:3]):  # Show top 3
            score = result.get('score', 0)
            title = result.get('title', 'Unknown')[:60]
            chunk_idx = result.get('chunk_index', -1)
            expansion_ratio = result.get('expansion_ratio', 0)
            has_enriched = bool(result.get('enriched_text', ''))
            
            print(f"   {i+1}. [{score:.3f}] {title}...")
            print(f"      Chunk #{chunk_idx} | Enriched: {has_enriched} | Expansion: {expansion_ratio:.2f}x")
            
            # Show enriched text preview
            if has_enriched:
                enriched = result.get('enriched_text', '')
                lines = enriched.split('\n')
                if len(lines) >= 3:
                    print(f"      Section: {lines[2] if lines[2] else 'N/A'}")
                    
    except Exception as e:
        print(f"   ❌ Search failed: {e}")

print("\n" + "=" * 80)

# Statistics
print("\n📊 SYSTEM STATISTICS:")
try:
    collection_info = manager.client.get_collection(collection_name=manager.collection_name)
    print(f"   Total vectors in Qdrant: {collection_info.points_count}")
    
    # Sample to check enrichment
    sample_points = manager.client.scroll(
        collection_name=manager.collection_name,
        limit=10,
        with_payload=True,
        with_vectors=False
    )[0]
    
    enriched_count = sum(1 for p in sample_points if p.payload.get('enriched_text'))
    avg_expansion = sum(p.payload.get('expansion_ratio', 0) for p in sample_points) / len(sample_points) if sample_points else 0
    
    print(f"   Enriched chunks: {enriched_count}/{len(sample_points)} sampled")
    print(f"   Average expansion ratio: {avg_expansion:.2f}x")
    print(f"   Sparse vectors enabled: {enriched_count > 0}")
    
except Exception as e:
    print(f"   ❌ Could not get statistics: {e}")

print("\n✅ Search demo complete!")
print("=" * 80)