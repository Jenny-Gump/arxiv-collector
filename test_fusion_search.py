#!/usr/bin/env python3
"""Test hybrid search using Qdrant's FusionQuery approach"""

from qdrant_client import QdrantClient
from qdrant_client.models import FusionQuery, Fusion, Prefetch
from bge_m3_embedder import BGEM3Embedder
import os
from dotenv import load_dotenv

load_dotenv()

print('🔍 Testing Qdrant Fusion Search (Correct Hybrid Approach)')
print('=' * 60)

# Initialize
client = QdrantClient(
    url=os.getenv('QDRANT_URL'),
    api_key=os.getenv('QDRANT_API_KEY')
)
embedder = BGEM3Embedder()

query = 'End-to-End Analysis of Charge Stability Diagrams with Transformers'
print(f'\nQuery: "{query[:50]}..."')

# Generate embeddings
print('\n1. Generating embeddings...')
embeddings = embedder.encode_single(query, return_dense=True, return_sparse=True)

# Prepare vectors
dense_vector = embeddings['dense'].tolist() if hasattr(embeddings['dense'], 'tolist') else embeddings['dense']
sparse_vector = embeddings.get('sparse', embeddings.get('lexical_weights', {}))

print(f'   Dense vector size: {len(dense_vector)}')
print(f'   Sparse indices: {len(sparse_vector.get("indices", []))}')

# Method 1: Using query_points with FusionQuery (NEW APPROACH)
print('\n2. Testing Fusion Search (RRF)...')
try:
    search_result = client.query_points(
        collection_name='arxiv_bge_m3',
        query=FusionQuery(fusion=Fusion.RRF),
        prefetch=[
            Prefetch(
                query=dense_vector,
                using="dense",
                limit=20
            ),
            Prefetch(
                query=sparse_vector,
                using="sparse", 
                limit=20
            )
        ],
        limit=10
    )
    
    print(f'   ✅ Fusion search successful! Found {len(search_result.points)} results')
    
    if search_result.points:
        print('\n   Top 5 results:')
        for i, point in enumerate(search_result.points[:5]):
            title = point.payload.get('title', 'No title')[:70]
            arxiv_id = point.payload.get('arxiv_id', 'Unknown')
            print(f'   {i+1}. {title}')
            print(f'      ArXiv ID: {arxiv_id}')
            if '2508.15710' in str(arxiv_id):
                print(f'      🎯 TARGET PAPER FOUND!')
                
except Exception as e:
    print(f'   ❌ Fusion search failed: {e}')
    import traceback
    traceback.print_exc()

# Method 2: Traditional separate searches (OLD APPROACH for comparison)
print('\n3. Testing traditional separate searches...')
try:
    # Dense search
    dense_results = client.query_points(
        collection_name='arxiv_bge_m3',
        query=dense_vector,
        using="dense",
        limit=5
    )
    print(f'   Dense search: {len(dense_results.points)} results')
    
    # Sparse search  
    sparse_results = client.query_points(
        collection_name='arxiv_bge_m3',
        query=sparse_vector,
        using="sparse",
        limit=5
    )
    print(f'   Sparse search: {len(sparse_results.points)} results')
    
except Exception as e:
    print(f'   ❌ Traditional search failed: {e}')