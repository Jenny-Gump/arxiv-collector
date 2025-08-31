#!/usr/bin/env python3
"""Debug search issues"""

from hybrid_search import AdvancedHybridSearch
from qdrant_manager import QdrantManager
from bge_m3_embedder import BGEM3Embedder
import traceback

print('🔍 DEBUG: Testing search components')
print('=' * 60)

try:
    # Initialize
    qdrant = QdrantManager()
    embedder = BGEM3Embedder()
    hybrid = AdvancedHybridSearch(qdrant_manager=qdrant, embedder=embedder)
    
    query = 'transformer'
    print(f'\nQuery: "{query}"')
    
    # Generate embeddings
    print('\n1. Generating embeddings...')
    embeddings = embedder.encode_single(query, return_dense=True, return_sparse=True)
    print(f'   Dense: {type(embeddings.get("dense"))}, shape: {embeddings.get("dense").shape if "dense" in embeddings else "None"}')
    print(f'   Sparse: {type(embeddings.get("sparse"))}, keys: {embeddings.get("sparse").keys() if "sparse" in embeddings else "None"}')
    
    # Test dense search directly
    print('\n2. Testing dense search directly...')
    dense_vec = embeddings['dense']
    if hasattr(dense_vec, 'tolist'):
        dense_vec = dense_vec.tolist()
    
    try:
        results = qdrant.search_similar(
            dense_vector=dense_vec,
            limit=5
        )
        print(f'   ✅ Dense search works! Found {len(results)} results')
    except Exception as e:
        print(f'   ❌ Dense search failed: {e}')
        traceback.print_exc()
    
    # Test sparse search directly
    print('\n3. Testing sparse search directly...')
    sparse_vec = embeddings.get('sparse', embeddings.get('lexical_weights'))
    if sparse_vec:
        try:
            results = qdrant.search_similar(
                sparse_vector=sparse_vec,
                limit=5
            )
            print(f'   ✅ Sparse search works! Found {len(results)} results')
        except Exception as e:
            print(f'   ❌ Sparse search failed: {e}')
            # This is expected as we might not have sparse vectors
    
    # Test hybrid search
    print('\n4. Testing hybrid search...')
    try:
        # Disable sparse if it's causing issues
        hybrid.config.use_sparse = False
        hybrid.config.use_colbert = False
        hybrid.config.parallel_search = False  # Disable parallel to debug
        
        results, metrics = hybrid.search(query=query, limit=5)
        print(f'   ✅ Hybrid search works! Found {len(results)} results')
        
        if results:
            for i, r in enumerate(results[:3]):
                print(f'      {i+1}. {r.title[:60]}')
    except Exception as e:
        print(f'   ❌ Hybrid search failed: {e}')
        traceback.print_exc()
        
except Exception as e:
    print(f'\n❌ Setup error: {e}')
    traceback.print_exc()