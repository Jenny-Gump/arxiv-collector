#!/usr/bin/env python3
"""
Fixed test script for ArXiv Collector search functionality.
Uses correct API with both dense and sparse vectors for FusionQuery.
"""

import os
import sys
from dotenv import load_dotenv
import psycopg2
from qdrant_client import QdrantClient
from bge_m3_embedder import BGEM3Embedder

load_dotenv()

def test_direct_search():
    """Test direct search using QdrantManager with FusionQuery"""
    print("=" * 60)
    print("🔍 Testing Direct Search with FusionQuery")
    print("=" * 60)
    
    # Initialize components
    embedder = BGEM3Embedder()
    client = QdrantClient(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY')
    )
    
    # Test queries
    queries = [
        "End-to-End Analysis of Charge Stability Diagrams with Transformers",
        "transformers",
        "neural networks",
        "machine learning"
    ]
    
    for query in queries:
        print(f"\n📝 Query: '{query[:50]}...'")
        
        # Generate embeddings with both dense and sparse
        embeddings = embedder.encode_single(
            query,
            return_dense=True,
            return_sparse=True
        )
        
        # Import QdrantManager to use search_similar
        from qdrant_manager import QdrantManager
        qdrant = QdrantManager()
        
        # Search with both dense and sparse vectors
        results = qdrant.search_similar(
            dense_vector=embeddings['dense'],
            sparse_vector=embeddings.get('sparse', embeddings.get('lexical_weights')),
            limit=5
        )
        
        print(f"   Found {len(results)} results:")
        for i, r in enumerate(results[:3], 1):
            print(f"   {i}. [{r.get('arxiv_id', 'unknown')}] Score: {r.get('score', 0):.3f}")
            if 'title' in r:
                print(f"      {r['title'][:60]}...")

def test_hybrid_search():
    """Test hybrid search if available"""
    print("\n" + "=" * 60)
    print("🔀 Testing Hybrid Search (if available)")
    print("=" * 60)
    
    try:
        from hybrid_search import AdvancedHybridSearch
        from bge_m3_embedder import BGEM3Embedder
        
        embedder = BGEM3Embedder()
        hybrid = AdvancedHybridSearch(embedder)
        
        queries = ["transformers", "attention mechanism"]
        
        for query in queries:
            print(f"\n📝 Query: '{query}'")
            
            # Search returns tuple (results, metrics)
            search_result = hybrid.search(query=query, limit=5)
            
            if isinstance(search_result, tuple):
                results, metrics = search_result
                print(f"   Search time: {metrics.total_time:.3f}s")
            else:
                results = search_result
            
            print(f"   Found {len(results)} results")
            for i, r in enumerate(results[:3], 1):
                if hasattr(r, 'arxiv_id'):  # SearchResult object
                    print(f"   {i}. [{r.arxiv_id}] Score: {r.final_score:.3f}")
                    print(f"      {r.title[:60]}...")
                else:  # dict
                    print(f"   {i}. [{r.get('arxiv_id', 'unknown')}] Score: {r.get('score', 0):.3f}")
                    
    except ImportError as e:
        print(f"   ⚠️ Hybrid search not available: {e}")

def test_database_consistency():
    """Test database consistency between PostgreSQL and Qdrant"""
    print("\n" + "=" * 60)
    print("🗄️ Testing Database Consistency")
    print("=" * 60)
    
    # PostgreSQL
    conn = psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        database=os.getenv('POSTGRES_DB', 'arxiv_raw_data'),
        user=os.getenv('POSTGRES_USER', 'skynet'),
        password=os.getenv('POSTGRES_PASSWORD', '')
    )
    
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM raw_papers")
    pg_papers = cur.fetchone()[0]
    
    cur.execute("SELECT COUNT(*) FROM paper_chunks")
    pg_chunks = cur.fetchone()[0]
    
    # Qdrant
    client = QdrantClient(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY')
    )
    
    info = client.get_collection('arxiv_bge_m3')
    qdrant_points = info.points_count
    
    print(f"   PostgreSQL: {pg_papers} papers, {pg_chunks} chunks")
    print(f"   Qdrant: {qdrant_points} points")
    print(f"   Sync rate: {qdrant_points/pg_chunks*100:.1f}%")
    
    if qdrant_points < pg_chunks * 0.95:
        print(f"   ⚠️ Warning: Missing {pg_chunks - qdrant_points} chunks in Qdrant")
    else:
        print(f"   ✅ Good sync rate")
    
    conn.close()

def main():
    """Run all tests"""
    print("\n🚀 ArXiv Collector Search Testing (Fixed)")
    print("Using correct FusionQuery API with dense and sparse vectors\n")
    
    try:
        test_direct_search()
        test_hybrid_search()
        test_database_consistency()
        
        print("\n" + "=" * 60)
        print("✅ All tests completed!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())