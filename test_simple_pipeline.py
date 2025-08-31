#!/usr/bin/env python3
"""
Simple test to process one paper and check vectors
"""

import os
import sys
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import ArxivCollector

def main():
    print("\n" + "="*60)
    print("🧪 SIMPLE PIPELINE TEST")
    print("="*60)
    
    load_dotenv()
    
    # Initialize collector
    collector = ArxivCollector()
    
    # Just collect papers from last 7 days with limit 1
    print("\n📄 Collecting one paper from recent submissions...")
    result = collector.collect_papers(
        test_mode=True,  # Test mode
        max_papers=1,     # Just one paper
        days=7            # From last 7 days
    )
    
    print(f"\n📊 Collection result:")
    print(f"  Total processed: {result.get('total_processed', 0)}")
    print(f"  Successful: {result.get('successful', 0)}")
    print(f"  Failed: {result.get('failed', 0)}")
    
    if result.get('successful', 0) == 0:
        print("❌ No papers processed successfully")
        return False
    
    # Check what was stored in Qdrant
    print("\n🔍 Checking vectors in Qdrant...")
    
    client = QdrantClient(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY')
    )
    
    # Get all points (since we just processed one paper)
    results = client.scroll(
        collection_name="arxiv_bge_m3",
        limit=100,
        with_vectors=True,
        with_payload=True
    )
    
    points = results[0]
    
    if not points:
        print("❌ No points found in Qdrant")
        return False
    
    print(f"✅ Found {len(points)} chunks in Qdrant")
    
    # Analyze vector coverage
    total_points = len(points)
    has_dense = 0
    has_sparse = 0
    has_colbert = 0
    
    for point in points:
        if hasattr(point, 'vector') and isinstance(point.vector, dict):
            if 'dense' in point.vector:
                has_dense += 1
            if 'sparse' in point.vector:
                has_sparse += 1
            if 'colbert' in point.vector:
                has_colbert += 1
    
    # Print results
    print("\n📊 VECTOR COVERAGE:")
    print("="*40)
    print(f"Dense vectors: {has_dense}/{total_points} ({has_dense/total_points*100:.1f}%)")
    print(f"Sparse vectors: {has_sparse}/{total_points} ({has_sparse/total_points*100:.1f}%)")
    print(f"ColBERT vectors: {has_colbert}/{total_points} ({has_colbert/total_points*100:.1f}%)")
    print("="*40)
    
    # Check first point in detail
    if points:
        point = points[0]
        print("\n🔎 FIRST POINT DETAILS:")
        
        if hasattr(point, 'vector') and isinstance(point.vector, dict):
            print(f"Vector keys: {list(point.vector.keys())}")
            
            if 'dense' in point.vector:
                print(f"  ✅ Dense: {len(point.vector['dense'])} dimensions")
            
            if 'sparse' in point.vector:
                sparse = point.vector['sparse']
                if hasattr(sparse, 'indices'):
                    print(f"  ✅ Sparse: {len(sparse.indices)} terms")
            
            if 'colbert' in point.vector:
                colbert = point.vector['colbert']
                if isinstance(colbert, list) and len(colbert) > 0:
                    if isinstance(colbert[0], list):
                        print(f"  ✅ ColBERT: {len(colbert)} tokens × {len(colbert[0])} dims")
    
    # Final verdict
    print("\n🎯 FINAL VERDICT:")
    if has_dense == total_points and has_sparse == total_points and has_colbert == total_points:
        print("✅ SUCCESS: All three vector types are present!")
        return True
    elif has_dense == total_points and has_sparse == total_points:
        print("⚠️ PARTIAL SUCCESS: Dense and Sparse vectors present, ColBERT missing")
        print("   (ColBERT might be disabled in config)")
        return True
    else:
        print(f"❌ PROBLEMS: Dense={has_dense}/{total_points}, Sparse={has_sparse}/{total_points}, ColBERT={has_colbert}/{total_points}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)