#!/usr/bin/env python3
"""
Test script to verify that the main pipeline generates and stores all three vector types
"""

import os
import sys
import logging
from dotenv import load_dotenv

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import ArxivCollector
from qdrant_client import QdrantClient
import config

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def test_pipeline_vectors():
    """Test that the main pipeline creates all three vector types"""
    
    print("\n" + "="*60)
    print("🧪 TESTING MAIN PIPELINE VECTOR GENERATION")
    print("="*60)
    
    load_dotenv()
    
    # Initialize collector
    collector = ArxivCollector()
    
    # Test paper ID (a known paper)
    test_arxiv_id = "2408.01036"  # Just pick a recent paper
    
    print(f"\n📄 Testing with paper: {test_arxiv_id}")
    
    # Process the paper
    print("⚙️ Processing paper through main pipeline...")
    try:
        # Call the collect_papers method with a list
        result = collector.collect_papers(arxiv_ids=[test_arxiv_id])
        
        if result:
            print("✅ Paper processed successfully")
        else:
            print("⚠️ Paper processing returned False")
            
    except Exception as e:
        print(f"❌ Error processing paper: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Check what was stored in Qdrant
    print("\n🔍 Checking vectors in Qdrant...")
    
    client = QdrantClient(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY')
    )
    
    # Search for the paper we just processed
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    
    try:
        results = client.scroll(
            collection_name="arxiv_bge_m3",
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="arxiv_id",
                        match=MatchValue(value=test_arxiv_id)
                    )
                ]
            ),
            limit=10,
            with_vectors=True,
            with_payload=True
        )
        
        points = results[0]
        
        if not points:
            print(f"❌ No points found for paper {test_arxiv_id}")
            return False
        
        print(f"✅ Found {len(points)} chunks for paper {test_arxiv_id}")
        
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
        print("\n📊 VECTOR COVERAGE RESULTS:")
        print("="*40)
        print(f"Total chunks: {total_points}")
        print(f"Dense vectors: {has_dense}/{total_points} ({has_dense/total_points*100:.1f}%)")
        print(f"Sparse vectors: {has_sparse}/{total_points} ({has_sparse/total_points*100:.1f}%)")
        print(f"ColBERT vectors: {has_colbert}/{total_points} ({has_colbert/total_points*100:.1f}%)")
        print("="*40)
        
        # Check first point in detail
        if points:
            point = points[0]
            print("\n🔎 DETAILED CHECK OF FIRST POINT:")
            
            if hasattr(point, 'vector') and isinstance(point.vector, dict):
                print(f"Vector keys: {list(point.vector.keys())}")
                
                if 'dense' in point.vector:
                    print(f"  ✅ Dense: {len(point.vector['dense'])} dimensions")
                else:
                    print(f"  ❌ Dense: NOT FOUND")
                
                if 'sparse' in point.vector:
                    sparse = point.vector['sparse']
                    if hasattr(sparse, 'indices'):
                        print(f"  ✅ Sparse: {len(sparse.indices)} terms")
                    else:
                        print(f"  ⚠️ Sparse: wrong format")
                else:
                    print(f"  ❌ Sparse: NOT FOUND")
                
                if 'colbert' in point.vector:
                    colbert = point.vector['colbert']
                    if isinstance(colbert, list) and len(colbert) > 0:
                        if isinstance(colbert[0], list):
                            print(f"  ✅ ColBERT: {len(colbert)} tokens × {len(colbert[0])} dims")
                        else:
                            print(f"  ✅ ColBERT: {len(colbert)} dimensions")
                    else:
                        print(f"  ⚠️ ColBERT: wrong format")
                else:
                    print(f"  ❌ ColBERT: NOT FOUND")
        
        # Final verdict
        print("\n🎯 FINAL VERDICT:")
        if has_dense == total_points and has_sparse == total_points and has_colbert == total_points:
            print("✅ SUCCESS: All three vector types are present for all chunks!")
            return True
        else:
            problems = []
            if has_dense < total_points:
                problems.append(f"Dense: {has_dense}/{total_points}")
            if has_sparse < total_points:
                problems.append(f"Sparse: {has_sparse}/{total_points}")
            if has_colbert < total_points:
                problems.append(f"ColBERT: {has_colbert}/{total_points}")
            
            print(f"❌ PROBLEMS: Missing vectors - {', '.join(problems)}")
            return False
            
    except Exception as e:
        print(f"❌ Error checking Qdrant: {e}")
        import traceback
        traceback.print_exc()
        return False

def check_collection_config():
    """Check the current collection configuration"""
    
    print("\n📦 CHECKING COLLECTION CONFIGURATION:")
    print("="*40)
    
    client = QdrantClient(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY')
    )
    
    try:
        info = client.get_collection("arxiv_bge_m3")
        config = info.config
        
        print(f"Points count: {info.points_count}")
        
        # Check vectors
        if hasattr(config, 'params') and hasattr(config.params, 'vectors'):
            vectors = config.params.vectors
            if isinstance(vectors, dict):
                print("Named vectors:")
                for name, vec_config in vectors.items():
                    print(f"  - {name}: size={vec_config.size}")
            else:
                print(f"Single vector: size={vectors.size}")
        
        # Check sparse vectors
        if hasattr(config, 'params') and hasattr(config.params, 'sparse_vectors'):
            sparse = config.params.sparse_vectors
            if sparse:
                print("Sparse vectors:")
                for name in sparse:
                    print(f"  - {name}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    # First check collection configuration
    check_collection_config()
    
    # Then test the pipeline
    success = test_pipeline_vectors()
    
    if success:
        print("\n🎉 PIPELINE TEST PASSED!")
        print("The main pipeline correctly generates and stores all three vector types.")
    else:
        print("\n❌ PIPELINE TEST FAILED!")
        print("The main pipeline is NOT working correctly with all vector types.")
    
    sys.exit(0 if success else 1)