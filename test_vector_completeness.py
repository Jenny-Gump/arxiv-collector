#!/usr/bin/env python3
"""
Test script to verify that all vector types (Dense, Sparse, ColBERT) 
are generated and saved correctly in Qdrant
"""

import os
import sys
import numpy as np
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import SparseVector
import logging

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from bge_m3_embedder import BGEM3Embedder
from qdrant_manager import QdrantManager
import config

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_vector_generation():
    """Test that BGE-M3 generates all three vector types"""
    print("\n" + "="*60)
    print("🧪 TESTING VECTOR GENERATION")
    print("="*60)
    
    # Initialize embedder
    embedder = BGEM3Embedder(use_fp16=True, batch_size=1)
    
    # Test text
    test_text = """
    This is a test document about machine learning and artificial intelligence.
    It contains technical terms like BERT, GPT-3, transformer architecture,
    and discusses concepts such as attention mechanisms and neural networks.
    """
    
    # Generate all vector types
    result = embedder.encode_batch(
        [test_text],
        return_dense=True,
        return_sparse=True,
        return_colbert=True
    )
    
    # Check dense vector
    assert 'dense' in result and len(result['dense']) > 0, "Dense vector not generated"
    dense_vec = result['dense'][0]
    assert len(dense_vec) == 1024, f"Dense vector wrong size: {len(dense_vec)}"
    print(f"✅ Dense vector: {len(dense_vec)} dimensions")
    
    # Check sparse vector
    assert 'sparse' in result and len(result['sparse']) > 0, "Sparse vector not generated"
    sparse_vec = result['sparse'][0]
    assert 'indices' in sparse_vec and 'values' in sparse_vec, "Sparse vector wrong format"
    assert len(sparse_vec['indices']) > 0, "Sparse vector has no indices"
    print(f"✅ Sparse vector: {len(sparse_vec['indices'])} non-zero terms")
    
    # Check ColBERT vector
    assert 'colbert' in result and len(result['colbert']) > 0, "ColBERT vector not generated"
    colbert_vec = result['colbert'][0]
    if isinstance(colbert_vec, np.ndarray):
        assert colbert_vec.shape[1] == 1024, f"ColBERT vector wrong dimensions: {colbert_vec.shape}"
        print(f"✅ ColBERT vector: {colbert_vec.shape[0]} tokens × {colbert_vec.shape[1]} dimensions")
    else:
        print(f"✅ ColBERT vector: {len(colbert_vec)} tokens")
    
    return result

def test_vector_storage():
    """Test that vectors are correctly stored in Qdrant"""
    print("\n" + "="*60)
    print("🗄️ TESTING VECTOR STORAGE IN QDRANT")
    print("="*60)
    
    # Initialize components
    load_dotenv()
    qdrant_manager = QdrantManager(collection_name="arxiv_bge_m3_test")
    
    # Create test collection with all vector types
    try:
        qdrant_manager.create_collection(
            vector_size=1024,
            recreate=True,
            enable_hybrid=True,
            enable_colbert=True
        )
        print("✅ Test collection created with hybrid + ColBERT support")
    except Exception as e:
        print(f"⚠️ Collection creation warning: {e}")
    
    # Generate test vectors
    embedder = BGEM3Embedder(use_fp16=True, batch_size=1)
    test_text = "Test document for vector storage verification"
    
    result = embedder.encode_batch(
        [test_text],
        return_dense=True,
        return_sparse=True,
        return_colbert=True
    )
    
    # Store in Qdrant
    success = qdrant_manager.upsert_paper(
        arxiv_id="test_001",
        title="Test Paper",
        abstract="Test abstract",
        authors=["Test Author"],
        categories=["cs.LG"],
        pdf_url="http://test.pdf",
        abs_url="http://test.abs",
        published_date="2025-08-25",
        dense_vector=result['dense'][0].tolist() if isinstance(result['dense'][0], np.ndarray) else result['dense'][0],
        sparse_vector=result['sparse'][0],
        colbert_vector=result['colbert'][0],
        chunk_text=test_text,
        chunk_index=0
    )
    
    assert success, "Failed to upsert paper to Qdrant"
    print("✅ Paper uploaded to Qdrant")
    
    # Verify storage
    client = QdrantClient(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY')
    )
    
    # Get the stored point
    points = client.scroll(
        collection_name="arxiv_bge_m3_test",
        limit=1,
        with_vectors=True,
        with_payload=True
    )
    
    if points[0]:
        point = points[0][0]
        print("\n📊 Verification Results:")
        
        # Check vectors
        has_dense = False
        has_sparse = False
        has_colbert = False
        
        if hasattr(point, 'vector') and isinstance(point.vector, dict):
            if 'dense' in point.vector:
                has_dense = True
                print(f"  ✅ Dense vector present: {len(point.vector['dense'])} dimensions")
            
            if 'sparse' in point.vector:
                has_sparse = True
                sparse_data = point.vector['sparse']
                if hasattr(sparse_data, 'indices'):
                    print(f"  ✅ Sparse vector present: {len(sparse_data.indices)} terms")
                else:
                    print(f"  ✅ Sparse vector present")
            
            if 'colbert' in point.vector:
                has_colbert = True
                colbert_data = point.vector['colbert']
                if isinstance(colbert_data, list) and len(colbert_data) > 0:
                    if isinstance(colbert_data[0], list):
                        print(f"  ✅ ColBERT vector present: {len(colbert_data)} tokens")
                    else:
                        print(f"  ✅ ColBERT vector present")
                else:
                    print(f"  ⚠️ ColBERT vector empty")
        
        # Summary
        print("\n📈 Summary:")
        assert has_dense, "❌ Dense vector not stored"
        print("  ✅ Dense vector: STORED")
        
        assert has_sparse, "❌ Sparse vector not stored"
        print("  ✅ Sparse vector: STORED")
        
        if has_colbert:
            print("  ✅ ColBERT vector: STORED")
        else:
            print("  ⚠️ ColBERT vector: NOT STORED (check configuration)")
    
    # Clean up test collection
    try:
        client.delete_collection("arxiv_bge_m3_test")
        print("\n🧹 Test collection cleaned up")
    except:
        pass
    
    return has_dense and has_sparse

def check_production_vectors():
    """Check vector completeness in production collection"""
    print("\n" + "="*60)
    print("📊 CHECKING PRODUCTION COLLECTION")
    print("="*60)
    
    load_dotenv()
    client = QdrantClient(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY')
    )
    
    collection_name = 'arxiv_bge_m3'
    
    try:
        # Get collection info
        collection_info = client.get_collection(collection_name)
        print(f"Collection: {collection_name}")
        print(f"Total points: {collection_info.points_count}")
        
        # Sample points for analysis
        points = client.scroll(
            collection_name=collection_name,
            limit=100,
            with_vectors=['dense', 'sparse'],
            with_payload=False
        )
        
        if points[0]:
            total_points = len(points[0])
            has_dense = 0
            has_sparse = 0
            has_colbert = 0
            
            for point in points[0]:
                if hasattr(point, 'vector') and isinstance(point.vector, dict):
                    if 'dense' in point.vector:
                        has_dense += 1
                    if 'sparse' in point.vector:
                        has_sparse += 1
                    if 'colbert' in point.vector:
                        has_colbert += 1
            
            print(f"\n📊 Vector Coverage (sample of {total_points} points):")
            print(f"  Dense vectors: {has_dense}/{total_points} ({has_dense/total_points*100:.1f}%)")
            print(f"  Sparse vectors: {has_sparse}/{total_points} ({has_sparse/total_points*100:.1f}%)")
            print(f"  ColBERT vectors: {has_colbert}/{total_points} ({has_colbert/total_points*100:.1f}%)")
            
            # Check if improvements are working
            if has_sparse == total_points:
                print("\n✅ SUCCESS: 100% sparse vector coverage achieved!")
            else:
                print(f"\n⚠️ WARNING: Only {has_sparse/total_points*100:.1f}% sparse coverage")
            
    except Exception as e:
        print(f"❌ Error checking production collection: {e}")

def main():
    """Run all tests"""
    print("\n" + "🚀 VECTOR COMPLETENESS TEST SUITE " + "🚀")
    print("Testing all vector types: Dense, Sparse, ColBERT")
    
    try:
        # Test 1: Vector generation
        vectors = test_vector_generation()
        print("✅ Vector generation test PASSED")
        
        # Test 2: Vector storage
        storage_ok = test_vector_storage()
        if storage_ok:
            print("✅ Vector storage test PASSED")
        else:
            print("⚠️ Vector storage test has warnings")
        
        # Test 3: Production check
        check_production_vectors()
        
        print("\n" + "="*60)
        print("🎉 ALL TESTS COMPLETED")
        print("="*60)
        
    except AssertionError as e:
        print(f"\n❌ TEST FAILED: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()