#!/usr/bin/env python3
"""
Test script for BGE-M3 model diagnostics
Tests different ways to load and use BGE-M3 for dense and sparse vectors
"""

import sys
import numpy as np
from typing import Dict, List, Any

def test_sentence_transformers():
    """Test BGE-M3 with sentence-transformers"""
    print("\n" + "="*60)
    print("Testing sentence-transformers BGE-M3")
    print("="*60)
    
    try:
        from sentence_transformers import SentenceTransformer
        
        model = SentenceTransformer('BAAI/bge-m3')
        print("✅ Model loaded successfully")
        
        # Test encoding
        query = "transformer attention mechanisms"
        embeddings = model.encode(query, convert_to_tensor=False)
        
        print(f"✅ Encoding successful")
        print(f"   - Output type: {type(embeddings)}")
        print(f"   - Shape: {embeddings.shape if hasattr(embeddings, 'shape') else len(embeddings)}")
        print(f"   - Dimensions: {len(embeddings) if isinstance(embeddings, (list, np.ndarray)) else 'N/A'}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_flag_embedding():
    """Test BGE-M3 with FlagEmbedding"""
    print("\n" + "="*60)
    print("Testing FlagEmbedding BGE-M3")
    print("="*60)
    
    try:
        from FlagEmbedding import BGEM3FlagModel
        
        model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
        print("✅ Model loaded successfully")
        
        # Test encoding - different variations
        query = "transformer attention mechanisms"
        
        # Test 1: As single string
        print("\n📝 Test 1: Single string input")
        try:
            embeddings = model.encode(
                query,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False
            )
            print("✅ Single string encoding successful")
            analyze_embeddings(embeddings)
        except Exception as e:
            print(f"❌ Single string failed: {e}")
        
        # Test 2: As list
        print("\n📝 Test 2: List input")
        try:
            embeddings = model.encode(
                [query],
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False
            )
            print("✅ List encoding successful")
            analyze_embeddings(embeddings)
        except Exception as e:
            print(f"❌ List encoding failed: {e}")
        
        # Test 3: With batch_size
        print("\n📝 Test 3: With batch_size parameter")
        try:
            embeddings = model.encode(
                [query],
                batch_size=1,
                max_length=512,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False
            )
            print("✅ Batch encoding successful")
            analyze_embeddings(embeddings)
        except Exception as e:
            print(f"❌ Batch encoding failed: {e}")
        
        # Test 4: Dense only
        print("\n📝 Test 4: Dense vectors only")
        try:
            embeddings = model.encode(
                [query],
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False
            )
            print("✅ Dense-only encoding successful")
            analyze_embeddings(embeddings)
        except Exception as e:
            print(f"❌ Dense-only encoding failed: {e}")
            
        return True
        
    except ImportError as e:
        print(f"❌ FlagEmbedding not installed: {e}")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def analyze_embeddings(embeddings: Any):
    """Analyze the structure of embeddings"""
    if isinstance(embeddings, dict):
        print(f"   Output is dict with keys: {list(embeddings.keys())}")
        
        # Analyze dense vectors
        if 'dense_vecs' in embeddings:
            dense = embeddings['dense_vecs']
            print(f"   - dense_vecs: type={type(dense)}, shape={dense.shape if hasattr(dense, 'shape') else 'N/A'}")
            if hasattr(dense, 'shape'):
                print(f"     Dimensions: {dense.shape}")
        
        # Analyze sparse vectors
        if 'lexical_weights' in embeddings:
            sparse = embeddings['lexical_weights']
            print(f"   - lexical_weights: type={type(sparse)}")
            if sparse and len(sparse) > 0:
                first_sparse = sparse[0] if isinstance(sparse, list) else sparse
                print(f"     First item type: {type(first_sparse)}")
                if isinstance(first_sparse, dict):
                    print(f"     Number of tokens: {len(first_sparse)}")
                    # Show sample tokens
                    sample_tokens = list(first_sparse.items())[:5]
                    print(f"     Sample tokens: {sample_tokens}")
        
        # Analyze ColBERT vectors if present
        if 'colbert_vecs' in embeddings:
            colbert = embeddings['colbert_vecs']
            print(f"   - colbert_vecs: type={type(colbert)}, shape={colbert.shape if hasattr(colbert, 'shape') else 'N/A'}")
    
    elif isinstance(embeddings, (np.ndarray, list)):
        print(f"   Output is array/list with shape: {embeddings.shape if hasattr(embeddings, 'shape') else len(embeddings)}")
    else:
        print(f"   Output type: {type(embeddings)}")


def test_hybrid_compatibility():
    """Test compatibility for hybrid search"""
    print("\n" + "="*60)
    print("Testing Hybrid Search Compatibility")
    print("="*60)
    
    try:
        from FlagEmbedding import BGEM3FlagModel
        
        model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
        query = "machine learning algorithms"
        
        # Get both dense and sparse
        embeddings = model.encode(
            [query],
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False
        )
        
        # Try to format for Qdrant
        print("\n📊 Formatting for Qdrant:")
        
        # Dense vector
        if 'dense_vecs' in embeddings:
            dense_vector = embeddings['dense_vecs'][0].flatten().tolist()
            print(f"✅ Dense vector: {len(dense_vector)} dimensions")
        
        # Sparse vector
        if 'lexical_weights' in embeddings and embeddings['lexical_weights']:
            sparse_data = embeddings['lexical_weights'][0]
            if sparse_data:
                sparse_dict = {
                    'indices': list(sparse_data.keys()),
                    'values': list(sparse_data.values())
                }
                print(f"✅ Sparse vector: {len(sparse_dict['indices'])} non-zero elements")
                print(f"   Sample indices: {sparse_dict['indices'][:5]}")
                print(f"   Sample values: {sparse_dict['values'][:5]}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in hybrid compatibility: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_versions():
    """Check installed versions"""
    print("\n" + "="*60)
    print("Version Information")
    print("="*60)
    
    # Python version
    print(f"Python: {sys.version}")
    
    # Check sentence-transformers
    try:
        import sentence_transformers
        print(f"sentence-transformers: {sentence_transformers.__version__}")
    except ImportError:
        print("sentence-transformers: NOT INSTALLED")
    
    # Check FlagEmbedding
    try:
        import FlagEmbedding
        print(f"FlagEmbedding: installed (version not accessible)")
    except ImportError:
        print("FlagEmbedding: NOT INSTALLED")
    
    # Check transformers
    try:
        import transformers
        print(f"transformers: {transformers.__version__}")
    except ImportError:
        print("transformers: NOT INSTALLED")
    
    # Check torch
    try:
        import torch
        print(f"torch: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.backends.mps.is_available():
            print(f"MPS (Apple Silicon) available: True")
    except ImportError:
        print("torch: NOT INSTALLED")


def main():
    """Run all tests"""
    print("\n" + "#"*60)
    print("# BGE-M3 Model Diagnostic Tests")
    print("#"*60)
    
    # Check versions first
    check_versions()
    
    # Test different loading methods
    results = {}
    
    results['sentence_transformers'] = test_sentence_transformers()
    results['flag_embedding'] = test_flag_embedding()
    results['hybrid_compatibility'] = test_hybrid_compatibility()
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    for test_name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name:30} {status}")
    
    # Recommendations
    print("\n" + "="*60)
    print("RECOMMENDATIONS")
    print("="*60)
    
    if results['flag_embedding'] and results['hybrid_compatibility']:
        print("✅ FlagEmbedding is working - use for hybrid search")
    elif results['sentence_transformers']:
        print("⚠️  Use sentence-transformers for dense-only search")
        print("   FlagEmbedding issues need to be resolved for sparse vectors")
    else:
        print("❌ Both methods have issues - check installations")
    
    return all(results.values())


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)