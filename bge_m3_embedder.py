"""
BGE-M3 Embedder for ArXiv Collector
Provides dense and sparse vector embeddings using BGE-M3 model
Replaces expensive Gemini API with local, high-quality embeddings
"""

import logging
import torch
import numpy as np
from typing import List, Dict, Any, Optional, Union, Tuple
from pathlib import Path
import time
import json
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from functools import lru_cache

try:
    from FlagEmbedding import BGEM3FlagModel
except ImportError:
    raise ImportError(
        "FlagEmbedding not installed. Install with: pip install FlagEmbedding"
    )

import config

# Set up logging
logger = logging.getLogger(__name__)

class BGEM3Embedder:
    """
    BGE-M3 embedder for multi-vector generation
    
    Features:
    - Dense vectors (1024-dim) for semantic similarity
    - Sparse vectors for keyword matching
    - Batch processing for efficiency
    - Comprehensive error handling and logging
    - Memory management and optimization
    """
    
    # Model configuration
    DEFAULT_MODEL_NAME = 'BAAI/bge-m3'
    DEFAULT_MAX_LENGTH = 8192  # BGE-M3 supports up to 8192 tokens
    DEFAULT_BATCH_SIZE = 32
    DENSE_DIM = 1024  # BGE-M3 dense vector dimension
    
    def __init__(self, 
                 model_name: str = None,
                 device: str = None,
                 use_fp16: bool = True,
                 max_length: int = None,
                 batch_size: int = None,
                 normalize: bool = True):
        """
        Initialize BGE-M3 embedder
        
        Args:
            model_name: HuggingFace model name (default: BAAI/bge-m3)
            device: Device to use ('cuda', 'cpu', 'auto')
            use_fp16: Use half precision for speed/memory (default: True)
            max_length: Maximum sequence length (default: 8192)
            batch_size: Batch size for processing (default: 32)
            normalize: Normalize dense vectors (default: True)
        """
        self.model_name = model_name or self.DEFAULT_MODEL_NAME
        self.max_length = max_length or self.DEFAULT_MAX_LENGTH
        self.batch_size = batch_size or self.DEFAULT_BATCH_SIZE
        self.normalize = normalize
        self.use_fp16 = use_fp16
        
        # Determine device
        if device is None or device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        # Initialize model
        self.model = None
        self._model_lock = threading.Lock()
        self._load_model()
        
        # Performance tracking
        self.stats = {
            'total_embeddings': 0,
            'total_time': 0.0,
            'batch_count': 0,
            'error_count': 0,
            'last_reset': datetime.now().isoformat()
        }
        
        logger.info(f"✅ BGE-M3 Embedder initialized")
        logger.info(f"📦 Model: {self.model_name}")
        logger.info(f"🔧 Device: {self.device}")
        logger.info(f"🎯 Max Length: {self.max_length}")
        logger.info(f"📏 Batch Size: {self.batch_size}")
        logger.info(f"⚡ FP16: {self.use_fp16}")
        
    def _load_model(self):
        """Load the BGE-M3 model with error handling"""
        try:
            logger.info(f"Loading BGE-M3 model: {self.model_name}")
            start_time = time.time()
            
            self.model = BGEM3FlagModel(
                model_name_or_path=self.model_name,
                use_fp16=self.use_fp16,
                device=self.device,
                # Additional optimization settings
                normalize=self.normalize,
                query_instruction_for_retrieval="",  # No special query instruction
                passage_instruction_for_retrieval=""  # No special passage instruction
            )
            
            load_time = time.time() - start_time
            logger.info(f"✅ Model loaded in {load_time:.2f}s")
            
            # Test model with a simple example
            self._test_model()
            
        except Exception as e:
            logger.error(f"❌ Failed to load BGE-M3 model: {e}")
            raise RuntimeError(f"Could not load BGE-M3 model: {e}")
    
    def _test_model(self):
        """Test model with a simple example"""
        try:
            test_text = "This is a test for BGE-M3 embedding model."
            result = self.model.encode(
                [test_text], 
                batch_size=1,
                max_length=512,  # Use shorter length for test
                return_dense=True,
                return_sparse=True
            )
            
            # Validate outputs
            assert 'dense_vecs' in result, "Dense vectors not found in test output"
            assert 'lexical_weights' in result, "Sparse vectors not found in test output"
            assert result['dense_vecs'].shape[1] == self.DENSE_DIM, f"Expected dense dim {self.DENSE_DIM}, got {result['dense_vecs'].shape[1]}"
            
            logger.info("✅ Model test passed")
            
        except Exception as e:
            logger.error(f"❌ Model test failed: {e}")
            raise RuntimeError(f"Model test failed: {e}")
    
    @lru_cache(maxsize=1000)
    def _get_optimal_batch_size(self, text_length: int) -> int:
        """
        Get optimal batch size based on text length to prevent OOM
        
        Args:
            text_length: Average text length in characters
            
        Returns:
            Optimal batch size
        """
        # Heuristic: reduce batch size for longer texts
        if text_length > 4000:
            return max(4, self.batch_size // 4)
        elif text_length > 2000:
            return max(8, self.batch_size // 2)
        else:
            return self.batch_size
    
    def encode_batch(self, 
                     texts: List[str],
                     return_dense: bool = True,
                     return_sparse: bool = True,
                     max_length: int = None) -> Dict[str, Any]:
        """
        Encode a batch of texts to multiple vector types
        
        Args:
            texts: List of input texts
            return_dense: Whether to return dense vectors
            return_sparse: Whether to return sparse vectors
            max_length: Override max sequence length
            
        Returns:
            Dictionary containing:
            - 'dense': np.array of shape [batch_size, 1024] (if return_dense=True)
            - 'sparse': List of dicts with 'indices' and 'values' (if return_sparse=True)
            - 'metadata': Processing metadata
        """
        if not texts:
            logger.warning("Empty text list provided")
            return self._empty_result(return_dense, return_sparse)
            
        # Filter out None and empty texts
        valid_texts = [text for text in texts if text and text.strip()]
        if not valid_texts:
            logger.warning("No valid texts after filtering")
            return self._empty_result(return_dense, return_sparse)
        
        start_time = time.time()
        max_length = max_length or self.max_length
        
        try:
            with self._model_lock:
                # Determine optimal batch size
                avg_text_length = np.mean([len(text) for text in valid_texts])
                optimal_batch_size = self._get_optimal_batch_size(int(avg_text_length))
                
                logger.debug(f"Encoding {len(valid_texts)} texts with batch_size={optimal_batch_size}")
                
                # Encode with BGE-M3
                result = self.model.encode(
                    valid_texts,
                    batch_size=optimal_batch_size,
                    max_length=max_length,
                    return_dense=return_dense,
                    return_sparse=return_sparse
                )
                
            # Process results
            output = {}
            metadata = {
                'batch_size': len(valid_texts),
                'processing_time': time.time() - start_time,
                'avg_text_length': avg_text_length,
                'max_length': max_length
            }
            
            # Dense vectors
            if return_dense and 'dense_vecs' in result:
                dense_vecs = result['dense_vecs']
                if isinstance(dense_vecs, torch.Tensor):
                    dense_vecs = dense_vecs.cpu().numpy()
                output['dense'] = dense_vecs
                logger.debug(f"Dense vectors shape: {dense_vecs.shape}")
            
            # Sparse vectors - convert to Qdrant format
            if return_sparse and 'lexical_weights' in result:
                sparse_vectors = []
                lexical_weights = result['lexical_weights']
                
                for weights in lexical_weights:
                    if weights:  # weights is a dict of {token_id: weight}
                        # Sort by weight descending and take top terms
                        sorted_items = sorted(weights.items(), key=lambda x: x[1], reverse=True)
                        
                        # More lenient filtering for better coverage
                        # Lower threshold from 0.01 to 0.001 and increase max terms
                        filtered_items = [(int(idx), float(val)) for idx, val in sorted_items 
                                        if val > 0.001][:2000]  # Increased from 1000 to 2000 terms
                        
                        if filtered_items:
                            indices, values = zip(*filtered_items)
                            sparse_vectors.append({
                                'indices': list(indices),
                                'values': list(values)
                            })
                        else:
                            # Fallback: Create minimal sparse vector with at least one term
                            # Use the top term even if below threshold
                            if sorted_items:
                                top_idx, top_val = sorted_items[0]
                                sparse_vectors.append({
                                    'indices': [int(top_idx)],
                                    'values': [float(top_val)]
                                })
                                logger.debug(f"Created fallback sparse vector with 1 term")
                            else:
                                # Last resort: Create default sparse vector
                                # Use a special token index with minimal weight
                                sparse_vectors.append({
                                    'indices': [0],  # Use token 0 as fallback
                                    'values': [0.001]  # Minimal weight
                                })
                                logger.debug(f"Created default sparse vector")
                    else:
                        # No weights at all - create default sparse vector
                        sparse_vectors.append({
                            'indices': [0],  # Use token 0 as fallback
                            'values': [0.001]  # Minimal weight
                        })
                        logger.debug(f"Created default sparse vector for empty weights")
                        
                output['sparse'] = sparse_vectors
                logger.debug(f"Generated {len(sparse_vectors)} sparse vectors")
            
            # Update stats
            self.stats['total_embeddings'] += len(valid_texts)
            self.stats['total_time'] += metadata['processing_time']
            self.stats['batch_count'] += 1
            
            output['metadata'] = metadata
            
            logger.info(f"✅ Encoded {len(valid_texts)} texts in {metadata['processing_time']:.2f}s "
                       f"({len(valid_texts)/metadata['processing_time']:.1f} texts/sec)")
            
            return output
            
        except Exception as e:
            self.stats['error_count'] += 1
            logger.error(f"❌ Error encoding batch: {e}")
            logger.debug(f"Batch details: {len(valid_texts)} texts, avg_len={avg_text_length:.1f}")
            
            # Return empty result on error
            return self._empty_result(return_dense, return_sparse, error=str(e))
    
    def encode_single(self, 
                     text: str,
                     return_dense: bool = True,
                     return_sparse: bool = True) -> Dict[str, Any]:
        """
        Encode a single text (wrapper around batch encoding)
        
        Args:
            text: Input text
            return_dense: Whether to return dense vector
            return_sparse: Whether to return sparse vector
            
        Returns:
            Dictionary with single vectors (not batched)
        """
        batch_result = self.encode_batch(
            [text], 
            return_dense=return_dense,
            return_sparse=return_sparse
        )
        
        # Extract single vectors from batch result
        result = {'metadata': batch_result.get('metadata', {})}
        
        if 'dense' in batch_result and len(batch_result['dense']) > 0:
            result['dense'] = batch_result['dense'][0]
            
        if 'sparse' in batch_result and len(batch_result['sparse']) > 0:
            result['sparse'] = batch_result['sparse'][0]
                
        return result
    
    def encode_documents_parallel(self, 
                                  texts: List[str],
                                  max_workers: int = 4,
                                  return_dense: bool = True,
                                  return_sparse: bool = True) -> Dict[str, Any]:
        """
        Encode large number of documents using parallel processing
        
        Args:
            texts: List of texts to encode
            max_workers: Number of parallel workers
            return_dense: Whether to return dense vectors
            return_sparse: Whether to return sparse vectors
            
        Returns:
            Combined results from all batches
        """
        if not texts:
            return self._empty_result(return_dense, return_sparse)
        
        logger.info(f"Processing {len(texts)} documents with {max_workers} workers")
        
        # Split into chunks for parallel processing
        chunk_size = max(1, len(texts) // max_workers)
        text_chunks = [texts[i:i + chunk_size] for i in range(0, len(texts), chunk_size)]
        
        all_dense = []
        all_sparse = []
        total_processing_time = 0
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all chunks
            future_to_chunk = {
                executor.submit(
                    self.encode_batch, 
                    chunk,
                    return_dense=return_dense,
                    return_sparse=return_sparse,
                    return_colbert=return_colbert
                ): i for i, chunk in enumerate(text_chunks)
            }
            
            # Collect results
            for future in as_completed(future_to_chunk):
                chunk_idx = future_to_chunk[future]
                try:
                    chunk_result = future.result()
                    
                    if 'dense' in chunk_result:
                        all_dense.extend(chunk_result['dense'])
                    if 'sparse' in chunk_result:
                        all_sparse.extend(chunk_result['sparse'])
                        
                    total_processing_time += chunk_result.get('metadata', {}).get('processing_time', 0)
                    
                    logger.info(f"✅ Completed chunk {chunk_idx + 1}/{len(text_chunks)}")
                    
                except Exception as e:
                    logger.error(f"❌ Error processing chunk {chunk_idx}: {e}")
        
        # Combine results
        result = {}
        
        if return_dense and all_dense:
            result['dense'] = np.vstack(all_dense) if len(all_dense) > 1 else np.array(all_dense)
            
        if return_sparse and all_sparse:
            result['sparse'] = all_sparse
            
        result['metadata'] = {
            'total_documents': len(texts),
            'total_processing_time': total_processing_time,
            'parallel_workers': max_workers,
            'chunks_processed': len(text_chunks)
        }
        
        logger.info(f"✅ Parallel encoding complete: {len(texts)} docs in {total_processing_time:.2f}s")
        
        return result
    
    def _empty_result(self, return_dense: bool, return_sparse: bool, error: str = None) -> Dict[str, Any]:
        """Generate empty result structure"""
        result = {}
        
        if return_dense:
            result['dense'] = np.array([]).reshape(0, self.DENSE_DIM)
        if return_sparse:
            result['sparse'] = []
            
        result['metadata'] = {
            'batch_size': 0,
            'processing_time': 0.0,
            'error': error
        }
        
        return result
    
    def get_stats(self) -> Dict[str, Any]:
        """Get embedding statistics"""
        if self.stats['total_time'] > 0:
            avg_time_per_embedding = self.stats['total_time'] / self.stats['total_embeddings']
            embeddings_per_second = self.stats['total_embeddings'] / self.stats['total_time']
        else:
            avg_time_per_embedding = 0
            embeddings_per_second = 0
            
        return {
            **self.stats,
            'avg_time_per_embedding': avg_time_per_embedding,
            'embeddings_per_second': embeddings_per_second,
            'device': self.device,
            'model_name': self.model_name
        }
    
    def reset_stats(self):
        """Reset performance statistics"""
        self.stats = {
            'total_embeddings': 0,
            'total_time': 0.0,
            'batch_count': 0,
            'error_count': 0,
            'last_reset': datetime.now().isoformat()
        }
        logger.info("📊 Statistics reset")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        return {
            'model_name': self.model_name,
            'device': self.device,
            'use_fp16': self.use_fp16,
            'max_length': self.max_length,
            'batch_size': self.batch_size,
            'dense_dim': self.DENSE_DIM,
            'normalize': self.normalize,
            'cuda_available': torch.cuda.is_available(),
            'torch_version': torch.__version__
        }
    
    def __del__(self):
        """Cleanup when embedder is destroyed"""
        try:
            if hasattr(self, 'model') and self.model is not None:
                # Clear GPU memory if using CUDA
                if self.device == 'cuda' and torch.cuda.is_available():
                    torch.cuda.empty_cache()
        except:
            pass


def create_embedder(model_name: str = None, device: str = None, **kwargs) -> BGEM3Embedder:
    """
    Factory function to create BGE-M3 embedder
    
    Args:
        model_name: Model name (default: BAAI/bge-m3)
        device: Device ('cuda', 'cpu', 'auto')
        **kwargs: Additional arguments for BGEM3Embedder
        
    Returns:
        Configured BGEM3Embedder instance
    """
    return BGEM3Embedder(model_name=model_name, device=device, **kwargs)


# Test and benchmark function
def test_bge_m3_embedder():
    """Test the BGE-M3 embedder with sample data"""
    print("🧪 Testing BGE-M3 Embedder")
    
    # Sample texts from different domains
    sample_texts = [
        "Machine learning is a method of data analysis that automates analytical model building.",
        "Deep neural networks have revolutionized computer vision tasks.",
        "Natural language processing helps computers understand human language.",
        "Reinforcement learning agents learn optimal policies through trial and error.",
        "Transformers use self-attention mechanisms to process sequential data effectively."
    ]
    
    try:
        # Initialize embedder
        print("📦 Initializing BGE-M3 embedder...")
        embedder = create_embedder()
        
        print(f"ℹ️ Model Info: {json.dumps(embedder.get_model_info(), indent=2)}")
        
        # Test single encoding
        print("\n🔍 Testing single text encoding...")
        single_result = embedder.encode_single(sample_texts[0])
        
        print(f"✅ Single encoding results:")
        if 'dense' in single_result:
            print(f"   Dense vector shape: {single_result['dense'].shape}")
        if 'sparse' in single_result:
            print(f"   Sparse vector: {len(single_result['sparse']['indices'])} non-zero elements")
        
        # Test batch encoding
        print("\n🔍 Testing batch encoding...")
        batch_result = embedder.encode_batch(sample_texts)
        
        print(f"✅ Batch encoding results:")
        if 'dense' in batch_result:
            print(f"   Dense vectors shape: {batch_result['dense'].shape}")
        if 'sparse' in batch_result:
            print(f"   Sparse vectors: {len(batch_result['sparse'])} vectors")
        
        # Test parallel encoding
        print("\n🔍 Testing parallel encoding...")
        extended_texts = sample_texts * 20  # 100 texts
        parallel_result = embedder.encode_documents_parallel(
            extended_texts, 
            max_workers=2
        )
        
        print(f"✅ Parallel encoding results:")
        if 'dense' in parallel_result:
            print(f"   Dense vectors shape: {parallel_result['dense'].shape}")
        if 'sparse' in parallel_result:
            print(f"   Sparse vectors: {len(parallel_result['sparse'])} vectors")
        
        # Performance stats
        print(f"\n📊 Performance Stats:")
        stats = embedder.get_stats()
        for key, value in stats.items():
            print(f"   {key}: {value}")
        
        print("\n✅ All tests passed!")
        return embedder
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        raise


if __name__ == "__main__":
    test_bge_m3_embedder()