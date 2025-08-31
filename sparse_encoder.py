"""
Sparse Encoder for Hybrid Search
Implements BM25-based sparse vector generation for Qdrant hybrid search
"""

import logging
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import scipy.sparse as sp

logger = logging.getLogger(__name__)


class SparseEncoder:
    """
    BM25-based sparse encoder for hybrid search
    Generates sparse vectors compatible with Qdrant's sparse vector format
    """
    
    def __init__(self, 
                 max_features: int = 10000,
                 ngram_range: Tuple[int, int] = (1, 2),
                 min_df: int = 2,
                 k1: float = 1.2,
                 b: float = 0.75):
        """
        Initialize sparse encoder with BM25 parameters
        
        Args:
            max_features: Maximum number of features (vocabulary size)
            ngram_range: N-gram range for tokenization
            min_df: Minimum document frequency
            k1: BM25 term frequency saturation parameter
            b: BM25 length normalization parameter
        """
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.k1 = k1
        self.b = b
        
        # Initialize TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            sublinear_tf=True,  # Use log normalization
            use_idf=True,
            smooth_idf=True,
            norm=None  # We'll apply BM25 normalization ourselves
        )
        
        self.fitted = False
        self.doc_lengths = None
        self.avg_doc_length = None
        self.idf_values = None
        
    def fit(self, corpus: List[str]) -> 'SparseEncoder':
        """
        Fit the encoder on a corpus of documents
        
        Args:
            corpus: List of text documents
            
        Returns:
            Self for chaining
        """
        if not corpus:
            raise ValueError("Corpus cannot be empty")
            
        logger.info(f"Fitting sparse encoder on {len(corpus)} documents")
        
        # Fit TF-IDF vectorizer
        tfidf_matrix = self.vectorizer.fit_transform(corpus)
        
        # Store document lengths and average
        self.doc_lengths = np.array(tfidf_matrix.sum(axis=1)).flatten()
        self.avg_doc_length = np.mean(self.doc_lengths)
        
        # Extract IDF values from the vectorizer
        self.idf_values = self.vectorizer.idf_
        
        self.fitted = True
        logger.info(f"Sparse encoder fitted with vocabulary size: {len(self.vectorizer.vocabulary_)}")
        
        return self
        
    def generate_sparse_vector(self, text: str) -> Dict[str, Any]:
        """
        Generate sparse vector for a text in Qdrant-compatible format
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with 'indices' and 'values' for Qdrant sparse vector
        """
        if not self.fitted:
            raise RuntimeError("Encoder must be fitted before generating vectors")
            
        if not text or not text.strip():
            # Return empty sparse vector
            return {'indices': [], 'values': []}
            
        try:
            # Transform text to TF vector
            tf_vector = self.vectorizer.transform([text])
            
            # Apply BM25 transformation
            bm25_vector = self._apply_bm25(tf_vector)
            
            # Convert to Qdrant sparse format
            # Get non-zero indices and values
            if sp.issparse(bm25_vector):
                coo = bm25_vector.tocoo()
                indices = coo.col.tolist()
                values = coo.data.tolist()
            else:
                # Dense array
                non_zero = np.nonzero(bm25_vector[0])[0]
                indices = non_zero.tolist()
                values = bm25_vector[0][non_zero].tolist()
            
            # Filter out very small values to reduce vector size
            threshold = 0.01
            filtered_pairs = [(idx, val) for idx, val in zip(indices, values) if abs(val) > threshold]
            
            if filtered_pairs:
                indices, values = zip(*filtered_pairs)
                indices = list(indices)
                values = list(values)
            else:
                indices = []
                values = []
                
            # Normalize values to [0, 1] range for better combination with dense vectors
            if values:
                max_val = max(abs(v) for v in values)
                if max_val > 0:
                    values = [v / max_val for v in values]
            
            return {
                'indices': indices,
                'values': values
            }
            
        except Exception as e:
            logger.error(f"Error generating sparse vector: {e}")
            return {'indices': [], 'values': []}
    
    def _apply_bm25(self, tf_vector):
        """
        Apply BM25 transformation to TF vector
        
        Args:
            tf_vector: Term frequency vector
            
        Returns:
            BM25-weighted vector
        """
        # Get term frequencies
        tf = tf_vector.toarray() if sp.issparse(tf_vector) else tf_vector
        
        # Calculate BM25 scores
        # BM25 formula: IDF * (TF * (k1 + 1)) / (TF + k1 * (1 - b + b * doc_len / avg_doc_len))
        
        # Document length (sum of term frequencies)
        doc_len = tf.sum()
        
        # Length normalization factor
        len_norm = 1 - self.b + self.b * (doc_len / self.avg_doc_length if self.avg_doc_length > 0 else 1)
        
        # Apply BM25 scoring
        bm25_scores = np.zeros_like(tf)
        non_zero = tf[0] > 0
        
        if np.any(non_zero):
            tf_values = tf[0][non_zero]
            idf_subset = self.idf_values[non_zero]
            
            # BM25 calculation
            numerator = tf_values * (self.k1 + 1)
            denominator = tf_values + self.k1 * len_norm
            bm25_scores[0][non_zero] = idf_subset * (numerator / denominator)
        
        return bm25_scores
    
    def save_model(self, path: str):
        """
        Save the fitted model to disk
        
        Args:
            path: File path to save the model
        """
        if not self.fitted:
            raise RuntimeError("Cannot save unfitted model")
            
        model_path = Path(path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'vectorizer': self.vectorizer,
            'doc_lengths': self.doc_lengths,
            'avg_doc_length': self.avg_doc_length,
            'idf_values': self.idf_values,
            'max_features': self.max_features,
            'ngram_range': self.ngram_range,
            'min_df': self.min_df,
            'k1': self.k1,
            'b': self.b,
            'fitted': self.fitted
        }
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
            
        logger.info(f"Sparse encoder model saved to {model_path}")
    
    def load_model(self, path: str) -> 'SparseEncoder':
        """
        Load a fitted model from disk
        
        Args:
            path: File path to load the model from
            
        Returns:
            Self for chaining
        """
        model_path = Path(path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
            
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
            
        self.vectorizer = model_data['vectorizer']
        self.doc_lengths = model_data['doc_lengths']
        self.avg_doc_length = model_data['avg_doc_length']
        self.idf_values = model_data['idf_values']
        self.max_features = model_data['max_features']
        self.ngram_range = model_data['ngram_range']
        self.min_df = model_data['min_df']
        self.k1 = model_data['k1']
        self.b = model_data['b']
        self.fitted = model_data['fitted']
        
        logger.info(f"Sparse encoder model loaded from {model_path}")
        return self
    
    def get_vocabulary_size(self) -> int:
        """Get the size of the fitted vocabulary"""
        if not self.fitted:
            return 0
        return len(self.vectorizer.vocabulary_)
    
    def get_feature_names(self) -> List[str]:
        """Get the feature names (terms) from the fitted vectorizer"""
        if not self.fitted:
            return []
        return self.vectorizer.get_feature_names_out().tolist()


# Test function
def test_sparse_encoder():
    """Test the sparse encoder with sample data"""
    # Sample corpus
    corpus = [
        "Machine learning is a subset of artificial intelligence",
        "Deep learning uses neural networks with multiple layers",
        "Natural language processing helps computers understand human language",
        "Computer vision enables machines to interpret visual information",
        "Reinforcement learning involves agents learning through trial and error"
    ]
    
    # Initialize and fit encoder
    encoder = SparseEncoder(max_features=100, ngram_range=(1, 2))
    encoder.fit(corpus)
    
    print(f"Vocabulary size: {encoder.get_vocabulary_size()}")
    
    # Test query
    query = "neural networks for deep learning"
    sparse_vector = encoder.generate_sparse_vector(query)
    
    print(f"\nQuery: {query}")
    print(f"Sparse vector indices: {sparse_vector['indices'][:10]}...")  # Show first 10
    print(f"Sparse vector values: {[f'{v:.3f}' for v in sparse_vector['values'][:10]]}...")
    print(f"Total non-zero elements: {len(sparse_vector['indices'])}")
    
    # Test save/load
    test_path = "test_sparse_model.pkl"
    encoder.save_model(test_path)
    
    new_encoder = SparseEncoder()
    new_encoder.load_model(test_path)
    
    # Verify loaded model works
    sparse_vector2 = new_encoder.generate_sparse_vector(query)
    assert sparse_vector['indices'] == sparse_vector2['indices'], "Loaded model produces different results!"
    print("\n✅ Save/load test passed")
    
    # Clean up
    Path(test_path).unlink(missing_ok=True)
    
    return encoder


if __name__ == "__main__":
    test_sparse_encoder()