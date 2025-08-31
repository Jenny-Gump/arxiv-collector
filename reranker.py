"""
Enhanced BGE-Reranker for Production Search Quality
Local reranking using BAAI/bge-reranker-v2-m3 model with SLO monitoring
Performance Target: P95 ≤ 5 seconds for search+rerank pipeline
"""

import logging
import numpy as np
from typing import List, Dict, Any, Tuple, Optional, Union
from pathlib import Path
import time
import torch
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import warnings
from collections import deque
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from sentence_transformers import CrossEncoder
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("sentence-transformers not available. Please install with: pip install sentence-transformers")

import config

# Set up logging
logger = logging.getLogger(__name__)

@dataclass
class RerankingMetrics:
    """Performance metrics for reranking operations"""
    total_time: float = 0.0
    model_inference_time: float = 0.0
    preprocessing_time: float = 0.0
    postprocessing_time: float = 0.0
    batch_size: int = 0
    input_count: int = 0
    output_count: int = 0
    confidence_scores: List[float] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)
    
    @property
    def throughput(self) -> float:
        """Documents processed per second"""
        return self.input_count / max(0.001, self.total_time)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'total_time': self.total_time,
            'model_inference_time': self.model_inference_time,
            'preprocessing_time': self.preprocessing_time,
            'postprocessing_time': self.postprocessing_time,
            'batch_size': self.batch_size,
            'input_count': self.input_count,
            'output_count': self.output_count,
            'throughput': self.throughput,
            'confidence_range': f"{min(self.confidence_scores, default=0):.3f}-{max(self.confidence_scores, default=0):.3f}" if self.confidence_scores else "N/A",
            'timestamp': self.timestamp.isoformat()
        }

@dataclass
class SLOMetrics:
    """SLO tracking for reranking performance"""
    p95_target: float = 5.0  # 5 second P95 target
    p99_target: float = 10.0  # 10 second P99 target
    window_size: int = 100  # Rolling window size
    
    def __post_init__(self):
        self.latencies = deque(maxlen=self.window_size)
        self.violations = deque(maxlen=self.window_size)
        self.lock = threading.Lock()
    
    def record_latency(self, latency: float):
        """Record a latency measurement"""
        with self.lock:
            self.latencies.append(latency)
            # Record violations
            p95_violation = latency > self.p95_target
            self.violations.append(p95_violation)
    
    def get_percentiles(self) -> Dict[str, float]:
        """Get current performance percentiles"""
        with self.lock:
            if not self.latencies:
                return {'p50': 0.0, 'p95': 0.0, 'p99': 0.0}
            
            sorted_latencies = sorted(self.latencies)
            n = len(sorted_latencies)
            
            return {
                'p50': sorted_latencies[int(0.5 * n)] if n > 0 else 0.0,
                'p95': sorted_latencies[int(0.95 * n)] if n > 0 else 0.0,
                'p99': sorted_latencies[int(0.99 * n)] if n > 0 else 0.0,
                'count': n
            }
    
    def get_slo_compliance(self) -> Dict[str, Any]:
        """Get SLO compliance metrics"""
        percentiles = self.get_percentiles()
        with self.lock:
            violation_rate = sum(self.violations) / max(1, len(self.violations))
        
        return {
            'p95_target': self.p95_target,
            'p95_current': percentiles['p95'],
            'p95_compliant': percentiles['p95'] <= self.p95_target,
            'p99_target': self.p99_target,
            'p99_current': percentiles['p99'],
            'p99_compliant': percentiles['p99'] <= self.p99_target,
            'violation_rate': violation_rate,
            'sample_count': percentiles['count']
        }


class Reranker:
    """
    BGE-Reranker v2-m3 for improving search result quality through local reranking
    
    This class uses a cross-encoder model to score query-document pairs,
    providing more accurate relevance scores than simple vector similarity.
    """
    
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", cache_dir: Optional[str] = None, enable_slo_monitoring: bool = True):
        """
        Initialize the reranker with BGE model
        
        Args:
            model_name: HuggingFace model name (default: BAAI/bge-reranker-v2-m3)
            cache_dir: Optional custom cache directory for model files
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers is required for reranking. Install with: pip install sentence-transformers")
        
        self.model_name = model_name
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Set cache directory
        if cache_dir:
            self.cache_dir = Path(cache_dir)
        else:
            self.cache_dir = config.BASE_DIR / "models" / "reranker"
        
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Performance tracking
        self.last_rerank_time = None
        self.total_reranks = 0
        self.metrics_history = deque(maxlen=1000)  # Keep last 1000 operations
        
        # SLO monitoring
        self.enable_slo_monitoring = enable_slo_monitoring
        if enable_slo_monitoring:
            self.slo_metrics = SLOMetrics()
        else:
            self.slo_metrics = None
            
        # Batch processing settings
        self.optimal_batch_size = 32
        self.max_batch_size = 100
        self.adaptive_batching = True
        
        logger.info(f"Initializing BGE Reranker: {model_name}")
        logger.info(f"Device: {self.device}")
        logger.info(f"Cache directory: {self.cache_dir}")
        
        # Load model on initialization
        self._load_model()
    
    def _load_model(self):
        """Load the BGE reranker model"""
        try:
            start_time = time.time()
            logger.info(f"Loading BGE reranker model: {self.model_name}")
            
            # Load the cross-encoder model
            # Note: Parameter changed from cache_dir to cache_folder in sentence-transformers v5+
            try:
                # Try new parameter name first
                self.model = CrossEncoder(
                    self.model_name,
                    device=self.device,
                    cache_folder=str(self.cache_dir)
                )
            except TypeError:
                # Fallback to old parameter name for older versions
                self.model = CrossEncoder(
                    self.model_name,
                    device=self.device,
                    cache_dir=str(self.cache_dir)
                )
            
            load_time = time.time() - start_time
            logger.info(f"✅ BGE reranker loaded successfully in {load_time:.2f}s")
            
            # Get model info
            try:
                model_size = self._estimate_model_size()
                logger.info(f"Estimated model size: {model_size:.1f}GB")
            except Exception as e:
                logger.debug(f"Could not estimate model size: {e}")
            
        except Exception as e:
            logger.error(f"Failed to load BGE reranker model: {e}")
            raise RuntimeError(f"Cannot load reranker model: {e}")
    
    def _estimate_model_size(self) -> float:
        """Estimate model size in GB"""
        try:
            # Count parameters
            total_params = sum(p.numel() for p in self.model.model.parameters())
            # Estimate size (4 bytes per float32 parameter)
            size_bytes = total_params * 4
            size_gb = size_bytes / (1024**3)
            return size_gb
        except:
            return 0.0
    
    def rerank_results(self, 
                      query: str, 
                      documents: List[Dict[str, Any]], 
                      top_k: int = 12,  # Changed to 12 as per requirements
                      score_field: str = 'chunk_text',
                      batch_size: Optional[int] = None,
                      include_confidence: bool = True,
                      max_input_docs: int = 50) -> Tuple[List[Dict[str, Any]], RerankingMetrics]:
        """
        Enhanced rerank search results using BGE cross-encoder model with SLO monitoring
        
        Args:
            query: Search query text
            documents: List of candidate documents (max 50 from hybrid search)
            top_k: Number of top results to return after reranking (default: 12)
            score_field: Field in document dict to use for reranking (default: 'chunk_text')
            batch_size: Batch size for model inference (auto-optimized if None)
            include_confidence: Include confidence scores and statistics
            max_input_docs: Maximum input documents to process (default: 50)
            
        Returns:
            Tuple of (reranked documents with updated scores, performance metrics)
        """
        # Initialize metrics
        start_time = time.time()
        metrics = RerankingMetrics(input_count=len(documents))
        
        # Early validation
        if not self.model:
            logger.error("Reranker model not loaded")
            metrics.total_time = time.time() - start_time
            return documents[:top_k], metrics
        
        if not documents:
            logger.warning("No documents provided for reranking")
            metrics.total_time = time.time() - start_time
            return [], metrics
        
        if not query or not query.strip():
            logger.warning("Empty query provided for reranking")
            metrics.total_time = time.time() - start_time
            return documents[:top_k], metrics
        
        # Limit input documents to max_input_docs (50)
        if len(documents) > max_input_docs:
            logger.info(f"Limiting input documents from {len(documents)} to {max_input_docs}")
            documents = documents[:max_input_docs]
            metrics.input_count = len(documents)
            
        # Determine optimal batch size
        if batch_size is None:
            batch_size = self._calculate_optimal_batch_size(len(documents))
        
        logger.info(f"Reranking {len(documents)} documents with query: '{query[:100]}...', target top_k: {top_k}")
        
        # Preprocessing phase
        preprocess_start = time.time()
        
        try:
            # Prepare query-document pairs for cross-encoder
            pairs = []
            valid_docs = []
            
            for doc in documents:
                # Get text to score against
                if score_field in doc and doc[score_field]:
                    doc_text = doc[score_field]
                elif 'abstract' in doc and doc['abstract']:
                    doc_text = doc['abstract']
                elif 'title' in doc and doc['title']:
                    doc_text = doc['title']
                else:
                    logger.warning(f"No valid text found in document {doc.get('arxiv_id', 'unknown')}")
                    continue
                
                # Truncate very long documents to avoid memory issues
                if len(doc_text) > 2000:
                    doc_text = doc_text[:2000] + "..."
                
                pairs.append([query, doc_text])
                valid_docs.append(doc)
            
            metrics.preprocessing_time = time.time() - preprocess_start
            
            if not pairs:
                logger.warning("No valid document pairs for reranking")
                metrics.total_time = time.time() - start_time
                return documents[:top_k], metrics
            
            # Model inference phase
            inference_start = time.time()
            logger.debug(f"Scoring {len(pairs)} query-document pairs in batches of {batch_size}")
            
            # Process in batches with optimization
            all_scores = self._batch_predict_with_optimization(pairs, batch_size)
            metrics.batch_size = batch_size
            metrics.model_inference_time = time.time() - inference_start
            
            # Postprocessing phase
            postprocess_start = time.time()
            
            # Combine documents with their reranking scores and add confidence metrics
            scored_docs = []
            confidence_scores = [float(score) for score in all_scores]
            metrics.confidence_scores = confidence_scores
            
            for doc, score in zip(valid_docs, all_scores):
                # Create a copy of the document to avoid modifying original
                reranked_doc = doc.copy()
                reranked_doc['rerank_score'] = float(score)
                reranked_doc['original_score'] = doc.get('score', 0.0)
                
                # Add confidence metrics if requested
                if include_confidence:
                    reranked_doc['confidence_percentile'] = self._calculate_confidence_percentile(score, confidence_scores)
                    reranked_doc['confidence_z_score'] = self._calculate_z_score(score, confidence_scores)
                
                scored_docs.append(reranked_doc)
            
            # Sort by reranking score (higher is better)
            scored_docs.sort(key=lambda x: x['rerank_score'], reverse=True)
            
            # Take top_k results
            final_results = scored_docs[:top_k]
            metrics.output_count = len(final_results)
            metrics.postprocessing_time = time.time() - postprocess_start
            
            # Finalize metrics
            total_time = time.time() - start_time
            metrics.total_time = total_time
            
            # Update performance tracking
            self.last_rerank_time = total_time
            self.total_reranks += 1
            self.metrics_history.append(metrics)
            
            # SLO monitoring
            if self.slo_metrics:
                self.slo_metrics.record_latency(total_time)
                
                # Check for SLO violations
                slo_status = self.slo_metrics.get_slo_compliance()
                if not slo_status['p95_compliant']:
                    logger.warning(f"⚠️  SLO violation: P95 {slo_status['p95_current']:.2f}s > {slo_status['p95_target']:.2f}s")
            
            logger.info(f"✅ Reranking completed in {total_time:.3f}s")
            if final_results:
                logger.info(f"Score range: {final_results[0]['rerank_score']:.3f} to {final_results[-1]['rerank_score']:.3f}")
                logger.info(f"Throughput: {metrics.throughput:.1f} docs/sec")
            
            return final_results, metrics
            
        except Exception as e:
            logger.error(f"Error during reranking: {e}")
            # Finalize metrics even on error
            metrics.total_time = time.time() - start_time
            # Fallback to original order
            return documents[:top_k], metrics
    
    def score_pairs(self, pairs: List[List[str]]) -> List[float]:
        """
        Score query-document pairs directly
        
        Args:
            pairs: List of [query, document] pairs
            
        Returns:
            List of relevance scores
        """
        if not self.model:
            raise RuntimeError("Reranker model not loaded")
        
        if not pairs:
            return []
        
        try:
            scores = self.model.predict(pairs)
            return [float(score) for score in scores]
        except Exception as e:
            logger.error(f"Error scoring pairs: {e}")
            return [0.0] * len(pairs)
    
    def _calculate_optimal_batch_size(self, num_documents: int) -> int:
        """Calculate optimal batch size based on number of documents and system constraints"""
        if not self.adaptive_batching:
            return self.optimal_batch_size
        
        # Adapt batch size based on document count and memory constraints
        if num_documents <= 10:
            return min(num_documents, 8)
        elif num_documents <= 25:
            return min(num_documents, 16)
        elif num_documents <= 50:
            return min(num_documents, 32)
        else:
            return min(num_documents, self.max_batch_size)
    
    def _batch_predict_with_optimization(self, pairs: List[List[str]], batch_size: int) -> List[float]:
        """Optimized batch prediction with parallel processing and score normalization"""
        if len(pairs) <= batch_size:
            # Single batch - process directly
            raw_scores = self.model.predict(pairs)
            return self._normalize_scores(raw_scores).tolist()
        
        # Multiple batches - consider parallel processing for very large sets
        all_scores = []
        
        if len(pairs) > 100 and batch_size < 50:
            # Use parallel processing for large sets with small batches
            batches = [pairs[i:i + batch_size] for i in range(0, len(pairs), batch_size)]
            
            with ThreadPoolExecutor(max_workers=2) as executor:
                future_to_batch = {executor.submit(self.model.predict, batch): batch for batch in batches}
                
                for future in as_completed(future_to_batch):
                    batch_scores = future.result()
                    all_scores.extend(batch_scores.tolist())
        else:
            # Sequential processing
            for i in range(0, len(pairs), batch_size):
                batch_pairs = pairs[i:i + batch_size]
                batch_scores = self.model.predict(batch_pairs)
                all_scores.extend(batch_scores.tolist())
        
        # Normalize all scores together to maintain relative rankings
        if all_scores:
            normalized = self._normalize_scores(np.array(all_scores))
            return normalized.tolist()
        
        return all_scores
    
    def _normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        """Normalize scores using softmax to ensure non-zero values
        
        Args:
            scores: Raw scores from the model
            
        Returns:
            Normalized scores in range (0, 1) that sum to 1
        """
        # Apply softmax normalization to avoid zero scores
        # This ensures all scores are positive and sum to 1
        scores_tensor = torch.tensor(scores, dtype=torch.float32)
        normalized = torch.softmax(scores_tensor, dim=0)
        
        # Validate normalization
        normalized_array = normalized.numpy()
        min_score = normalized_array.min()
        max_score = normalized_array.max()
        sum_scores = normalized_array.sum()
        
        logger.debug(f"Score normalization: min={min_score:.6f}, max={max_score:.6f}, sum={sum_scores:.6f}")
        
        # Additional check to prevent zero scores
        if min_score <= 0:
            logger.warning(f"Zero or negative scores detected after softmax! min={min_score}")
            # Add small epsilon to prevent zeros
            normalized_array = normalized_array + 1e-8
            # Re-normalize to maintain sum=1
            normalized_array = normalized_array / normalized_array.sum()
        
        return normalized_array
    
    def _calculate_confidence_percentile(self, score: float, all_scores: List[float]) -> float:
        """Calculate percentile rank of score among all scores"""
        if not all_scores:
            return 0.0
        
        sorted_scores = sorted(all_scores)
        rank = sum(1 for s in sorted_scores if s <= score)
        return (rank / len(sorted_scores)) * 100
    
    def _calculate_z_score(self, score: float, all_scores: List[float]) -> float:
        """Calculate z-score (standard deviations from mean)"""
        if len(all_scores) < 2:
            return 0.0
        
        mean_score = statistics.mean(all_scores)
        std_score = statistics.stdev(all_scores)
        
        if std_score == 0:
            return 0.0
        
        return (score - mean_score) / std_score
    
    def get_stats(self) -> Dict[str, Any]:
        """Get comprehensive reranker performance statistics"""
        base_stats = {
            'model_name': self.model_name,
            'device': self.device,
            'cache_dir': str(self.cache_dir),
            'model_loaded': self.model is not None,
            'total_reranks': self.total_reranks,
            'last_rerank_time': self.last_rerank_time,
            'estimated_model_size_gb': self._estimate_model_size() if self.model else 0.0,
            'slo_monitoring_enabled': self.enable_slo_monitoring
        }
        
        # Add recent performance metrics
        if self.metrics_history:
            recent_metrics = list(self.metrics_history)[-10:]  # Last 10 operations
            base_stats.update({
                'recent_avg_time': statistics.mean([m.total_time for m in recent_metrics]),
                'recent_avg_throughput': statistics.mean([m.throughput for m in recent_metrics]),
                'recent_avg_batch_size': statistics.mean([m.batch_size for m in recent_metrics])
            })
        
        # Add SLO metrics
        if self.slo_metrics:
            base_stats['slo_compliance'] = self.slo_metrics.get_slo_compliance()
            base_stats['performance_percentiles'] = self.slo_metrics.get_percentiles()
        
        return base_stats
    
    def get_performance_report(self) -> Dict[str, Any]:
        """Get detailed performance analysis report"""
        if not self.metrics_history:
            return {'message': 'No performance data available'}
        
        metrics_list = list(self.metrics_history)
        
        # Calculate comprehensive statistics
        total_times = [m.total_time for m in metrics_list]
        throughputs = [m.throughput for m in metrics_list]
        batch_sizes = [m.batch_size for m in metrics_list]
        
        report = {
            'summary': {
                'total_operations': len(metrics_list),
                'total_documents_processed': sum(m.input_count for m in metrics_list),
                'avg_latency': statistics.mean(total_times),
                'median_latency': statistics.median(total_times),
                'p95_latency': sorted(total_times)[int(0.95 * len(total_times))] if total_times else 0,
                'p99_latency': sorted(total_times)[int(0.99 * len(total_times))] if total_times else 0,
                'avg_throughput': statistics.mean(throughputs),
                'max_throughput': max(throughputs) if throughputs else 0
            },
            'optimization_insights': {
                'optimal_batch_size_used': statistics.mode(batch_sizes) if batch_sizes else 0,
                'batch_size_efficiency': self._analyze_batch_efficiency(metrics_list),
                'latency_trend': self._analyze_latency_trend(total_times[-20:]) if len(total_times) >= 20 else 'insufficient_data'
            },
            'slo_compliance': self.slo_metrics.get_slo_compliance() if self.slo_metrics else None,
            'recommendations': self._generate_optimization_recommendations(metrics_list)
        }
        
        return report
    
    def _analyze_batch_efficiency(self, metrics_list: List[RerankingMetrics]) -> Dict[str, Any]:
        """Analyze batch size efficiency"""
        batch_performance = {}
        
        for metric in metrics_list:
            batch_size = metric.batch_size
            if batch_size not in batch_performance:
                batch_performance[batch_size] = []
            batch_performance[batch_size].append(metric.throughput)
        
        efficiency_analysis = {}
        for batch_size, throughputs in batch_performance.items():
            efficiency_analysis[f'batch_{batch_size}'] = {
                'avg_throughput': statistics.mean(throughputs),
                'sample_count': len(throughputs)
            }
        
        return efficiency_analysis
    
    def _analyze_latency_trend(self, recent_latencies: List[float]) -> str:
        """Analyze recent latency trend"""
        if len(recent_latencies) < 10:
            return 'insufficient_data'
        
        # Simple trend analysis - compare first half vs second half
        mid_point = len(recent_latencies) // 2
        first_half_avg = statistics.mean(recent_latencies[:mid_point])
        second_half_avg = statistics.mean(recent_latencies[mid_point:])
        
        diff_pct = ((second_half_avg - first_half_avg) / first_half_avg) * 100
        
        if diff_pct > 10:
            return 'degrading'
        elif diff_pct < -10:
            return 'improving'
        else:
            return 'stable'
    
    def _generate_optimization_recommendations(self, metrics_list: List[RerankingMetrics]) -> List[str]:
        """Generate optimization recommendations based on performance data"""
        recommendations = []
        
        if not metrics_list:
            return ['No performance data available for recommendations']
        
        recent_metrics = metrics_list[-10:]  # Last 10 operations
        avg_latency = statistics.mean([m.total_time for m in recent_metrics])
        avg_throughput = statistics.mean([m.throughput for m in recent_metrics])
        
        # Latency recommendations
        if avg_latency > 3.0:
            recommendations.append('Consider reducing max_input_docs from 50 to 30-40 to improve latency')
            recommendations.append('Enable parallel batch processing for large document sets')
        
        # Throughput recommendations
        if avg_throughput < 10:
            recommendations.append('Increase batch size for better throughput (current avg may be too small)')
        
        # SLO recommendations
        if self.slo_metrics:
            slo_status = self.slo_metrics.get_slo_compliance()
            if not slo_status['p95_compliant']:
                recommendations.append(f'P95 latency ({slo_status["p95_current"]:.2f}s) exceeds target ({slo_status["p95_target"]:.2f}s)')
                recommendations.append('Consider GPU optimization or model quantization')
        
        # Efficiency recommendations
        batch_efficiency = self._analyze_batch_efficiency(recent_metrics)
        if batch_efficiency:
            best_batch_size = max(batch_efficiency.keys(), key=lambda k: batch_efficiency[k]['avg_throughput'])
            recommendations.append(f'Optimal batch size appears to be {best_batch_size.split("_")[1]} based on recent performance')
        
        return recommendations or ['Performance appears optimal - no specific recommendations']
    
    def warmup(self, sample_query: str = "machine learning", sample_doc: str = "This is a test document about artificial intelligence."):
        """
        Warm up the model with a sample query-document pair
        
        Args:
            sample_query: Sample query for warmup
            sample_doc: Sample document for warmup
        """
        if not self.model:
            logger.warning("Cannot warmup: model not loaded")
            return
        
        try:
            logger.info("Warming up reranker model...")
            start_time = time.time()
            
            # Score a sample pair
            _ = self.model.predict([[sample_query, sample_doc]])
            
            warmup_time = time.time() - start_time
            logger.info(f"✅ Reranker warmup completed in {warmup_time:.2f}s")
            
        except Exception as e:
            logger.error(f"Error during warmup: {e}")
    
    def cleanup(self):
        """Clean up model resources"""
        try:
            if self.model:
                # Clear CUDA cache if using GPU
                if self.device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                # Note: CrossEncoder doesn't have explicit cleanup method
                # but we can set to None to help garbage collection
                self.model = None
                
                logger.info("Reranker model cleaned up")
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")


def test_reranker():
    """Test the reranker with sample data"""
    try:
        print("🧪 Testing BGE Reranker...")
        
        # Initialize reranker
        reranker = Reranker()
        
        # Test data
        query = "machine learning deep neural networks"
        documents = [
            {
                'arxiv_id': 'test1',
                'title': 'Deep Learning for Computer Vision',
                'abstract': 'This paper presents a comprehensive study of deep learning techniques for computer vision tasks.',
                'chunk_text': 'Deep learning has revolutionized computer vision with convolutional neural networks.',
                'score': 0.8
            },
            {
                'arxiv_id': 'test2', 
                'title': 'Quantum Computing Algorithms',
                'abstract': 'We explore quantum algorithms for solving computational problems.',
                'chunk_text': 'Quantum computing uses quantum mechanical phenomena to perform computations.',
                'score': 0.7
            },
            {
                'arxiv_id': 'test3',
                'title': 'Neural Network Optimization',
                'abstract': 'A study of optimization techniques for training neural networks efficiently.',
                'chunk_text': 'Machine learning models require careful optimization of neural network parameters.',
                'score': 0.9
            }
        ]
        
        # Test reranking
        print(f"Original order: {[doc['arxiv_id'] for doc in documents]}")
        print(f"Original scores: {[doc['score'] for doc in documents]}")
        
        reranked, metrics = reranker.rerank_results(query, documents, top_k=3)
        
        print(f"Reranked order: {[doc['arxiv_id'] for doc in reranked]}")
        print(f"Rerank scores: {[round(doc['rerank_score'], 3) for doc in reranked]}")
        print(f"Performance: {metrics.total_time:.3f}s, {metrics.throughput:.1f} docs/sec")
        
        # Test stats
        stats = reranker.get_stats()
        print(f"Stats summary: SLO monitoring: {stats.get('slo_monitoring_enabled', False)}")
        
        # Test performance report
        if reranker.metrics_history:
            report = reranker.get_performance_report()
            print(f"Performance report: P95 latency: {report['summary']['p95_latency']:.3f}s")
        
        print("✅ Reranker test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Reranker test failed: {e}")
        return False


if __name__ == "__main__":
    test_reranker()