"""
Advanced Hybrid Search Pipeline for ArXiv Collector
Integrates BGE-M3's multi-vector capabilities with sophisticated fusion algorithms
Provides high-performance search with < 200ms latency for top-50 candidates
"""

import logging
import numpy as np
import time
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
import asyncio
from datetime import datetime
import json
from pathlib import Path

from bge_m3_embedder import BGEM3Embedder, create_embedder
from qdrant_manager import QdrantManager
from search_filters import SearchFilters, FilterConfig

# Set up logging
logger = logging.getLogger(__name__)

@dataclass
class SearchConfig:
    """Configuration for hybrid search operations"""
    # Fusion algorithm settings
    fusion_mode: str = "weighted"  # "weighted", "rrf", "cross_encoder"
    dense_weight: float = 0.5      # Weight for dense vector search
    sparse_weight: float = 0.3     # Weight for sparse vector search
    colbert_weight: float = 0.2    # Weight for ColBERT search
    
    # Performance settings
    candidate_limit: int = 50      # Top-K candidates for reranking
    reranker_output: int = 12      # Output from reranker (as per requirements)
    search_timeout: float = 0.2    # 200ms timeout
    parallel_search: bool = True   # Enable parallel vector searches
    
    # Quality settings
    score_threshold: float = 0.1   # Minimum similarity score
    diversity_factor: float = 0.1  # MMR diversity factor
    use_reranking: bool = True     # Enable cross-encoder reranking
    
    # Vector type toggles
    use_dense: bool = True
    use_sparse: bool = True
    use_colbert: bool = False      # Disabled by default for performance

@dataclass 
class SearchResult:
    """Structured search result with comprehensive metadata"""
    arxiv_id: str
    title: str
    abstract: str
    authors: List[str]
    categories: List[str]
    published_date: str
    pdf_url: str
    abs_url: str
    
    # Scoring information
    final_score: float
    dense_score: float = 0.0
    sparse_score: float = 0.0
    colbert_score: float = 0.0
    rerank_score: float = 0.0
    
    # Additional metadata
    is_chunked: bool = False
    chunk_index: Optional[int] = None
    chunk_text: Optional[str] = None
    embedding_model: str = "bge-m3"
    search_metadata: Dict[str, Any] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            'arxiv_id': self.arxiv_id,
            'title': self.title,
            'abstract': self.abstract,
            'authors': self.authors,
            'categories': self.categories,
            'published_date': self.published_date,
            'pdf_url': self.pdf_url,
            'abs_url': self.abs_url,
            'final_score': self.final_score,
            'dense_score': self.dense_score,
            'sparse_score': self.sparse_score,
            'colbert_score': self.colbert_score,
            'rerank_score': self.rerank_score,
            'is_chunked': self.is_chunked,
            'chunk_index': self.chunk_index,
            'chunk_text': self.chunk_text,
            'embedding_model': self.embedding_model,
            'search_metadata': self.search_metadata or {}
        }

@dataclass
class SearchMetrics:
    """Performance metrics for search operations"""
    total_time: float
    embedding_time: float
    search_time: float
    fusion_time: float
    rerank_time: float
    filter_time: float
    
    candidates_count: int
    results_count: int
    
    dense_results: int = 0
    sparse_results: int = 0
    colbert_results: int = 0
    
    cache_hits: int = 0
    cache_misses: int = 0

class AdvancedHybridSearch:
    """
    Advanced hybrid search pipeline using BGE-M3 multi-vector embeddings
    
    Features:
    - Multi-vector search (dense, sparse, ColBERT)
    - Advanced fusion algorithms (weighted, RRF, cross-encoder)
    - Intelligent filtering and caching
    - Performance optimization for <200ms latency
    - Comprehensive metrics logging
    """
    
    def __init__(self, 
                 qdrant_manager: QdrantManager = None,
                 embedder: BGEM3Embedder = None,
                 search_filters: SearchFilters = None,
                 config: SearchConfig = None):
        """
        Initialize advanced hybrid search
        
        Args:
            qdrant_manager: Qdrant database manager
            embedder: BGE-M3 embedder instance
            search_filters: Search filters manager
            config: Search configuration
        """
        self.config = config or SearchConfig()
        
        # Initialize components
        self.qdrant = qdrant_manager or QdrantManager()
        self.embedder = embedder or create_embedder(device='auto')
        self.filters = search_filters or SearchFilters()
        
        # Performance tracking
        self.metrics_history = []
        self.cache = {}
        self.cache_max_size = 1000
        
        # Cross-encoder for reranking (lazy initialization)
        self._reranker = None
        self._reranker_metrics = []  # Track reranking performance
        
        logger.info("✅ Advanced Hybrid Search initialized")
        logger.info(f"🔧 Config: {self.config}")
        
    def search(self, 
               query: str,
               limit: int = 10,
               filters: Optional[Dict[str, Any]] = None,
               config_override: Optional[SearchConfig] = None) -> Tuple[List[SearchResult], SearchMetrics]:
        """
        Perform advanced hybrid search with multi-vector fusion
        
        Args:
            query: Search query text
            limit: Maximum number of results to return
            filters: Optional filter conditions
            config_override: Optional configuration override
            
        Returns:
            Tuple of (search results, performance metrics)
        """
        start_time = time.time()
        config = config_override or self.config
        
        # Initialize metrics
        metrics = SearchMetrics(
            total_time=0, embedding_time=0, search_time=0,
            fusion_time=0, rerank_time=0, filter_time=0,
            candidates_count=0, results_count=0
        )
        
        try:
            # Step 1: Generate query embeddings
            logger.debug(f"🔍 Processing query: {query[:100]}...")
            embedding_start = time.time()
            
            # Check cache first
            cache_key = self._get_cache_key(query, filters, config)
            if cache_key in self.cache:
                metrics.cache_hits += 1
                cached_result = self.cache[cache_key]
                logger.debug("📦 Cache hit - returning cached results")
                return cached_result[0][:limit], cached_result[1]
            
            metrics.cache_misses += 1
            
            query_embeddings = self.embedder.encode_single(
                query,
                return_dense=config.use_dense,
                return_sparse=config.use_sparse
            )
            
            metrics.embedding_time = time.time() - embedding_start
            logger.debug(f"⏱️ Embedding generation: {metrics.embedding_time:.3f}s")
            
            # Step 2: Apply filters
            filter_start = time.time()
            filter_conditions = self.filters.build_filter_conditions(filters) if filters else None
            metrics.filter_time = time.time() - filter_start
            
            # Step 3: Multi-vector search
            search_start = time.time()
            candidates = self._multi_vector_search(
                query_embeddings, 
                config.candidate_limit,
                filter_conditions,
                config
            )
            metrics.search_time = time.time() - search_start
            metrics.candidates_count = len(candidates)
            
            logger.debug(f"🎯 Found {len(candidates)} candidates in {metrics.search_time:.3f}s")
            
            # Step 4: Fusion and scoring
            fusion_start = time.time()
            fused_results = self._fusion_scoring(candidates, config)
            metrics.fusion_time = time.time() - fusion_start
            
            # Step 5: Reranking (if enabled)
            rerank_start = time.time()
            if config.use_reranking and len(fused_results) > 1:
                # Use enhanced reranker with top-50 candidates, return configured output (default: 12)
                rerank_output = min(config.reranker_output, len(fused_results))
                fused_results, rerank_metrics = self._rerank_results(query, fused_results[:50], top_k=rerank_output)
                self._reranker_metrics.append(rerank_metrics)
            metrics.rerank_time = time.time() - rerank_start
            
            # Step 6: Final result processing
            final_results = self._process_final_results(
                fused_results[:limit],
                config.score_threshold
            )
            
            metrics.results_count = len(final_results)
            metrics.total_time = time.time() - start_time
            
            # Cache results if within limits
            if len(self.cache) < self.cache_max_size:
                self.cache[cache_key] = (final_results, metrics)
            
            # Log performance metrics
            self.metrics_history.append(metrics)
            logger.info(f"✅ Search completed: {len(final_results)} results in {metrics.total_time:.3f}s")
            
            return final_results, metrics
            
        except Exception as e:
            logger.error(f"❌ Search error: {e}")
            metrics.total_time = time.time() - start_time
            raise
    
    def _multi_vector_search(self,
                           query_embeddings: Dict[str, Any],
                           limit: int,
                           filter_conditions: Dict[str, Any],
                           config: SearchConfig) -> List[Dict[str, Any]]:
        """
        Perform parallel multi-vector search across different vector types
        
        Args:
            query_embeddings: Query vectors from BGE-M3
            limit: Number of candidates to retrieve
            filter_conditions: Filter conditions for search
            config: Search configuration
            
        Returns:
            List of candidate results from all vector searches
        """
        search_tasks = []
        
        if config.parallel_search:
            # Parallel search execution
            with ThreadPoolExecutor(max_workers=3) as executor:
                # Submit dense search
                if config.use_dense and 'dense' in query_embeddings:
                    # Convert numpy array to list if needed
                    dense_vec = query_embeddings['dense']
                    if hasattr(dense_vec, 'tolist'):
                        dense_vec = dense_vec.tolist()
                    search_tasks.append(
                        executor.submit(
                            self._dense_search,
                            dense_vec,
                            limit,
                            filter_conditions
                        )
                    )
                
                # Submit sparse search
                if config.use_sparse and 'sparse' in query_embeddings:
                    search_tasks.append(
                        executor.submit(
                            self._sparse_search,
                            query_embeddings['sparse'],
                            limit,
                            filter_conditions
                        )
                    )
                
                # Submit ColBERT search
                if config.use_colbert and 'colbert' in query_embeddings:
                    search_tasks.append(
                        executor.submit(
                            self._colbert_search,
                            query_embeddings['colbert'],
                            limit,
                            filter_conditions
                        )
                    )
                
                # Collect results with proper timeout handling
                all_candidates = []
                try:
                    for future in as_completed(search_tasks, timeout=config.search_timeout):
                        try:
                            candidates = future.result(timeout=0.01)  # Small timeout to avoid blocking
                            if candidates:  # Only add non-empty results
                                all_candidates.extend(candidates)
                        except Exception as e:
                            logger.debug(f"Vector search task failed or timed out: {e}")
                except TimeoutError:
                    logger.debug(f"Some search tasks timed out after {config.search_timeout}s")
                    # Collect any completed results
                    for future in search_tasks:
                        if future.done():
                            try:
                                candidates = future.result(timeout=0)
                                if candidates:
                                    all_candidates.extend(candidates)
                            except Exception:
                                pass
        
        else:
            # Sequential search execution
            all_candidates = []
            
            if config.use_dense and 'dense' in query_embeddings:
                # Convert numpy array to list if needed
                dense_vec = query_embeddings['dense']
                if hasattr(dense_vec, 'tolist'):
                    dense_vec = dense_vec.tolist()
                candidates = self._dense_search(
                    dense_vec, limit, filter_conditions
                )
                all_candidates.extend(candidates)
            
            if config.use_sparse and 'sparse' in query_embeddings:
                candidates = self._sparse_search(
                    query_embeddings['sparse'], limit, filter_conditions
                )
                all_candidates.extend(candidates)
            
            if config.use_colbert and 'colbert' in query_embeddings:
                candidates = self._colbert_search(
                    query_embeddings['colbert'], limit, filter_conditions
                )
                all_candidates.extend(candidates)
        
        return all_candidates
    
    def _dense_search(self, 
                     dense_vector: List[float], 
                     limit: int,
                     filter_conditions: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Perform dense vector search"""
        try:
            # For dense-only search, pass None for sparse vector
            results = self.qdrant.search_similar(
                dense_vector=dense_vector,
                sparse_vector=None,
                limit=limit,
                filter_conditions=filter_conditions,
                score_threshold=self.config.score_threshold * 0.5  # Lower threshold for candidates
            )
            
            # Add search type metadata
            for result in results:
                result['search_type'] = 'dense'
                result['dense_score'] = result['score']
            
            logger.debug(f"🔎 Dense search: {len(results)} results")
            return results
            
        except Exception as e:
            logger.warning(f"⚠️ Dense search failed: {e}")
            return []
    
    def _sparse_search(self,
                      sparse_vector: Dict[str, List],
                      limit: int,
                      filter_conditions: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Perform sparse vector search"""
        try:
            # For sparse-only search, pass None for dense vector
            results = self.qdrant.search_similar(
                dense_vector=None,
                sparse_vector=sparse_vector,
                limit=limit,
                filter_conditions=filter_conditions,
                score_threshold=self.config.score_threshold * 0.3  # Lower threshold for candidates
            )
            
            # Add search type metadata
            for result in results:
                result['search_type'] = 'sparse'
                result['sparse_score'] = result['score']
            
            logger.debug(f"🔍 Sparse search: {len(results)} results")
            return results
            
        except Exception as e:
            logger.warning(f"⚠️ Sparse search failed: {e}")
            return []
    
    def _colbert_search(self,
                       colbert_vectors: List[List[float]],
                       limit: int,
                       filter_conditions: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Perform ColBERT multi-vector search"""
        try:
            # For ColBERT, we use the BGE-M3 approach in QdrantManager
            # This is a placeholder - actual implementation depends on Qdrant's multi-vector support
            query_embeddings = {'colbert': colbert_vectors}
            
            results = self.qdrant.search_with_bge_m3(
                bge_embeddings=query_embeddings,
                limit=limit,
                filter_conditions=filter_conditions,
                use_colbert=True,
                colbert_weight=1.0  # Pure ColBERT search
            )
            
            # Add search type metadata
            for result in results:
                result['search_type'] = 'colbert'
                result['colbert_score'] = result['score']
            
            logger.debug(f"🎯 ColBERT search: {len(results)} results")
            return results
            
        except Exception as e:
            logger.warning(f"⚠️ ColBERT search failed: {e}")
            return []
    
    def _fusion_scoring(self,
                       candidates: List[Dict[str, Any]],
                       config: SearchConfig) -> List[Dict[str, Any]]:
        """
        Apply fusion algorithm to combine multi-vector search results
        
        Args:
            candidates: Results from different vector searches
            config: Search configuration with fusion mode and weights
            
        Returns:
            List of fused and scored results
        """
        if not candidates:
            return []
        
        if config.fusion_mode == "weighted":
            return self._weighted_fusion(candidates, config)
        elif config.fusion_mode == "rrf":
            return self._rrf_fusion(candidates, config)
        elif config.fusion_mode == "cross_encoder":
            return self._cross_encoder_fusion(candidates, config)
        else:
            logger.warning(f"Unknown fusion mode: {config.fusion_mode}, using weighted")
            return self._weighted_fusion(candidates, config)
    
    def _weighted_fusion(self,
                        candidates: List[Dict[str, Any]],
                        config: SearchConfig) -> List[Dict[str, Any]]:
        """Weighted score fusion algorithm"""
        # Group by document ID
        doc_scores = {}
        
        for candidate in candidates:
            doc_id = candidate.get('arxiv_id', candidate.get('id', 'unknown'))
            search_type = candidate.get('search_type', 'unknown')
            
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {
                    'candidate': candidate,
                    'dense_score': 0.0,
                    'sparse_score': 0.0,
                    'colbert_score': 0.0,
                    'total_score': 0.0
                }
            
            doc = doc_scores[doc_id]
            
            # Apply weights based on search type
            if search_type == 'dense':
                doc['dense_score'] = candidate['score']
                doc['total_score'] += candidate['score'] * config.dense_weight
            elif search_type == 'sparse':
                doc['sparse_score'] = candidate['score']
                doc['total_score'] += candidate['score'] * config.sparse_weight
            elif search_type == 'colbert':
                doc['colbert_score'] = candidate['score']
                doc['total_score'] += candidate['score'] * config.colbert_weight
        
        # Sort by total score and prepare results
        sorted_docs = sorted(doc_scores.values(), key=lambda x: x['total_score'], reverse=True)
        
        results = []
        for doc in sorted_docs:
            candidate = doc['candidate'].copy()
            candidate['final_score'] = doc['total_score']
            candidate['dense_score'] = doc['dense_score']
            candidate['sparse_score'] = doc['sparse_score'] 
            candidate['colbert_score'] = doc['colbert_score']
            candidate['fusion_mode'] = 'weighted'
            results.append(candidate)
        
        return results
    
    def _rrf_fusion(self,
                   candidates: List[Dict[str, Any]],
                   config: SearchConfig,
                   k: int = 60) -> List[Dict[str, Any]]:
        """Reciprocal Rank Fusion algorithm"""
        # Group candidates by search type
        search_results = {}
        for candidate in candidates:
            search_type = candidate.get('search_type', 'unknown')
            if search_type not in search_results:
                search_results[search_type] = []
            search_results[search_type].append(candidate)
        
        # Sort each search type by score
        for search_type in search_results:
            search_results[search_type].sort(key=lambda x: x['score'], reverse=True)
        
        # Calculate RRF scores
        doc_scores = {}
        for search_type, results in search_results.items():
            for rank, candidate in enumerate(results, 1):
                doc_id = candidate['arxiv_id']
                rrf_score = 1 / (k + rank)
                
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = {
                        'candidate': candidate,
                        'rrf_score': 0.0,
                        'ranks': {}
                    }
                
                doc_scores[doc_id]['rrf_score'] += rrf_score
                doc_scores[doc_id]['ranks'][f'{search_type}_rank'] = rank
                doc_scores[doc_id]['ranks'][f'{search_type}_score'] = candidate['score']
        
        # Sort by RRF score
        sorted_docs = sorted(doc_scores.values(), key=lambda x: x['rrf_score'], reverse=True)
        
        results = []
        for doc in sorted_docs:
            candidate = doc['candidate'].copy()
            candidate['final_score'] = doc['rrf_score']
            candidate['fusion_mode'] = 'rrf'
            candidate.update(doc['ranks'])
            results.append(candidate)
        
        return results
    
    def _cross_encoder_fusion(self,
                             candidates: List[Dict[str, Any]],
                             config: SearchConfig) -> List[Dict[str, Any]]:
        """Cross-encoder based fusion (placeholder - requires implementation)"""
        # This would require a separate cross-encoder model
        # For now, fall back to weighted fusion
        logger.warning("Cross-encoder fusion not implemented, using weighted fusion")
        return self._weighted_fusion(candidates, config)
    
    def _rerank_results(self,
                       query: str,
                       candidates: List[Dict[str, Any]],
                       top_k: int = 20) -> Tuple[List[Dict[str, Any]], Any]:
        """Rerank top candidates using enhanced BGE reranker model"""
        try:
            if self._reranker is None:
                self._load_reranker()
            
            if self._reranker is None:
                logger.warning("Reranker not available, skipping reranking")
                # Return dummy metrics for consistency
                from reranker import RerankingMetrics
                dummy_metrics = RerankingMetrics(input_count=len(candidates), output_count=len(candidates))
                return candidates[:top_k], dummy_metrics
            
            # Use enhanced reranker - it returns (results, metrics)
            reranked_results, rerank_metrics = self._reranker.rerank_results(
                query=query,
                documents=candidates,
                top_k=top_k,
                max_input_docs=50,  # Limit input to 50
                include_confidence=True
            )
            
            # Update final scores for consistency with hybrid search expectations
            for result in reranked_results:
                # Keep the rerank score as the final score
                result['final_score'] = result['rerank_score']
            
            logger.debug(f"🔄 Enhanced reranking: {len(candidates)} → {len(reranked_results)} in {rerank_metrics.total_time:.3f}s")
            logger.debug(f"📊 Rerank throughput: {rerank_metrics.throughput:.1f} docs/sec")
            
            return reranked_results, rerank_metrics
            
        except Exception as e:
            logger.warning(f"⚠️ Enhanced reranking failed: {e}")
            # Return dummy metrics for consistency
            from reranker import RerankingMetrics
            dummy_metrics = RerankingMetrics(input_count=len(candidates), output_count=len(candidates))
            return candidates[:top_k], dummy_metrics
    
    def _load_reranker(self):
        """Lazy load enhanced BGE reranker model"""
        try:
            from reranker import Reranker
            self._reranker = Reranker(enable_slo_monitoring=True)
            logger.info("✅ Enhanced BGE reranker model loaded with SLO monitoring")
        except Exception as e:
            logger.warning(f"⚠️ Could not load enhanced reranker: {e}")
            self._reranker = None
    
    def _process_final_results(self,
                              candidates: List[Dict[str, Any]],
                              score_threshold: float) -> List[SearchResult]:
        """Convert candidates to structured SearchResult objects"""
        results = []
        
        for candidate in candidates:
            final_score = candidate.get('final_score', 0)
            
            # Apply score threshold
            if final_score < score_threshold:
                continue
                
            # Create SearchResult object
            result = SearchResult(
                arxiv_id=candidate['arxiv_id'],
                title=candidate['title'],
                abstract=candidate['abstract'],
                authors=candidate['authors'],
                categories=candidate['categories'],
                published_date=candidate.get('published_date', ''),
                pdf_url=candidate.get('pdf_url', ''),
                abs_url=candidate.get('abs_url', ''),
                final_score=candidate['final_score'],
                dense_score=candidate.get('dense_score', 0.0),
                sparse_score=candidate.get('sparse_score', 0.0),
                colbert_score=candidate.get('colbert_score', 0.0),
                rerank_score=candidate.get('rerank_score', 0.0),
                is_chunked=candidate.get('is_chunked', False),
                chunk_index=candidate.get('chunk_index'),
                chunk_text=candidate.get('chunk_text'),
                embedding_model=candidate.get('embedding_model', 'bge-m3'),
                search_metadata={
                    'fusion_mode': candidate.get('fusion_mode', 'unknown'),
                    'search_types': candidate.get('search_type', 'unknown'),
                    'timestamp': datetime.now().isoformat()
                }
            )
            
            results.append(result)
        
        return results
    
    def _get_cache_key(self,
                      query: str,
                      filters: Optional[Dict[str, Any]],
                      config: SearchConfig) -> str:
        """Generate cache key for query"""
        import hashlib
        
        cache_data = {
            'query': query,
            'filters': filters or {},
            'config': {
                'fusion_mode': config.fusion_mode,
                'dense_weight': config.dense_weight,
                'sparse_weight': config.sparse_weight,
                'colbert_weight': config.colbert_weight,
                'use_dense': config.use_dense,
                'use_sparse': config.use_sparse,
                'use_colbert': config.use_colbert
            }
        }
        
        cache_str = json.dumps(cache_data, sort_keys=True)
        return hashlib.md5(cache_str.encode()).hexdigest()
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get comprehensive performance statistics including reranker metrics"""
        if not self.metrics_history:
            return {'message': 'No search metrics available'}
        
        recent_metrics = self.metrics_history[-100:]  # Last 100 searches
        
        base_stats = {
            'total_searches': len(self.metrics_history),
            'recent_searches': len(recent_metrics),
            'avg_total_time': np.mean([m.total_time for m in recent_metrics]),
            'avg_embedding_time': np.mean([m.embedding_time for m in recent_metrics]),
            'avg_search_time': np.mean([m.search_time for m in recent_metrics]),
            'avg_fusion_time': np.mean([m.fusion_time for m in recent_metrics]),
            'avg_rerank_time': np.mean([m.rerank_time for m in recent_metrics]),
            'avg_candidates': np.mean([m.candidates_count for m in recent_metrics]),
            'avg_results': np.mean([m.results_count for m in recent_metrics]),
            'cache_hit_rate': (
                sum(m.cache_hits for m in recent_metrics) / 
                max(1, sum(m.cache_hits + m.cache_misses for m in recent_metrics))
            ),
            'cache_size': len(self.cache),
            'p95_total_time': np.percentile([m.total_time for m in recent_metrics], 95),
            'p99_total_time': np.percentile([m.total_time for m in recent_metrics], 99)
        }
        
        # Add enhanced reranker statistics
        if self._reranker_metrics:
            recent_rerank_metrics = self._reranker_metrics[-50:]  # Last 50 reranking operations
            base_stats['reranker_stats'] = {
                'total_rerank_operations': len(self._reranker_metrics),
                'recent_rerank_operations': len(recent_rerank_metrics),
                'avg_rerank_throughput': np.mean([m.throughput for m in recent_rerank_metrics]),
                'avg_rerank_batch_size': np.mean([m.batch_size for m in recent_rerank_metrics]),
                'avg_confidence_scores': np.mean([np.mean(m.confidence_scores) for m in recent_rerank_metrics if m.confidence_scores]),
                'rerank_p95_time': np.percentile([m.total_time for m in recent_rerank_metrics], 95),
                'slo_compliance': None  # Will be filled if reranker has SLO metrics
            }
            
            # Get SLO compliance if available
            if self._reranker and hasattr(self._reranker, 'slo_metrics') and self._reranker.slo_metrics:
                base_stats['reranker_stats']['slo_compliance'] = self._reranker.slo_metrics.get_slo_compliance()
        
        return base_stats
    
    def clear_cache(self):
        """Clear search cache"""
        self.cache.clear()
        logger.info("🗑️ Search cache cleared")
    
    def get_reranker_performance_report(self) -> Dict[str, Any]:
        """Get detailed reranker performance report"""
        if not self._reranker or not hasattr(self._reranker, 'get_performance_report'):
            return {'message': 'Enhanced reranker not available'}
        
        try:
            return self._reranker.get_performance_report()
        except Exception as e:
            logger.warning(f"Failed to get reranker performance report: {e}")
            return {'error': str(e)}
    
    def optimize_performance(self) -> Dict[str, Any]:
        """Analyze performance and suggest optimizations"""
        stats = self.get_performance_stats()
        
        recommendations = []
        
        # Check latency
        avg_time = stats.get('avg_total_time', 0)
        if avg_time > 0.2:  # 200ms threshold
            recommendations.append(f"Average search time ({avg_time:.3f}s) exceeds 200ms target")
            
            if stats.get('avg_embedding_time', 0) > 0.05:
                recommendations.append("Consider batch embedding optimization")
            
            if stats.get('avg_search_time', 0) > 0.1:
                recommendations.append("Consider reducing candidate_limit or disabling ColBERT")
        
        # Check cache performance
        hit_rate = stats.get('cache_hit_rate', 0)
        if hit_rate < 0.3:
            recommendations.append(f"Low cache hit rate ({hit_rate:.2%}) - consider increasing cache size")
        
        # Check result quality
        avg_results = stats.get('avg_results', 0)
        if avg_results < 5:
            recommendations.append("Low average results count - consider lowering score_threshold")
        
        return {
            'current_performance': stats,
            'recommendations': recommendations,
            'target_metrics': {
                'search_latency_p95': '< 200ms',
                'cache_hit_rate': '> 30%',
                'avg_results': '> 5'
            }
        }


# Factory functions
def create_hybrid_search(collection_name: str = None, 
                        device: str = 'auto',
                        config: SearchConfig = None) -> AdvancedHybridSearch:
    """
    Create a ready-to-use hybrid search instance
    
    Args:
        collection_name: Qdrant collection name
        device: Device for BGE-M3 embedder
        config: Optional search configuration
        
    Returns:
        Configured AdvancedHybridSearch instance
    """
    # Initialize components
    qdrant = QdrantManager(collection_name=collection_name)
    embedder = create_embedder(device=device)
    
    # Import here to avoid circular dependency
    from search_filters import SearchFilters
    filters = SearchFilters()
    
    return AdvancedHybridSearch(
        qdrant_manager=qdrant,
        embedder=embedder,
        search_filters=filters,
        config=config or SearchConfig()
    )


# Test function
def test_hybrid_search():
    """Test the hybrid search system"""
    print("🧪 Testing Advanced Hybrid Search")
    
    try:
        # Create search instance
        search = create_hybrid_search()
        
        # Test query
        query = "attention mechanisms in transformer neural networks"
        filters = {
            "categories": ["cs.LG", "cs.AI"],
            "published_after": "2023-01-01"
        }
        
        print(f"🔍 Searching for: {query}")
        print(f"📝 Filters: {filters}")
        
        # Perform search
        results, metrics = search.search(
            query=query,
            limit=10,
            filters=filters
        )
        
        print(f"\n✅ Search Results:")
        print(f"   📊 Found {len(results)} papers")
        print(f"   ⏱️ Total time: {metrics.total_time:.3f}s")
        print(f"   🎯 Candidates: {metrics.candidates_count}")
        
        # Show top results
        for i, result in enumerate(results[:3], 1):
            print(f"\n{i}. {result.title}")
            print(f"   Score: {result.final_score:.3f} (D:{result.dense_score:.3f}, S:{result.sparse_score:.3f})")
            print(f"   Authors: {', '.join(result.authors[:3])}")
            print(f"   Categories: {result.categories}")
        
        # Performance stats
        print(f"\n📈 Performance Stats:")
        stats = search.get_performance_stats()
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"   {key}: {value:.3f}")
            else:
                print(f"   {key}: {value}")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False


# Create alias for backward compatibility
HybridSearcher = AdvancedHybridSearch

if __name__ == "__main__":
    test_hybrid_search()