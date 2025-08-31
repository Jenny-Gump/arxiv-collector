#!/usr/bin/env python3
"""
Fix for hybrid search using Qdrant's FusionQuery approach
This should be integrated into qdrant_manager.py
"""

from typing import List, Dict, Any, Optional
from qdrant_client.models import FusionQuery, Fusion, Prefetch, Filter
import logging

logger = logging.getLogger(__name__)

def hybrid_fusion_search(self,
                         dense_vector: List[float] = None,
                         sparse_vector: Dict[str, List] = None, 
                         limit: int = 10,
                         score_threshold: float = 0.0,
                         filter_conditions: Dict[str, Any] = None) -> List[Dict[str, Any]]:
    """
    Perform hybrid search using Qdrant's FusionQuery with RRF
    
    This method should replace the current search_similar implementation
    for better hybrid search performance.
    
    Args:
        dense_vector: Dense embedding vector (1024 dims for BGE-M3)
        sparse_vector: Sparse vector dict with 'indices' and 'values'
        limit: Maximum number of results
        score_threshold: Minimum similarity score
        filter_conditions: Optional filter conditions
        
    Returns:
        List of search results with metadata
    """
    try:
        # Build filter if needed
        query_filter = None
        if filter_conditions:
            # ... (keep existing filter building logic)
            pass
        
        # Prepare prefetch queries
        prefetch_queries = []
        
        # Add dense vector search if provided
        if dense_vector is not None:
            # Convert numpy array to list if needed
            if hasattr(dense_vector, 'tolist'):
                dense_vector = dense_vector.tolist()
                
            prefetch_queries.append(
                Prefetch(
                    query=dense_vector,
                    using="dense",
                    limit=limit * 3,  # Get more candidates for fusion
                    filter=query_filter,
                    score_threshold=score_threshold if score_threshold > 0 else None
                )
            )
            
        # Add sparse vector search if provided
        if sparse_vector is not None:
            # Ensure it's in the right format
            if 'indices' in sparse_vector and 'values' in sparse_vector:
                prefetch_queries.append(
                    Prefetch(
                        query=sparse_vector,
                        using="sparse",
                        limit=limit * 3,  # Get more candidates for fusion
                        filter=query_filter
                    )
                )
        
        # If no vectors provided, return empty
        if not prefetch_queries:
            logger.error("No query vectors provided for hybrid search")
            return []
            
        # Perform fusion search using RRF (Reciprocal Rank Fusion)
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=FusionQuery(fusion=Fusion.RRF),
            prefetch=prefetch_queries,
            limit=limit,
            with_payload=True,
            with_vectors=False
        )
        
        # Format results
        results = []
        for point in search_result.points:
            result = {
                'id': str(point.id),
                'score': point.score if hasattr(point, 'score') else 1.0,
                **point.payload  # Include all payload fields
            }
            results.append(result)
            
        logger.info(f"Hybrid fusion search found {len(results)} results")
        return results
        
    except Exception as e:
        logger.error(f"Error in hybrid fusion search: {e}")
        import traceback
        traceback.print_exc()
        
        # Fallback to dense-only search if fusion fails
        if dense_vector is not None:
            logger.warning("Falling back to dense-only search")
            try:
                search_result = self.client.query_points(
                    collection_name=self.collection_name,
                    query=dense_vector if isinstance(dense_vector, list) else dense_vector.tolist(),
                    using="dense",
                    limit=limit,
                    with_payload=True,
                    with_vectors=False
                )
                
                results = []
                for point in search_result.points:
                    result = {
                        'id': str(point.id),
                        'score': point.score if hasattr(point, 'score') else 1.0,
                        **point.payload
                    }
                    results.append(result)
                    
                logger.info(f"Fallback dense search found {len(results)} results")
                return results
                
            except Exception as e2:
                logger.error(f"Fallback search also failed: {e2}")
                return []
        
        return []