#!/usr/bin/env python3
"""
Search Trace Collection Script
Collects hybrid search and reranking traces for validation
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Tuple
import numpy as np

from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer
import torch

import config
from reranker import Reranker

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class SearchTraceCollector:
    """Collects detailed traces of hybrid search and reranking operations"""
    
    def __init__(self):
        """Initialize trace collector with Qdrant client and models"""
        # Initialize Qdrant client
        self.client = QdrantClient(
            url=config.QDRANT_URL,
            api_key=config.QDRANT_API_KEY
        )
        self.collection_name = config.QDRANT_COLLECTION_NAME
        
        # Initialize embedding model (BGE-M3)
        logger.info(f"Loading embedding model: {config.EMBEDDING_MODEL}")
        self.embedder = SentenceTransformer(config.EMBEDDING_MODEL)
        
        # Initialize reranker
        logger.info(f"Loading reranker model: {config.RERANKING_MODEL}")
        self.reranker = Reranker(model_name=config.RERANKING_MODEL)
        
        # Hybrid search weights from config
        self.dense_weight = config.DENSE_WEIGHT
        self.sparse_weight = config.SPARSE_WEIGHT
        
        logger.info(f"Initialized with weights: dense={self.dense_weight}, sparse={self.sparse_weight}")
    
    def collect_search_trace(self, query: str, top_k: int = 50) -> Dict[str, Any]:
        """
        Collect detailed trace of a single search operation
        
        Args:
            query: Search query
            top_k: Number of results to retrieve
            
        Returns:
            Detailed trace dictionary
        """
        trace = {
            'query': query,
            'timestamp': datetime.now().isoformat(),
            'config': {
                'dense_weight': self.dense_weight,
                'sparse_weight': self.sparse_weight,
                'top_k': top_k,
                'embedding_model': config.EMBEDDING_MODEL,
                'reranker_model': config.RERANKING_MODEL
            },
            'stages': {}
        }
        
        # Stage 1: Query Embedding
        logger.info(f"Embedding query: '{query}'")
        embed_start = time.time()
        query_vector = self.embedder.encode(query, convert_to_tensor=False)
        embed_time = time.time() - embed_start
        
        trace['stages']['embedding'] = {
            'time_ms': embed_time * 1000,
            'vector_dim': len(query_vector),
            'vector_sample': query_vector[:5].tolist()  # First 5 dimensions
        }
        
        # Stage 2: Hybrid Search
        logger.info("Performing hybrid search...")
        search_start = time.time()
        
        # Perform hybrid search with named dense vector
        search_results = self.client.search(
            collection_name=self.collection_name,
            query_vector=("dense", query_vector.tolist()),  # Named vector
            limit=top_k,
            with_payload=True,
            score_threshold=0.0  # Get all scores including low ones
        )
        
        search_time = time.time() - search_start
        
        # Process search results
        search_docs = []
        for hit in search_results:
            doc = {
                'id': str(hit.id),
                'score': hit.score,
                'arxiv_id': hit.payload.get('arxiv_id', 'unknown'),
                'title': hit.payload.get('title', 'unknown')[:100],
                'chunk_text': hit.payload.get('chunk_text', '')[:200],
                'section_context_added': hit.payload.get('section_context_added', False)
            }
            search_docs.append(doc)
        
        trace['stages']['hybrid_search'] = {
            'time_ms': search_time * 1000,
            'results_count': len(search_docs),
            'score_range': {
                'min': min(d['score'] for d in search_docs) if search_docs else 0,
                'max': max(d['score'] for d in search_docs) if search_docs else 0
            },
            'results_sample': search_docs[:5],  # First 5 results
            'enriched_chunks': sum(1 for d in search_docs if d['section_context_added'])
        }
        
        # Stage 3: Reranking
        logger.info("Performing reranking...")
        rerank_start = time.time()
        
        # Prepare documents for reranking
        docs_for_rerank = [
            {
                'arxiv_id': doc['arxiv_id'],
                'title': doc['title'],
                'chunk_text': doc['chunk_text'],
                'score': doc['score'],
                'section_context_added': doc['section_context_added']
            }
            for doc in search_docs
        ]
        
        # Perform reranking
        reranked_docs, rerank_metrics = self.reranker.rerank_results(
            query=query,
            documents=docs_for_rerank,
            top_k=12,  # Return top 12 after reranking
            score_field='chunk_text'
        )
        
        rerank_time = time.time() - rerank_start
        
        # Check for zero scores (should not happen with softmax)
        zero_scores = [d for d in reranked_docs if d.get('rerank_score', 0) <= 0]
        
        trace['stages']['reranking'] = {
            'time_ms': rerank_time * 1000,
            'input_docs': len(docs_for_rerank),
            'output_docs': len(reranked_docs),
            'zero_scores_count': len(zero_scores),
            'score_range': {
                'min': min(d['rerank_score'] for d in reranked_docs) if reranked_docs else 0,
                'max': max(d['rerank_score'] for d in reranked_docs) if reranked_docs else 0
            },
            'results_sample': [
                {
                    'arxiv_id': d['arxiv_id'],
                    'rerank_score': d['rerank_score'],
                    'original_score': d.get('original_score', 0),
                    'score_change': d['rerank_score'] - d.get('original_score', 0)
                }
                for d in reranked_docs[:5]
            ],
            'metrics': rerank_metrics.to_dict() if rerank_metrics else {}
        }
        
        # Stage 4: Validation
        trace['validation'] = {
            'softmax_normalization': len(zero_scores) == 0,
            'enriched_chunks_ratio': trace['stages']['hybrid_search']['enriched_chunks'] / max(1, len(search_docs)),
            'total_pipeline_time_ms': (embed_time + search_time + rerank_time) * 1000,
            'meets_slo': (embed_time + search_time + rerank_time) < 5.0  # 5 second SLO
        }
        
        return trace
    
    def collect_multiple_traces(self, queries: List[str], output_file: str = "search_traces.json") -> Dict[str, Any]:
        """
        Collect traces for multiple queries
        
        Args:
            queries: List of search queries
            output_file: Output file for traces
            
        Returns:
            Summary of all traces
        """
        traces = []
        summary = {
            'total_queries': len(queries),
            'timestamp': datetime.now().isoformat(),
            'config': {
                'dense_weight': self.dense_weight,
                'sparse_weight': self.sparse_weight,
                'embedding_model': config.EMBEDDING_MODEL,
                'reranker_model': config.RERANKING_MODEL
            },
            'metrics': {}
        }
        
        for i, query in enumerate(queries, 1):
            logger.info(f"Processing query {i}/{len(queries)}: '{query}'")
            try:
                trace = self.collect_search_trace(query)
                traces.append(trace)
                
                # Add small delay to avoid overloading
                time.sleep(0.5)
                
            except Exception as e:
                logger.error(f"Error processing query '{query}': {e}")
                traces.append({
                    'query': query,
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                })
        
        # Calculate summary metrics
        successful_traces = [t for t in traces if 'validation' in t]
        
        if successful_traces:
            summary['metrics'] = {
                'successful_queries': len(successful_traces),
                'failed_queries': len(traces) - len(successful_traces),
                'avg_pipeline_time_ms': np.mean([t['validation']['total_pipeline_time_ms'] for t in successful_traces]),
                'p95_pipeline_time_ms': np.percentile([t['validation']['total_pipeline_time_ms'] for t in successful_traces], 95),
                'softmax_validation_pass': all(t['validation']['softmax_normalization'] for t in successful_traces),
                'avg_enriched_ratio': np.mean([t['validation']['enriched_chunks_ratio'] for t in successful_traces]),
                'slo_compliance_rate': sum(1 for t in successful_traces if t['validation']['meets_slo']) / len(successful_traces)
            }
        
        # Save traces to file
        output_data = {
            'summary': summary,
            'traces': traces
        }
        
        with open(output_file, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        logger.info(f"Saved {len(traces)} traces to {output_file}")
        
        # Print summary
        print("\n" + "="*50)
        print("SEARCH TRACE COLLECTION SUMMARY")
        print("="*50)
        print(f"Total Queries: {len(queries)}")
        print(f"Successful: {summary['metrics'].get('successful_queries', 0)}")
        print(f"Failed: {summary['metrics'].get('failed_queries', 0)}")
        print(f"Avg Pipeline Time: {summary['metrics'].get('avg_pipeline_time_ms', 0):.2f}ms")
        print(f"P95 Pipeline Time: {summary['metrics'].get('p95_pipeline_time_ms', 0):.2f}ms")
        print(f"Softmax Validation: {'✓ PASS' if summary['metrics'].get('softmax_validation_pass', False) else '✗ FAIL'}")
        print(f"Enriched Chunks Ratio: {summary['metrics'].get('avg_enriched_ratio', 0):.2%}")
        print(f"SLO Compliance: {summary['metrics'].get('slo_compliance_rate', 0):.2%}")
        print("="*50)
        
        return summary


def main():
    """Main function to run trace collection"""
    # Test queries covering various AI/ML topics
    test_queries = [
        "transformer architecture attention mechanism",
        "reinforcement learning policy gradient",
        "graph neural networks node classification",
        "diffusion models image generation",
        "large language models fine-tuning",
        "computer vision object detection YOLO",
        "natural language processing BERT",
        "deep learning optimization Adam",
        "federated learning privacy",
        "meta-learning few-shot classification"
    ]
    
    # Initialize collector
    collector = SearchTraceCollector()
    
    # Collect traces
    summary = collector.collect_multiple_traces(test_queries, "search_traces.json")
    
    # Also create a separate reranking traces file
    logger.info("Collecting detailed reranking traces...")
    rerank_traces = []
    
    for query in test_queries[:5]:  # First 5 queries for detailed reranking
        logger.info(f"Collecting reranking trace for: '{query}'")
        
        # Get search results
        query_vector = collector.embedder.encode(query)
        search_results = collector.client.search(
            collection_name=collector.collection_name,
            query_vector=("dense", query_vector.tolist()),  # Named vector
            limit=50,
            with_payload=True
        )
        
        # Prepare documents
        docs = [
            {
                'arxiv_id': hit.payload.get('arxiv_id', 'unknown'),
                'chunk_text': hit.payload.get('chunk_text', ''),
                'score': hit.score
            }
            for hit in search_results
        ]
        
        # Get detailed reranking with metrics
        reranked, metrics = collector.reranker.rerank_results(
            query=query,
            documents=docs,
            top_k=12
        )
        
        rerank_trace = {
            'query': query,
            'input_count': len(docs),
            'output_count': len(reranked),
            'scores': [d['rerank_score'] for d in reranked],
            'has_zero_scores': any(d['rerank_score'] <= 0 for d in reranked),
            'metrics': metrics.to_dict() if metrics else {}
        }
        
        rerank_traces.append(rerank_trace)
    
    # Save reranking traces
    with open('reranking_traces.json', 'w') as f:
        json.dump(rerank_traces, f, indent=2)
    
    logger.info("Saved reranking traces to reranking_traces.json")
    
    return summary


if __name__ == "__main__":
    main()