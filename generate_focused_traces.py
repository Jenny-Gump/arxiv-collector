#!/usr/bin/env python3
"""
Generate search traces targeting our enriched chunks
Uses queries that should match our test papers
"""

import json
import time
import logging
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.models import SparseVector, NamedSparseVector
from FlagEmbedding import BGEM3FlagModel
import config
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FocusedTraceGenerator:
    def __init__(self):
        self.client = QdrantClient(
            url=config.QDRANT_URL,
            api_key=config.QDRANT_API_KEY
        )
        
        logger.info("Initializing BGE-M3 model...")
        self.model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
        
        # Load our test chunks to get relevant queries
        with open("/Users/skynet/Desktop/llm_contextualization_results.json", 'r') as f:
            self.enriched_chunks = json.load(f)
    
    def encode_query(self, query: str) -> tuple:
        """Encode query into dense and sparse vectors"""
        embeddings = self.model.encode(
            [query],
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False
        )
        
        dense_vector = embeddings['dense_vecs'][0]
        sparse_dict = embeddings['lexical_weights'][0]
        
        sparse_vector = {
            "indices": [int(idx) for idx in sparse_dict.keys()],
            "values": [float(val) for val in sparse_dict.values()]
        }
        
        return dense_vector, sparse_vector
    
    def rrf_fusion(self, dense_results: List, sparse_results: List, k: int = 60) -> List[Dict]:
        """RRF fusion of dense and sparse results"""
        fusion_scores = {}
        
        # Process dense results
        for rank, result in enumerate(dense_results):
            doc_id = result.id
            rrf_score = 1.0 / (k + rank + 1)
            fusion_scores[doc_id] = fusion_scores.get(doc_id, 0) + rrf_score
        
        # Process sparse results
        for rank, result in enumerate(sparse_results):
            doc_id = result.id
            rrf_score = 1.0 / (k + rank + 1)
            fusion_scores[doc_id] = fusion_scores.get(doc_id, 0) + rrf_score
        
        # Sort by RRF score
        sorted_results = sorted(fusion_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Get full data for top results
        top_ids = [doc_id for doc_id, _ in sorted_results[:10]]
        
        if top_ids:
            retrieved = self.client.retrieve(
                collection_name=config.QDRANT_COLLECTION_NAME,
                ids=top_ids,
                with_payload=True
            )
            
            results_with_scores = []
            for point in retrieved:
                rrf_score = fusion_scores.get(point.id, 0)
                results_with_scores.append({
                    'id': point.id,
                    'score': rrf_score,
                    'payload': point.payload
                })
            
            results_with_scores.sort(key=lambda x: x['score'], reverse=True)
            return results_with_scores
        
        return []
    
    def generate_trace(self, query: str) -> Dict[str, Any]:
        """Generate one search trace"""
        logger.info(f"Generating trace for: '{query}'")
        
        # Encode query
        start_encode = time.time()
        dense_vector, sparse_vector = self.encode_query(query)
        encode_ms = (time.time() - start_encode) * 1000
        
        # Dense search
        start_dense = time.time()
        dense_results = self.client.search(
            collection_name=config.QDRANT_COLLECTION_NAME,
            query_vector=("dense", dense_vector.tolist()),
            limit=20  # Increase limit to find our chunks
        )
        dense_ms = (time.time() - start_dense) * 1000
        
        # Sparse search
        start_sparse = time.time()
        if sparse_vector['indices']:
            sparse_vec = SparseVector(
                indices=sparse_vector['indices'],
                values=sparse_vector['values']
            )
            sparse_results = self.client.search(
                collection_name=config.QDRANT_COLLECTION_NAME,
                query_vector=NamedSparseVector(name="sparse", vector=sparse_vec),
                limit=20  # Increase limit
            )
        else:
            sparse_results = []
        sparse_ms = (time.time() - start_sparse) * 1000
        
        # RRF fusion
        start_fusion = time.time()
        hybrid_results = self.rrf_fusion(dense_results, sparse_results)
        fusion_ms = (time.time() - start_fusion) * 1000
        
        # Count enriched chunks in top-10
        enriched_count = sum(
            1 for r in hybrid_results[:10]
            if r['payload'].get('section_context_added') == True
        )
        
        # Build trace
        trace = {
            "query": query,
            "dense_topK": [
                {
                    "id": r.id,
                    "score": r.score,
                    "has_context": r.payload.get('section_context_added', False),
                    "arxiv_id": r.payload.get('arxiv_id', 'unknown')[:10]
                } for r in dense_results[:5]
            ],
            "sparse_topK": [
                {
                    "id": r.id,
                    "score": r.score,
                    "has_context": r.payload.get('section_context_added', False),
                    "arxiv_id": r.payload.get('arxiv_id', 'unknown')[:10]
                } for r in sparse_results[:5]
            ] if sparse_results else [],
            "fusion": {
                "method": "RRF",
                "k_parameter": 60
            },
            "hybrid_topK": [
                {
                    "id": r['id'],
                    "rrf_score": r['score'],
                    "section_path": r['payload'].get('section_path', []),
                    "expansion_ratio": r['payload'].get('expansion_ratio', 1.0),
                    "section_context_added": r['payload'].get('section_context_added', False),
                    "sparse_uses_enriched_text": r['payload'].get('sparse_uses_enriched_text', False),
                    "arxiv_id": r['payload'].get('arxiv_id', 'unknown')[:10]
                } for r in hybrid_results[:5]
            ],
            "metrics": {
                "encode_ms": round(encode_ms, 2),
                "dense_search_ms": round(dense_ms, 2),
                "sparse_search_ms": round(sparse_ms, 2),
                "fusion_ms": round(fusion_ms, 2),
                "total_search_ms": round(dense_ms + sparse_ms + fusion_ms, 2)
            },
            "enriched_chunks": enriched_count,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        return trace
    
    def run(self):
        """Generate traces with focused queries"""
        # Create queries based on our test papers
        queries = [
            "data attribution proofs verification",  # Should match paper 2508.10866
            "reinforcement learning language models sequential decision",  # Should match 2508.10839
            "computer vision plant disease detection CNN"  # Should match 2508.10817
        ]
        
        all_traces = []
        
        for i, query in enumerate(queries, 1):
            logger.info(f"\n📍 Trace {i}/3")
            trace = self.generate_trace(query)
            all_traces.append(trace)
            
            logger.info(f"✅ Enriched chunks in top-10: {trace['enriched_chunks']}")
            logger.info(f"⏱️ Total search time: {trace['metrics']['total_search_ms']:.2f} ms")
        
        # Save traces
        output_file = "/Users/skynet/Desktop/focused_search_traces.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_traces, f, indent=2, ensure_ascii=False)
        
        logger.info(f"\n💾 Traces saved: {output_file}")
        
        # Final stats
        total_enriched = sum(t['enriched_chunks'] for t in all_traces)
        avg_search_time = sum(t['metrics']['total_search_ms'] for t in all_traces) / len(all_traces)
        
        print(f"\n📊 FINAL STATISTICS:")
        print(f"Generated traces: {len(all_traces)}")
        print(f"Total enriched_chunks in top-10: {total_enriched}")
        print(f"Average search time: {avg_search_time:.2f} ms")
        
        # Check acceptance criteria
        if all(t['enriched_chunks'] > 0 for t in all_traces):
            print("✅ All traces have enriched_chunks > 0")
            print("\n🎉 MVP CRITERIA MET!")
        else:
            print("⚠️ Not all traces have enriched_chunks > 0")
        
        return all_traces

if __name__ == "__main__":
    generator = FocusedTraceGenerator()
    traces = generator.run()