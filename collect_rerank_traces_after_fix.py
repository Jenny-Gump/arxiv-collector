#!/usr/bin/env python3
"""
Сбор 10 трасс гибридного поиска с реранкингом после фикса нормализации
Подтверждение отсутствия нулевых скоров и стабильной softmax нормализации
"""

import json
import time
from datetime import datetime
from qdrant_manager import QdrantManager
from bge_m3_embedder import create_embedder
from reranker import Reranker

def collect_rerank_traces():
    """Collect 10 search traces with fixed reranking normalization"""
    
    print("🔍 Сбор трасс гибрид→реранк после фикса нормализации")
    print("="*60)
    
    # Initialize components
    qdrant = QdrantManager(collection_name="arxiv_bge_m3_test")
    embedder = create_embedder()
    reranker = Reranker()
    
    # Test queries
    test_queries = [
        "attention mechanisms in transformer neural networks",
        "convolutional neural networks for image recognition",
        "graph neural networks and geometric deep learning",
        "reinforcement learning with policy gradients",
        "generative adversarial networks training stability",
        "variational autoencoders for representation learning",
        "meta-learning and few-shot learning approaches",
        "contrastive learning for self-supervised vision",
        "neural architecture search and automl",
        "federated learning for privacy-preserving ML"
    ]
    
    traces = []
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n📊 Трасса {i}/10: {query[:50]}...")
        
        trace = {
            "trace_id": f"trace_{i:02d}",
            "query": query,
            "timestamp": datetime.now().isoformat()
        }
        
        try:
            # Step 1: Encode query
            t_start = time.time()
            query_embedding = embedder.encode_batch(
                [query],
                return_dense=True,
                return_sparse=True
            )
            t_encode = time.time() - t_start
            
            # Extract embeddings (BGE-M3 returns dict with dense/sparse/colbert)
            if isinstance(query_embedding, dict):
                # Dense vector is numpy array of shape (1, 1024)
                dense_vec = query_embedding.get("dense", None)
                if dense_vec is not None and hasattr(dense_vec, 'shape'):
                    dense_vec = dense_vec[0]  # Get first (and only) vector
                
                # Sparse vector is list with one dict
                sparse_list = query_embedding.get("sparse", [])
                sparse_vec = sparse_list[0] if sparse_list else {}
            else:
                dense_vec = None
                sparse_vec = {}
            
            # Step 2: Hybrid search
            t_start = time.time()
            
            # Convert dense_vec to list if it's numpy array
            if hasattr(dense_vec, 'tolist'):
                dense_vec = dense_vec.tolist()
            
            # Dense search
            dense_results = qdrant.search_similar(
                dense_vector=dense_vec if dense_vec else None,
                limit=50
            )
            
            # Sparse search - use search_similar with sparse_vector parameter
            sparse_results = qdrant.search_similar(
                sparse_vector=sparse_vec if sparse_vec else None,
                limit=50
            )
            
            t_search = time.time() - t_start
            
            # Combine results (simple fusion for demo)
            combined_results = {}
            
            # Add dense results with weight
            for idx, result in enumerate(dense_results):
                doc_id = result.get('id', result.get('arxiv_id', f"doc_{idx}"))
                score = result.get('score', 0.0) * 0.7  # Dense weight
                combined_results[doc_id] = combined_results.get(doc_id, 0) + score
            
            # Add sparse results with weight
            for idx, result in enumerate(sparse_results):
                doc_id = result.get('id', result.get('arxiv_id', f"doc_{idx}"))
                score = result.get('score', 0.0) * 0.3  # Sparse weight
                combined_results[doc_id] = combined_results.get(doc_id, 0) + score
            
            # Sort by combined score
            sorted_results = sorted(
                combined_results.items(),
                key=lambda x: x[1],
                reverse=True
            )[:50]
            
            # Prepare documents for reranking
            documents = []
            for doc_id, _ in sorted_results[:30]:  # Top 30 for reranking
                # Get document text from results or fetch from Qdrant
                doc_text = ""
                # First check if we have the text in dense results
                for result in dense_results:
                    if result.get('id', result.get('arxiv_id')) == doc_id:
                        doc_text = result.get('chunk_text', result.get('abstract', ''))
                        break
                # If not found, check sparse results
                if not doc_text:
                    for result in sparse_results:
                        if result.get('id', result.get('arxiv_id')) == doc_id:
                            doc_text = result.get('chunk_text', result.get('abstract', ''))
                            break
                
                if doc_text:
                    documents.append({
                        "id": doc_id,
                        "text": doc_text[:512]  # Limit text length
                    })
            
            # Step 3: Reranking
            t_start = time.time()
            reranked_results = reranker.rerank_results(
                query=query,
                documents=documents,
                top_k=12
            )
            t_rerank = time.time() - t_start
            
            # Extract scores
            rerank_scores = [r.get("score", 0) for r in reranked_results]
            
            # Verify no zero scores and proper normalization
            min_score = min(rerank_scores) if rerank_scores else 0
            max_score = max(rerank_scores) if rerank_scores else 0
            score_range = max_score - min_score
            
            # Check for normalization (should be in [0,1] range after softmax)
            has_zero_scores = any(s == 0.0 for s in rerank_scores)
            is_normalized = all(0 < s <= 1 for s in rerank_scores)
            
            trace.update({
                "dense_results": len(dense_results),
                "sparse_results": len(sparse_results),
                "combined_candidates": len(sorted_results),
                "reranked_results": len(reranked_results),
                "timing": {
                    "encoding_ms": round(t_encode * 1000, 2),
                    "search_ms": round(t_search * 1000, 2),
                    "rerank_ms": round(t_rerank * 1000, 2),
                    "total_ms": round((t_encode + t_search + t_rerank) * 1000, 2)
                },
                "rerank_scores": {
                    "min": round(min_score, 6),
                    "max": round(max_score, 6),
                    "range": round(score_range, 6),
                    "has_zero_scores": has_zero_scores,
                    "is_normalized": is_normalized,
                    "normalization_method": "softmax",
                    "all_scores": [round(s, 6) for s in rerank_scores[:5]]  # First 5 for inspection
                },
                "validation": {
                    "no_zero_scores": not has_zero_scores,
                    "stable_scale": is_normalized,
                    "min_above_zero": min_score > 0,
                    "status": "✅ PASSED" if not has_zero_scores and min_score > 0 else "❌ FAILED"
                }
            })
            
            traces.append(trace)
            
            # Print summary
            print(f"  Dense: {len(dense_results)}, Sparse: {len(sparse_results)}")
            print(f"  Reranked: {len(reranked_results)} from {len(documents)}")
            print(f"  Score range: [{min_score:.6f}, {max_score:.6f}]")
            print(f"  Normalization: {'✅ Softmax' if is_normalized else '❌ Not normalized'}")
            print(f"  Zero scores: {'❌ Found' if has_zero_scores else '✅ None'}")
            print(f"  Status: {trace['validation']['status']}")
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
            trace["error"] = str(e)
            traces.append(trace)
    
    # Summary statistics
    print("\n" + "="*60)
    print("📊 СТАТИСТИКА ТРАСС ПОСЛЕ ФИКСА:")
    
    valid_traces = [t for t in traces if "error" not in t]
    if valid_traces:
        avg_min_score = sum(t["rerank_scores"]["min"] for t in valid_traces) / len(valid_traces)
        avg_max_score = sum(t["rerank_scores"]["max"] for t in valid_traces) / len(valid_traces)
        all_normalized = all(t["rerank_scores"]["is_normalized"] for t in valid_traces)
        no_zeros = all(not t["rerank_scores"]["has_zero_scores"] for t in valid_traces)
        
        print(f"  Успешных трасс: {len(valid_traces)}/10")
        print(f"  Средний min score: {avg_min_score:.6f}")
        print(f"  Средний max score: {avg_max_score:.6f}")
        print(f"  Все нормализованы (softmax): {'✅' if all_normalized else '❌'}")
        print(f"  Нет нулевых скоров: {'✅' if no_zeros else '❌'}")
        
        # Check compliance
        if no_zeros and all_normalized and avg_min_score > 0:
            print("\n✅ ВСЕ ТРЕБОВАНИЯ ВЫПОЛНЕНЫ:")
            print("  1. Нет нулевых скоров")
            print("  2. Softmax нормализация работает")
            print("  3. Стабильная шкала скоров")
        else:
            print("\n⚠️ ЕСТЬ ПРОБЛЕМЫ:")
            if not no_zeros:
                print("  - Найдены нулевые скоры")
            if not all_normalized:
                print("  - Не все скоры нормализованы")
            if avg_min_score <= 0:
                print("  - Минимальный скор <= 0")
    
    # Save traces
    output_file = "rerank_traces_after_fix.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(traces, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 Трассы сохранены в: {output_file}")
    
    return traces

if __name__ == "__main__":
    collect_rerank_traces()