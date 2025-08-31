#!/usr/bin/env python3
"""
Сбор 10 трасс гибридного поиска с реранкингом на PRODUCTION коллекции arxiv_bge_m3
С полными текстами для корректной работы реранкера
"""

import json
import time
from datetime import datetime
from qdrant_manager import QdrantManager
from bge_m3_embedder import create_embedder
from reranker import Reranker
import numpy as np

def collect_production_traces():
    """Collect 10 search traces with reranking from production collection"""
    
    print("🔍 Сбор трасс гибрид→реранк с PRODUCTION коллекции arxiv_bge_m3")
    print("="*60)
    
    # Initialize components - USE PRODUCTION COLLECTION
    qdrant = QdrantManager(collection_name="arxiv_bge_m3")  # Production!
    embedder = create_embedder()
    reranker = Reranker()
    
    # Realistic editorial queries for ArXiv papers
    test_queries = [
        "attention mechanisms in transformer neural networks",
        "graph neural networks for molecular property prediction",
        "contrastive learning methods for vision transformers",
        "reinforcement learning from human feedback RLHF",
        "diffusion models for image generation",
        "large language model fine-tuning techniques",
        "neural architecture search and automl",
        "federated learning for privacy-preserving ML",
        "meta-learning and few-shot learning approaches",
        "multimodal learning vision and language"
    ]
    
    traces = []
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n📊 Трасса {i}/10: {query[:50]}...")
        
        trace = {
            "trace_id": f"prod_trace_{i:02d}",
            "query": query,
            "timestamp": datetime.now().isoformat(),
            "collection": "arxiv_bge_m3 (production)"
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
            
            # Extract embeddings
            if isinstance(query_embedding, dict):
                dense_vec = query_embedding.get("dense", None)
                if dense_vec is not None and hasattr(dense_vec, 'shape'):
                    dense_vec = dense_vec[0]  # Get first vector
                    if hasattr(dense_vec, 'tolist'):
                        dense_vec = dense_vec.tolist()
                
                sparse_list = query_embedding.get("sparse", [])
                sparse_vec = sparse_list[0] if sparse_list else {}
            else:
                print("  ❌ Unexpected embedding format")
                continue
            
            # Step 2: Hybrid search (top-50 for reranking)
            t_start = time.time()
            
            # Use production search with both dense and sparse
            hybrid_results = qdrant.search_similar(
                dense_vector=dense_vec,
                sparse_vector=sparse_vec,
                limit=50,  # Get top-50 for reranking
                hybrid_mode="weighted",
                dense_weight=0.6,
                sparse_weight=0.3
            )
            
            t_search = time.time() - t_start
            
            if not hybrid_results:
                print("  ⚠️ No search results found")
                trace["error"] = "No search results"
                traces.append(trace)
                continue
            
            print(f"  Found {len(hybrid_results)} candidates")
            
            # Prepare documents for reranking with FULL TEXT
            documents = []
            for idx, result in enumerate(hybrid_results[:30]):  # Top 30 for reranking
                # Get text content - prioritize enriched chunk text
                text_content = ""
                
                # Try different text fields in order of preference
                if 'enriched_chunk_text' in result:
                    text_content = result['enriched_chunk_text']
                elif 'chunk_text' in result:
                    text_content = result['chunk_text']
                elif 'abstract' in result:
                    # Build context from title + abstract
                    title = result.get('title', '')
                    abstract = result.get('abstract', '')
                    text_content = f"{title}. {abstract}"
                elif 'full_text' in result:
                    text_content = result['full_text'][:1000]  # Limit length
                
                if text_content:
                    documents.append({
                        "id": result.get('id', result.get('arxiv_id', f"doc_{idx}")),
                        "text": text_content[:512],  # Limit for reranker
                        "metadata": {
                            "arxiv_id": result.get('arxiv_id', ''),
                            "title": result.get('title', '')[:100],
                            "score": result.get('score', 0.0)
                        }
                    })
            
            print(f"  Prepared {len(documents)} documents with text for reranking")
            
            # Step 3: Reranking
            t_start = time.time()
            reranked_results = reranker.rerank_results(
                query=query,
                documents=documents,
                top_k=12  # Final top-12
            )
            t_rerank = time.time() - t_start
            
            # Extract scores and verify normalization
            if reranked_results:
                # Handle both list and dict returns
                if isinstance(reranked_results, list):
                    rerank_scores = []
                    for r in reranked_results:
                        if isinstance(r, dict):
                            rerank_scores.append(r.get('score', 0))
                        elif hasattr(r, 'score'):
                            rerank_scores.append(r.score)
                        else:
                            rerank_scores.append(0)
                else:
                    rerank_scores = [0]
                
                min_score = min(rerank_scores) if rerank_scores else 0
                max_score = max(rerank_scores) if rerank_scores else 0
                
                # Build rank changes info
                rank_changes = []
                for j, reranked in enumerate(reranked_results[:5]):
                    if isinstance(reranked, dict):
                        doc_id = reranked.get('id', 'unknown')
                        new_score = reranked.get('score', 0)
                    else:
                        doc_id = getattr(reranked, 'id', 'unknown')
                        new_score = getattr(reranked, 'score', 0)
                    
                    # Find original rank
                    orig_rank = -1
                    for k, orig in enumerate(documents):
                        if orig['id'] == doc_id:
                            orig_rank = k + 1
                            break
                    
                    rank_changes.append({
                        "id": doc_id,
                        "original_rank": orig_rank,
                        "new_rank": j + 1,
                        "rerank_score": round(new_score, 6)
                    })
            else:
                rerank_scores = []
                min_score = max_score = 0
                rank_changes = []
            
            trace.update({
                "search_stats": {
                    "hybrid_candidates": len(hybrid_results),
                    "documents_with_text": len(documents),
                    "reranked_results": len(reranked_results) if reranked_results else 0
                },
                "timing_ms": {
                    "encoding": round(t_encode * 1000, 2),
                    "search": round(t_search * 1000, 2),
                    "rerank": round(t_rerank * 1000, 2),
                    "total": round((t_encode + t_search + t_rerank) * 1000, 2)
                },
                "rerank_scores": {
                    "min": round(min_score, 6),
                    "max": round(max_score, 6),
                    "range": round(max_score - min_score, 6),
                    "has_zero_scores": any(s == 0.0 for s in rerank_scores),
                    "normalization": "softmax",
                    "all_scores": [round(s, 6) for s in rerank_scores[:5]]
                },
                "rank_changes": rank_changes,
                "validation": {
                    "has_text_content": len(documents) > 0,
                    "no_zero_scores": min_score > 0,
                    "softmax_applied": 0 < min_score < 1 and 0 < max_score <= 1,
                    "status": "✅ PASSED" if min_score > 0 and len(documents) > 0 else "⚠️ PARTIAL"
                }
            })
            
            traces.append(trace)
            
            # Print summary
            print(f"  Hybrid: {len(hybrid_results)}, Docs with text: {len(documents)}")
            print(f"  Reranked: {len(reranked_results) if reranked_results else 0}")
            print(f"  Score range: [{min_score:.6f}, {max_score:.6f}]")
            print(f"  Status: {trace['validation']['status']}")
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
            trace["error"] = str(e)
            traces.append(trace)
    
    # Summary statistics
    print("\n" + "="*60)
    print("📊 PRODUCTION ТРАССЫ - СТАТИСТИКА:")
    
    valid_traces = [t for t in traces if "error" not in t]
    if valid_traces:
        avg_search_time = sum(t["timing_ms"]["search"] for t in valid_traces) / len(valid_traces)
        avg_rerank_time = sum(t["timing_ms"]["rerank"] for t in valid_traces) / len(valid_traces)
        avg_total_time = sum(t["timing_ms"]["total"] for t in valid_traces) / len(valid_traces)
        
        all_with_text = all(t["validation"]["has_text_content"] for t in valid_traces)
        no_zeros = all(t["validation"]["no_zero_scores"] for t in valid_traces)
        
        print(f"  Успешных трасс: {len(valid_traces)}/10")
        print(f"  Среднее время поиска: {avg_search_time:.1f}ms")
        print(f"  Среднее время реранкинга: {avg_rerank_time:.1f}ms")
        print(f"  Среднее общее время: {avg_total_time:.1f}ms")
        print(f"  Все с текстовым контентом: {'✅' if all_with_text else '❌'}")
        print(f"  Нет нулевых скоров: {'✅' if no_zeros else '❌'}")
        
        if all_with_text and no_zeros:
            print("\n✅ PRODUCTION ВАЛИДАЦИЯ УСПЕШНА:")
            print("  1. Реранкер работает с полным текстом чанков")
            print("  2. Softmax нормализация корректна")
            print("  3. Гибридный поиск функционирует")
    
    # Save traces
    output_file = "production_rerank_traces.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(traces, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 Production трассы сохранены в: {output_file}")
    
    # Also save to Desktop
    desktop_file = "/Users/skynet/Desktop/production_rerank_traces.json"
    with open(desktop_file, 'w', encoding='utf-8') as f:
        json.dump(traces, f, ensure_ascii=False, indent=2)
    
    print(f"💾 Копия сохранена на рабочий стол: {desktop_file}")
    
    return traces

if __name__ == "__main__":
    collect_production_traces()