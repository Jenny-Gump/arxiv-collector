#!/usr/bin/env python3
"""
Сбор трасс гибридного поиска для анализа системы
Собирает 10 примеров hybrid search с разбивкой весов dense/sparse/rerank
"""

import logging
import json
import time
from typing import List, Dict, Any
from datetime import datetime
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def collect_hybrid_search_traces() -> bool:
    """Collect 10 hybrid search traces with weight breakdowns"""
    try:
        from qdrant_manager import QdrantManager
        from bge_m3_embedder import create_embedder
        from reranker import Reranker
        
        print("🔍 Сбор трасс гибридного поиска")
        print("=" * 60)
        
        # Initialize components
        qdrant = QdrantManager()
        qdrant.collection_name = "arxiv_bge_m3_test"
        embedder = create_embedder(device='auto')
        reranker = Reranker()
        
        # Test queries covering different AI domains
        test_queries = [
            "attention mechanisms in transformer networks",
            "convolutional neural networks for computer vision",
            "graph neural networks for node classification", 
            "reinforcement learning policy gradients",
            "deep learning optimization techniques",
            "batch normalization in neural networks",
            "residual learning for image recognition",
            "semi-supervised learning on graphs",
            "machine learning deep networks",
            "artificial intelligence neural architectures"
        ]
        
        print(f"📊 Тестовых запросов: {len(test_queries)}")
        
        search_traces = []
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n🔍 [{i}/10] Поиск: {query[:50]}...")
            
            try:
                # Start timing
                total_start = time.time()
                
                # Step 1: Generate query embeddings
                embedding_start = time.time()
                query_embeddings = embedder.encode_single(
                    query,
                    return_dense=True,
                    return_sparse=True,
                    return_colbert=False
                )
                embedding_time = time.time() - embedding_start
                
                # Step 2: Hybrid search in Qdrant
                search_start = time.time()
                
                # Dense search
                dense_results = qdrant.search_similar(
                    dense_vector=query_embeddings['dense'].tolist(),
                    sparse_vector=query_embeddings['sparse'],
                    dense_weight=1.0,  # Only dense
                    sparse_weight=0.0,
                    limit=50
                )
                
                # Sparse search  
                sparse_results = qdrant.search_similar(
                    dense_vector=query_embeddings['dense'].tolist(),
                    sparse_vector=query_embeddings['sparse'],
                    dense_weight=0.0,
                    sparse_weight=1.0,  # Only sparse
                    limit=50
                )
                
                # Hybrid search (balanced)
                hybrid_results = qdrant.search_similar(
                    dense_vector=query_embeddings['dense'].tolist(),
                    sparse_vector=query_embeddings['sparse'],
                    dense_weight=0.7,   # Balanced weights
                    sparse_weight=0.3,
                    limit=50
                )
                
                search_time = time.time() - search_start
                
                # Step 3: Reranking (only on hybrid results)
                rerank_start = time.time()
                reranked_results, rerank_metrics = reranker.rerank_results(
                    query=query,
                    documents=hybrid_results,
                    top_k=12,
                    score_field='chunk_text'
                )
                rerank_time = time.time() - rerank_start
                
                total_time = time.time() - total_start
                
                # Analyze results
                trace = {
                    'trace_id': i,
                    'query': query,
                    'timing': {
                        'total_time': round(total_time, 3),
                        'embedding_time': round(embedding_time, 3),
                        'search_time': round(search_time, 3),
                        'rerank_time': round(rerank_time, 3),
                        'embedding_pct': round((embedding_time / total_time) * 100, 1),
                        'search_pct': round((search_time / total_time) * 100, 1),
                        'rerank_pct': round((rerank_time / total_time) * 100, 1)
                    },
                    'search_results': {
                        'dense_only': {
                            'count': len(dense_results),
                            'score_range': [
                                round(dense_results[0]['score'], 3) if dense_results else 0,
                                round(dense_results[-1]['score'], 3) if dense_results else 0
                            ],
                            'top_3_papers': [r.get('arxiv_id', 'unknown') for r in dense_results[:3]]
                        },
                        'sparse_only': {
                            'count': len(sparse_results),
                            'score_range': [
                                round(sparse_results[0]['score'], 3) if sparse_results else 0,
                                round(sparse_results[-1]['score'], 3) if sparse_results else 0
                            ],
                            'top_3_papers': [r.get('arxiv_id', 'unknown') for r in sparse_results[:3]]
                        },
                        'hybrid_balanced': {
                            'count': len(hybrid_results),
                            'weights': {'dense': 0.7, 'sparse': 0.3},
                            'score_range': [
                                round(hybrid_results[0]['score'], 3) if hybrid_results else 0,
                                round(hybrid_results[-1]['score'], 3) if hybrid_results else 0
                            ],
                            'top_3_papers': [r.get('arxiv_id', 'unknown') for r in hybrid_results[:3]]
                        }
                    },
                    'reranking': {
                        'input_docs': len(hybrid_results),
                        'output_docs': len(reranked_results),
                        'score_transformation': {
                            'before_range': [
                                round(hybrid_results[0]['score'], 3) if hybrid_results else 0,
                                round(hybrid_results[-1]['score'], 3) if hybrid_results else 0
                            ],
                            'after_range': [
                                round(reranked_results[0]['rerank_score'], 3) if reranked_results else 0,
                                round(reranked_results[-1]['rerank_score'], 3) if reranked_results else 0
                            ]
                        },
                        'top_3_after_rerank': [r.get('arxiv_id', 'unknown') for r in reranked_results[:3]],
                        'metrics': rerank_metrics.to_dict()
                    },
                    'quality_metrics': {
                        'dense_sparse_overlap': len(set(r.get('arxiv_id', '') for r in dense_results[:10]) & 
                                                    set(r.get('arxiv_id', '') for r in sparse_results[:10])),
                        'hybrid_rerank_change': len([r for r in reranked_results[:5] 
                                                   if r.get('arxiv_id', '') not in [h.get('arxiv_id', '') for h in hybrid_results[:5]]]),
                        'confidence_range': [
                            min(rerank_metrics.confidence_scores) if rerank_metrics.confidence_scores else 0,
                            max(rerank_metrics.confidence_scores) if rerank_metrics.confidence_scores else 0
                        ]
                    }
                }
                
                search_traces.append(trace)
                
                # Progress report
                print(f"   ✅ {total_time:.3f}s | Dense: {len(dense_results)}, Sparse: {len(sparse_results)}, Hybrid: {len(hybrid_results)}, Rerank: {len(reranked_results)}")
                print(f"   📊 Overlap: {trace['quality_metrics']['dense_sparse_overlap']}/10, Rerank change: {trace['quality_metrics']['hybrid_rerank_change']}/5")
                
            except Exception as e:
                logger.error(f"Ошибка поиска для запроса {i}: {e}")
                continue
        
        if not search_traces:
            print("❌ Не удалось собрать трассы поиска")
            return False
        
        # Calculate summary statistics
        summary_stats = {
            'collection_date': datetime.now().isoformat(),
            'total_traces': len(search_traces),
            'collection_name': qdrant.collection_name,
            'average_timing': {
                'total_time': round(sum(t['timing']['total_time'] for t in search_traces) / len(search_traces), 3),
                'embedding_time': round(sum(t['timing']['embedding_time'] for t in search_traces) / len(search_traces), 3),
                'search_time': round(sum(t['timing']['search_time'] for t in search_traces) / len(search_traces), 3),
                'rerank_time': round(sum(t['timing']['rerank_time'] for t in search_traces) / len(search_traces), 3)
            },
            'search_effectiveness': {
                'avg_dense_sparse_overlap': round(sum(t['quality_metrics']['dense_sparse_overlap'] for t in search_traces) / len(search_traces), 1),
                'avg_rerank_change': round(sum(t['quality_metrics']['hybrid_rerank_change'] for t in search_traces) / len(search_traces), 1),
                'p95_latency': round(sorted([t['timing']['total_time'] for t in search_traces])[int(0.95 * len(search_traces))], 3),
                'p50_latency': round(sorted([t['timing']['total_time'] for t in search_traces])[int(0.5 * len(search_traces))], 3)
            },
            'weight_analysis': {
                'hybrid_weights_used': {'dense': 0.7, 'sparse': 0.3},
                'component_time_breakdown': {
                    'embedding_avg_pct': round(sum(t['timing']['embedding_pct'] for t in search_traces) / len(search_traces), 1),
                    'search_avg_pct': round(sum(t['timing']['search_pct'] for t in search_traces) / len(search_traces), 1),
                    'rerank_avg_pct': round(sum(t['timing']['rerank_pct'] for t in search_traces) / len(search_traces), 1)
                }
            }
        }
        
        # Create comprehensive report
        report = {
            'metadata': {
                'report_type': 'hybrid_search_traces',
                'generated_at': datetime.now().isoformat(),
                'collection_name': qdrant.collection_name,
                'trace_count': len(search_traces)
            },
            'summary': summary_stats,
            'traces': search_traces
        }
        
        # Save to file
        output_file = 'hybrid_search_traces.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"\n📊 АНАЛИЗ ГИБРИДНОГО ПОИСКА")
        print("=" * 60)
        print(f"✅ Собрано трасс: {len(search_traces)}")
        print(f"⏱️ Средняя задержка: {summary_stats['average_timing']['total_time']}s")
        print(f"📊 P50/P95 латентность: {summary_stats['search_effectiveness']['p50_latency']}s / {summary_stats['search_effectiveness']['p95_latency']}s")
        print(f"🔄 Среднее пересечение Dense/Sparse: {summary_stats['search_effectiveness']['avg_dense_sparse_overlap']}/10")
        print(f"🔀 Среднее изменение Rerank: {summary_stats['search_effectiveness']['avg_rerank_change']}/5")
        print(f"⚖️ Веса: Dense {summary_stats['weight_analysis']['hybrid_weights_used']['dense']}, Sparse {summary_stats['weight_analysis']['hybrid_weights_used']['sparse']}")
        print(f"💾 Отчёт сохранён: {output_file}")
        
        # Show time breakdown
        time_breakdown = summary_stats['weight_analysis']['component_time_breakdown']
        print(f"\n⏱️ РАЗБИВКА ВРЕМЕНИ")
        print("=" * 60)
        print(f"🔤 Эмбеддинги: {time_breakdown['embedding_avg_pct']}%")
        print(f"🔍 Поиск: {time_breakdown['search_avg_pct']}%") 
        print(f"🎯 Reranking: {time_breakdown['rerank_avg_pct']}%")
        
        # Display a few examples
        print(f"\n📋 ПРИМЕРЫ ТРАСС (первые 3)")
        print("=" * 60)
        
        for i, trace in enumerate(search_traces[:3], 1):
            print(f"\n🔸 Трасса {i}: {trace['query']}")
            print(f"   Время: {trace['timing']['total_time']}s (emb: {trace['timing']['embedding_time']}s, search: {trace['timing']['search_time']}s, rerank: {trace['timing']['rerank_time']}s)")
            print(f"   Dense top-3: {trace['search_results']['dense_only']['top_3_papers']}")
            print(f"   Sparse top-3: {trace['search_results']['sparse_only']['top_3_papers']}")
            print(f"   Hybrid top-3: {trace['search_results']['hybrid_balanced']['top_3_papers']}")
            print(f"   Rerank top-3: {trace['reranking']['top_3_after_rerank']}")
            print(f"   Качество: overlap={trace['quality_metrics']['dense_sparse_overlap']}, change={trace['quality_metrics']['hybrid_rerank_change']}")
        
        return True
        
    except Exception as e:
        print(f"❌ Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = collect_hybrid_search_traces()
    if success:
        print("\n✅ Сбор трасс гибридного поиска завершён успешно!")
    else:
        print("\n❌ Ошибка при сборе трасс гибридного поиска")