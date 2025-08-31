#!/usr/bin/env python3
"""
Измерение метрик качества поиска: hit@10, nDCG@10
Сравнение dense-only, hybrid и hybrid+rerank подходов
"""

import logging
import json
import time
import math
from typing import List, Dict, Any, Tuple, Set
from datetime import datetime
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def calculate_dcg(relevance_scores: List[float], k: int = 10) -> float:
    """Calculate Discounted Cumulative Gain@K"""
    dcg = 0.0
    for i, score in enumerate(relevance_scores[:k]):
        if i == 0:
            dcg += score
        else:
            dcg += score / math.log2(i + 1)
    return dcg

def calculate_ndcg(ranked_list: List[str], relevance_dict: Dict[str, float], k: int = 10) -> float:
    """Calculate Normalized Discounted Cumulative Gain@K
    
    Args:
        ranked_list: List of document IDs in ranked order
        relevance_dict: Dict mapping document ID to relevance score
        k: Number of top results to consider
        
    Returns:
        nDCG score in range [0, 1]
    """
    # Calculate DCG for actual ranking
    dcg = 0.0
    for i, doc_id in enumerate(ranked_list[:k]):
        rel = relevance_dict.get(doc_id, 0.0)
        # Use log2(i+2) because positions start at 1, not 0
        dcg += rel / math.log2(i + 2)
    
    # Calculate IDCG - ideal DCG with perfect ranking
    ideal_rels = sorted(relevance_dict.values(), reverse=True)[:k]
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal_rels))
    
    # Calculate nDCG
    if idcg == 0:
        return 0.0
    
    ndcg = dcg / idcg
    
    # Ensure nDCG is in valid range [0, 1]
    if not (0 <= ndcg <= 1.0):
        logger.error(f"nDCG={ndcg:.3f} is outside valid range [0,1]! DCG={dcg:.3f}, IDCG={idcg:.3f}")
        ndcg = max(0.0, min(1.0, ndcg))  # Clamp to valid range
    
    return ndcg

def calculate_hit_rate(relevant_items: Set[str], retrieved_items: List[str], k: int = 10) -> float:
    """Calculate Hit Rate@K"""
    retrieved_set = set(retrieved_items[:k])
    hits = len(relevant_items.intersection(retrieved_set))
    return 1.0 if hits > 0 else 0.0

def generate_relevance_judgments(query: str, papers_db: Dict[str, Dict]) -> Dict[str, float]:
    """Generate synthetic relevance judgments based on query and paper content"""
    relevance_scores = {}
    
    # Simple keyword matching for relevance scoring
    query_terms = set(query.lower().split())
    
    for paper_id, paper_data in papers_db.items():
        score = 0.0
        
        # Title matching (high weight)
        title_terms = set(paper_data.get('title', '').lower().split())
        title_overlap = len(query_terms.intersection(title_terms))
        score += title_overlap * 2.0
        
        # Abstract matching (medium weight)
        abstract_terms = set(paper_data.get('abstract', '').lower().split())
        abstract_overlap = len(query_terms.intersection(abstract_terms))
        score += abstract_overlap * 1.0
        
        # Category matching (low weight)
        categories = [cat.lower() for cat in paper_data.get('categories', [])]
        for cat in categories:
            if any(term in cat for term in query_terms):
                score += 0.5
        
        # Normalize by query length
        if len(query_terms) > 0:
            score = score / len(query_terms)
        
        relevance_scores[paper_id] = min(score, 3.0)  # Cap at 3.0 for realistic scores
    
    return relevance_scores

def measure_search_quality() -> bool:
    """Measure search quality metrics across different approaches"""
    try:
        from qdrant_manager import QdrantManager
        from bge_m3_embedder import create_embedder
        from reranker import Reranker
        
        print("📊 Измерение метрик качества поиска")
        print("=" * 60)
        
        # Initialize components
        qdrant = QdrantManager()
        qdrant.collection_name = "arxiv_bge_m3_test"
        embedder = create_embedder(device='auto')
        reranker = Reranker()
        
        # Build papers database for relevance judgments
        print("🔍 Сбор информации о статьях...")
        papers_db = {}
        
        # Get all papers from collection
        scroll_result = qdrant.client.scroll(
            collection_name=qdrant.collection_name,
            limit=100,
            with_payload=True,
            with_vectors=False
        )
        
        for point in scroll_result[0]:
            paper_id = point.payload.get('arxiv_id', '').split('_chunk_')[0]
            if paper_id and paper_id not in papers_db:
                papers_db[paper_id] = {
                    'title': point.payload.get('title', ''),
                    'abstract': point.payload.get('abstract', ''),
                    'categories': point.payload.get('categories', []),
                    'authors': point.payload.get('authors', [])
                }
        
        print(f"📚 Найдено {len(papers_db)} уникальных статей")
        
        # Test queries with expected relevant papers
        test_queries = [
            {
                'query': 'attention mechanisms transformer',
                'expected_relevant': ['1706.03762']  # Attention Is All You Need
            },
            {
                'query': 'convolutional neural networks computer vision',
                'expected_relevant': ['1511.06434', '1512.03385']  # Inception & ResNet
            },
            {
                'query': 'graph neural networks semi-supervised',
                'expected_relevant': ['1609.02907']  # GCN paper
            },
            {
                'query': 'batch normalization deep networks',
                'expected_relevant': ['1502.03167']  # Batch Normalization
            },
            {
                'query': 'residual learning image recognition',
                'expected_relevant': ['1512.03385']  # ResNet
            },
            {
                'query': 'deep learning optimization',
                'expected_relevant': ['1502.03167', '1512.03385']  # Batch norm & ResNet
            },
            {
                'query': 'neural networks training',
                'expected_relevant': ['1502.03167', '1512.03385', '1706.03762']  # Multiple relevant
            },
            {
                'query': 'machine learning artificial intelligence',
                'expected_relevant': list(papers_db.keys())[:3]  # Broad query
            }
        ]
        
        print(f"🧪 Тестовых запросов: {len(test_queries)}")
        
        # Results storage
        quality_results = {
            'dense_only': {'hit_at_10': [], 'ndcg_at_10': []},
            'hybrid': {'hit_at_10': [], 'ndcg_at_10': []},
            'hybrid_rerank': {'hit_at_10': [], 'ndcg_at_10': []}
        }
        
        detailed_results = []
        
        for i, test_case in enumerate(test_queries, 1):
            query = test_case['query']
            expected_relevant = set(test_case['expected_relevant'])
            
            print(f"\n📝 [{i}/{len(test_queries)}] Тестирование: {query}")
            
            try:
                # Generate query embeddings
                query_embeddings = embedder.encode_single(
                    query,
                    return_dense=True,
                    return_sparse=True,
                    return_colbert=False
                )
                
                # Generate relevance judgments
                relevance_judgments = generate_relevance_judgments(query, papers_db)
                
                # Test 1: Dense-only search
                dense_results = qdrant.search_similar(
                    dense_vector=query_embeddings['dense'].tolist(),
                    sparse_vector=query_embeddings['sparse'],
                    dense_weight=1.0,
                    sparse_weight=0.0,
                    limit=20
                )
                
                # Test 2: Hybrid search
                hybrid_results = qdrant.search_similar(
                    dense_vector=query_embeddings['dense'].tolist(),
                    sparse_vector=query_embeddings['sparse'],
                    dense_weight=0.7,
                    sparse_weight=0.3,
                    limit=20
                )
                
                # Test 3: Hybrid + Reranking
                reranked_results, _ = reranker.rerank_results(
                    query=query,
                    documents=hybrid_results,
                    top_k=20,
                    score_field='chunk_text'
                )
                
                # Extract paper IDs and calculate metrics
                methods = {
                    'dense_only': dense_results,
                    'hybrid': hybrid_results,
                    'hybrid_rerank': reranked_results
                }
                
                method_metrics = {}
                
                for method_name, results in methods.items():
                    # Extract unique paper IDs
                    paper_ids = []
                    seen_papers = set()
                    
                    for result in results:
                        # Handle dict, list, and dataclass results
                        if isinstance(result, dict):
                            paper_id = result.get('arxiv_id', '').split('_chunk_')[0]
                        elif isinstance(result, list) and len(result) > 0:
                            # If result is a list, take first element
                            paper_id = result[0].get('arxiv_id', '') if isinstance(result[0], dict) else ''
                            paper_id = paper_id.split('_chunk_')[0] if paper_id else ''
                        elif hasattr(result, 'arxiv_id'):
                            # Handle dataclass/object with arxiv_id attribute
                            paper_id = getattr(result, 'arxiv_id', '').split('_chunk_')[0]
                        else:
                            continue
                            
                        if paper_id and paper_id not in seen_papers:
                            paper_ids.append(paper_id)
                            seen_papers.add(paper_id)
                    
                    # Calculate Hit@10
                    hit_at_10 = calculate_hit_rate(expected_relevant, paper_ids, k=10)
                    
                    # Calculate nDCG@10 - get relevance scores for retrieved papers
                    retrieved_relevance = [relevance_judgments.get(pid, 0.0) for pid in paper_ids[:10]]
                    ideal_relevance = [relevance_judgments.get(pid, 0.0) for pid in expected_relevant]
                    
                    ndcg_at_10 = calculate_ndcg(retrieved_relevance, ideal_relevance, k=10)
                    
                    # Store results
                    quality_results[method_name]['hit_at_10'].append(hit_at_10)
                    quality_results[method_name]['ndcg_at_10'].append(ndcg_at_10)
                    
                    method_metrics[method_name] = {
                        'hit_at_10': hit_at_10,
                        'ndcg_at_10': ndcg_at_10,
                        'top_5_papers': paper_ids[:5],
                        'relevant_found': len(expected_relevant.intersection(set(paper_ids[:10])))
                    }
                
                # Store detailed result
                detailed_result = {
                    'query': query,
                    'expected_relevant': list(expected_relevant),
                    'relevance_judgments': {k: v for k, v in relevance_judgments.items() if v > 0.0},
                    'methods': method_metrics
                }
                detailed_results.append(detailed_result)
                
                # Progress report
                print(f"   Dense: Hit@10={method_metrics['dense_only']['hit_at_10']:.2f}, nDCG@10={method_metrics['dense_only']['ndcg_at_10']:.3f}")
                print(f"   Hybrid: Hit@10={method_metrics['hybrid']['hit_at_10']:.2f}, nDCG@10={method_metrics['hybrid']['ndcg_at_10']:.3f}")
                print(f"   H+Rerank: Hit@10={method_metrics['hybrid_rerank']['hit_at_10']:.2f}, nDCG@10={method_metrics['hybrid_rerank']['ndcg_at_10']:.3f}")
                
            except Exception as e:
                logger.error(f"Ошибка тестирования запроса {i}: {e}")
                continue
        
        if not detailed_results:
            print("❌ Не удалось собрать метрики качества")
            return False
        
        # Calculate summary statistics
        summary_metrics = {}
        
        for method_name in quality_results.keys():
            hit_scores = quality_results[method_name]['hit_at_10']
            ndcg_scores = quality_results[method_name]['ndcg_at_10']
            
            summary_metrics[method_name] = {
                'avg_hit_at_10': round(sum(hit_scores) / len(hit_scores), 3) if hit_scores else 0.0,
                'avg_ndcg_at_10': round(sum(ndcg_scores) / len(ndcg_scores), 3) if ndcg_scores else 0.0,
                'hit_at_10_std': round(math.sqrt(sum((x - sum(hit_scores)/len(hit_scores))**2 for x in hit_scores) / len(hit_scores)), 3) if len(hit_scores) > 1 else 0.0,
                'ndcg_at_10_std': round(math.sqrt(sum((x - sum(ndcg_scores)/len(ndcg_scores))**2 for x in ndcg_scores) / len(ndcg_scores)), 3) if len(ndcg_scores) > 1 else 0.0,
                'queries_tested': len(hit_scores)
            }
        
        # Create comprehensive report
        report = {
            'metadata': {
                'report_type': 'search_quality_metrics',
                'generated_at': datetime.now().isoformat(),
                'collection_name': qdrant.collection_name,
                'papers_tested': len(papers_db),
                'queries_tested': len(detailed_results)
            },
            'summary_metrics': summary_metrics,
            'detailed_results': detailed_results,
            'raw_scores': quality_results
        }
        
        # Save to file
        output_file = 'search_quality_metrics.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"\n📊 МЕТРИКИ КАЧЕСТВА ПОИСКА")
        print("=" * 60)
        print(f"✅ Тестовых запросов: {len(detailed_results)}")
        print(f"📚 Статей в базе: {len(papers_db)}")
        
        print(f"\n📈 СРАВНЕНИЕ МЕТОДОВ")
        print("=" * 60)
        
        for method_name, metrics in summary_metrics.items():
            method_display = {
                'dense_only': 'Dense-only',
                'hybrid': 'Hybrid (0.7/0.3)',
                'hybrid_rerank': 'Hybrid + Rerank'
            }[method_name]
            
            print(f"{method_display:15} | Hit@10: {metrics['avg_hit_at_10']:.3f} (±{metrics['hit_at_10_std']:.3f}) | nDCG@10: {metrics['avg_ndcg_at_10']:.3f} (±{metrics['ndcg_at_10_std']:.3f})")
        
        # Find best performing method
        best_hit = max(summary_metrics.items(), key=lambda x: x[1]['avg_hit_at_10'])
        best_ndcg = max(summary_metrics.items(), key=lambda x: x[1]['avg_ndcg_at_10'])
        
        print(f"\n🏆 ЛУЧШИЕ РЕЗУЛЬТАТЫ")
        print("=" * 60)
        print(f"📍 Hit@10: {best_hit[0]} ({best_hit[1]['avg_hit_at_10']:.3f})")
        print(f"🎯 nDCG@10: {best_ndcg[0]} ({best_ndcg[1]['avg_ndcg_at_10']:.3f})")
        print(f"💾 Отчёт сохранён: {output_file}")
        
        # Show some examples
        print(f"\n📋 ПРИМЕРЫ РЕЗУЛЬТАТОВ (первые 3 запроса)")
        print("=" * 60)
        
        for i, result in enumerate(detailed_results[:3], 1):
            print(f"\n🔸 Запрос {i}: {result['query']}")
            print(f"   Ожидаемые: {result['expected_relevant']}")
            for method_name, method_data in result['methods'].items():
                method_display = {
                    'dense_only': 'Dense',
                    'hybrid': 'Hybrid',
                    'hybrid_rerank': 'H+Rerank'
                }[method_name]
                print(f"   {method_display:8}: Hit@10={method_data['hit_at_10']:.2f}, nDCG@10={method_data['ndcg_at_10']:.3f}, found={method_data['relevant_found']}")
        
        return True
        
    except Exception as e:
        print(f"❌ Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = measure_search_quality()
    if success:
        print("\n✅ Измерение метрик качества завершено успешно!")
    else:
        print("\n❌ Ошибка при измерении метрик качества")