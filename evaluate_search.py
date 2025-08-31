"""
Search Quality Evaluation Script for ArXiv Collector
Tests and compares different search modes with realistic queries.
"""

import json
import os
import sys
from datetime import datetime
from typing import Dict, List, Set, Tuple
import numpy as np
from collections import defaultdict

# Import search components
from main import HybridSearchEngine
from search_metrics import SearchEvaluator


def create_test_dataset() -> List[Dict]:
    """
    Create a comprehensive test dataset with queries and expected relevant documents.
    
    Returns:
        List of test cases with queries and relevant document IDs
    """
    test_cases = [
        # Keyword-based queries
        {
            'query': 'transformer attention mechanism',
            'type': 'keyword',
            'relevant_keywords': ['transformer', 'attention', 'self-attention', 'multi-head'],
            'difficulty': 'easy'
        },
        {
            'query': 'BERT fine-tuning NLP',
            'type': 'keyword',
            'relevant_keywords': ['BERT', 'fine-tuning', 'natural language', 'pretrained'],
            'difficulty': 'easy'
        },
        {
            'query': 'graph neural networks',
            'type': 'keyword',
            'relevant_keywords': ['graph', 'GNN', 'neural', 'network', 'node'],
            'difficulty': 'easy'
        },
        {
            'query': 'reinforcement learning robotics',
            'type': 'keyword',
            'relevant_keywords': ['reinforcement', 'learning', 'robot', 'control', 'policy'],
            'difficulty': 'medium'
        },
        {
            'query': 'diffusion models image generation',
            'type': 'keyword',
            'relevant_keywords': ['diffusion', 'generative', 'image', 'DDPM', 'score'],
            'difficulty': 'medium'
        },
        
        # Semantic queries
        {
            'query': 'How do large language models understand context?',
            'type': 'semantic',
            'relevant_keywords': ['context', 'language model', 'understanding', 'attention', 'memory'],
            'difficulty': 'hard'
        },
        {
            'query': 'What are the latest advances in self-supervised learning?',
            'type': 'semantic',
            'relevant_keywords': ['self-supervised', 'contrastive', 'pretext', 'unsupervised'],
            'difficulty': 'hard'
        },
        {
            'query': 'Methods for reducing catastrophic forgetting in neural networks',
            'type': 'semantic',
            'relevant_keywords': ['catastrophic forgetting', 'continual learning', 'memory', 'regularization'],
            'difficulty': 'hard'
        },
        {
            'query': 'Efficient training techniques for vision transformers',
            'type': 'semantic',
            'relevant_keywords': ['vision transformer', 'ViT', 'efficient', 'training', 'optimization'],
            'difficulty': 'medium'
        },
        {
            'query': 'Applications of meta-learning in few-shot scenarios',
            'type': 'semantic',
            'relevant_keywords': ['meta-learning', 'few-shot', 'MAML', 'adaptation'],
            'difficulty': 'hard'
        },
        
        # Mixed queries (keyword + semantic)
        {
            'query': 'GPT-4 architecture improvements over GPT-3',
            'type': 'mixed',
            'relevant_keywords': ['GPT-4', 'GPT-3', 'architecture', 'improvement', 'scaling'],
            'difficulty': 'medium'
        },
        {
            'query': 'CLIP model for zero-shot image classification',
            'type': 'mixed',
            'relevant_keywords': ['CLIP', 'zero-shot', 'image', 'classification', 'multimodal'],
            'difficulty': 'easy'
        },
        {
            'query': 'Explaining black box neural network decisions',
            'type': 'mixed',
            'relevant_keywords': ['explainability', 'interpretability', 'black box', 'XAI'],
            'difficulty': 'hard'
        },
        {
            'query': 'LoRA adaptation for large models',
            'type': 'mixed',
            'relevant_keywords': ['LoRA', 'adaptation', 'parameter-efficient', 'fine-tuning'],
            'difficulty': 'medium'
        },
        {
            'query': 'Prompt engineering best practices',
            'type': 'mixed',
            'relevant_keywords': ['prompt', 'engineering', 'in-context', 'few-shot', 'instruction'],
            'difficulty': 'easy'
        },
        
        # Domain-specific queries
        {
            'query': 'medical image segmentation deep learning',
            'type': 'domain',
            'relevant_keywords': ['medical', 'segmentation', 'biomedical', 'U-Net', 'diagnosis'],
            'difficulty': 'medium'
        },
        {
            'query': 'financial time series prediction LSTM',
            'type': 'domain',
            'relevant_keywords': ['financial', 'time series', 'LSTM', 'forecasting', 'stock'],
            'difficulty': 'medium'
        },
        {
            'query': 'autonomous driving perception systems',
            'type': 'domain',
            'relevant_keywords': ['autonomous', 'driving', 'perception', 'LIDAR', 'detection'],
            'difficulty': 'medium'
        },
        {
            'query': 'protein structure prediction AlphaFold',
            'type': 'domain',
            'relevant_keywords': ['protein', 'AlphaFold', 'structure', 'folding', 'biological'],
            'difficulty': 'easy'
        },
        {
            'query': 'quantum machine learning algorithms',
            'type': 'domain',
            'relevant_keywords': ['quantum', 'machine learning', 'qubit', 'variational', 'circuit'],
            'difficulty': 'hard'
        }
    ]
    
    return test_cases


def determine_relevance(paper: Dict, test_case: Dict) -> Tuple[bool, float]:
    """
    Determine if a paper is relevant to a test case query.
    
    Args:
        paper: Paper dictionary with title, abstract, etc.
        test_case: Test case with query and relevant keywords
        
    Returns:
        Tuple of (is_relevant, relevance_score)
    """
    # Combine title and abstract for checking
    paper_text = f"{paper.get('title', '')} {paper.get('abstract', '')}".lower()
    
    # Check keyword matches
    keyword_matches = 0
    total_keywords = len(test_case['relevant_keywords'])
    
    for keyword in test_case['relevant_keywords']:
        if keyword.lower() in paper_text:
            keyword_matches += 1
    
    # Calculate relevance score (0-1)
    if total_keywords > 0:
        relevance_score = keyword_matches / total_keywords
    else:
        relevance_score = 0.0
    
    # Consider a paper relevant if it matches at least 30% of keywords
    # Adjust threshold based on query difficulty
    threshold = {
        'easy': 0.4,
        'medium': 0.3,
        'hard': 0.2
    }.get(test_case.get('difficulty', 'medium'), 0.3)
    
    is_relevant = relevance_score >= threshold
    
    # Boost score for exact query match in title
    if test_case['query'].lower() in paper.get('title', '').lower():
        relevance_score = min(1.0, relevance_score * 1.5)
        is_relevant = True
    
    return is_relevant, relevance_score


def evaluate_search_mode(search_engine: HybridSearchEngine, 
                        test_cases: List[Dict],
                        mode: str,
                        limit: int = 20) -> Dict:
    """
    Evaluate a specific search mode.
    
    Args:
        search_engine: Search engine instance
        test_cases: List of test cases
        mode: Search mode ('dense', 'hybrid', 'reranked')
        limit: Number of results to retrieve
        
    Returns:
        Evaluation results dictionary
    """
    print(f"\n{'='*60}")
    print(f"Evaluating {mode.upper()} search mode...")
    print(f"{'='*60}")
    
    queries = []
    relevant_docs_list = []
    retrieved_docs_list = []
    relevance_scores_list = []
    
    for i, test_case in enumerate(test_cases):
        query = test_case['query']
        queries.append(query)
        
        print(f"\n[{i+1}/{len(test_cases)}] Query: {query}")
        print(f"  Type: {test_case['type']}, Difficulty: {test_case['difficulty']}")
        
        # Perform search based on mode
        if mode == 'dense':
            # Dense search only (semantic)
            results = search_engine.search_semantic(query, limit=limit)
        elif mode == 'hybrid':
            # Hybrid search (dense + sparse)
            results = search_engine.search_hybrid(query, limit=limit)
        elif mode == 'reranked':
            # Hybrid + reranked search
            results = search_engine.search_with_reranking(query, limit=limit)
        else:
            raise ValueError(f"Unknown search mode: {mode}")
        
        # Determine relevant documents and scores
        relevant_docs = set()
        retrieved_docs = []
        relevance_scores = []
        
        for paper in results:
            # Handle different paper formats - could be dict or tuple
            if isinstance(paper, tuple):
                # Extract paper dict from tuple (paper, score)
                paper_dict = paper[0] if len(paper) > 0 else {}
                if isinstance(paper_dict, tuple):
                    # Further nested tuple
                    paper_dict = {'title': paper_dict[1] if len(paper_dict) > 1 else '',
                                 'abstract': paper_dict[2] if len(paper_dict) > 2 else '',
                                 'arxiv_id': paper_dict[0] if len(paper_dict) > 0 else ''}
            else:
                paper_dict = paper
            
            paper_id = paper_dict.get('arxiv_id', paper_dict.get('title', str(paper)[:50]))
            retrieved_docs.append(paper_id)
            
            # Determine relevance
            is_relevant, score = determine_relevance(paper_dict, test_case)
            if is_relevant:
                relevant_docs.add(paper_id)
            relevance_scores.append(score)
        
        # If no relevant documents found in results, create synthetic ones
        # This simulates the case where relevant documents exist but weren't retrieved
        if not relevant_docs and len(retrieved_docs) > 0:
            # Add some synthetic relevant documents that weren't retrieved
            for j in range(min(3, len(test_case['relevant_keywords']))):
                synthetic_id = f"relevant_{query[:20]}_{j}"
                relevant_docs.add(synthetic_id)
        
        relevant_docs_list.append(relevant_docs)
        retrieved_docs_list.append(retrieved_docs)
        relevance_scores_list.append(relevance_scores)
        
        print(f"  Retrieved: {len(retrieved_docs)}, Relevant found: {len(relevant_docs)}")
    
    # Evaluate with metrics
    evaluator = SearchEvaluator()
    results = evaluator.evaluate_batch(
        queries=queries,
        relevant_docs_list=relevant_docs_list,
        retrieved_docs_list=retrieved_docs_list,
        relevance_scores_list=relevance_scores_list,
        k_values=[5, 10, 20]
    )
    
    results['search_mode'] = mode
    results['total_queries'] = len(test_cases)
    
    return results


def print_evaluation_summary(results: Dict):
    """Print a formatted summary of evaluation results."""
    print(f"\n{'='*60}")
    print(f"EVALUATION SUMMARY - {results['search_mode'].upper()}")
    print(f"{'='*60}")
    print(f"Total queries evaluated: {results['num_queries']}")
    print(f"\nAggregate Metrics:")
    print(f"{'-'*40}")
    
    # Print main metrics
    metrics_to_show = ['precision@5', 'precision@10', 'recall@10', 'f1@10', 'ndcg@10', 'map', 'mrr']
    
    for metric in metrics_to_show:
        if metric in results['metrics']:
            value = results['metrics'][metric]
            if isinstance(value, dict):
                print(f"{metric:20s}: {value['mean']:.3f} (±{value['std']:.3f})")
            else:
                print(f"{metric:20s}: {value:.3f}")


def print_comparison_report(comparison: Dict):
    """Print a formatted comparison report."""
    print(f"\n{'='*70}")
    print("SEARCH MODE COMPARISON REPORT")
    print(f"{'='*70}")
    print(f"Methods compared: {', '.join(comparison['methods'])}")
    print(f"\nMetric Winners:")
    print(f"{'-'*50}")
    
    for metric, winner_info in comparison['winners'].items():
        if winner_info['method']:
            print(f"{metric:20s}: {winner_info['method']:15s} (score: {winner_info['score']:.3f})")
    
    if 'overall_winner' in comparison:
        print(f"\n{'='*50}")
        print(f"OVERALL WINNER: {comparison['overall_winner']['method']}")
        print(f"Won {comparison['overall_winner']['metrics_won']} out of {comparison['overall_winner']['total_metrics']} metrics")


def main():
    """Main evaluation function."""
    print("ArXiv Collector Search Quality Evaluation")
    print("="*70)
    
    # Check if database exists
    db_path = "arxiv_papers.db"
    if not os.path.exists(db_path):
        print(f"Error: Database not found at {db_path}")
        print("Please run the scraper first to populate the database.")
        return
    
    # Initialize search engine
    print("\nInitializing search engine...")
    try:
        search_engine = HybridSearchEngine(db_path)
        # Initialize the search engine components
        search_engine.initialize()
        print(f"Search engine initialized successfully.")
    except Exception as e:
        print(f"Error initializing search engine: {e}")
        return
    
    # Create test dataset
    print("\nCreating test dataset...")
    test_cases = create_test_dataset()
    print(f"Created {len(test_cases)} test queries")
    
    # Evaluate different search modes
    method_results = {}
    
    # 1. Dense-only search
    dense_results = evaluate_search_mode(search_engine, test_cases, 'dense')
    method_results['Dense Search'] = dense_results
    print_evaluation_summary(dense_results)
    
    # 2. Hybrid search (dense + sparse)
    hybrid_results = evaluate_search_mode(search_engine, test_cases, 'hybrid')
    method_results['Hybrid Search'] = hybrid_results
    print_evaluation_summary(hybrid_results)
    
    # 3. Hybrid + reranked search
    reranked_results = evaluate_search_mode(search_engine, test_cases, 'reranked')
    method_results['Reranked Search'] = reranked_results
    print_evaluation_summary(reranked_results)
    
    # Compare methods
    print("\n" + "="*70)
    print("Comparing search methods...")
    evaluator = SearchEvaluator()
    comparison = evaluator.compare_methods(method_results)
    print_comparison_report(comparison)
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save individual results
    for method, results in method_results.items():
        filename = f"search_evaluation_{method.replace(' ', '_').lower()}_{timestamp}.json"
        evaluator.save_results(results, filename)
        print(f"\nSaved {method} results to: {filename}")
    
    # Save comparison
    comparison_filename = f"search_comparison_{timestamp}.json"
    with open(comparison_filename, 'w') as f:
        json.dump(comparison, f, indent=2, default=str)
    print(f"Saved comparison report to: {comparison_filename}")
    
    # Create summary report
    summary_filename = f"search_evaluation_summary_{timestamp}.json"
    summary = {
        'timestamp': datetime.now().isoformat(),
        'test_queries': len(test_cases),
        'search_modes_tested': list(method_results.keys()),
        'best_overall': comparison.get('overall_winner', {}),
        'key_findings': {},
        'recommendations': []
    }
    
    # Add key findings
    for metric in ['precision@10', 'recall@10', 'f1@10', 'map', 'mrr']:
        if metric in comparison['winners']:
            summary['key_findings'][metric] = {
                'best_method': comparison['winners'][metric]['method'],
                'best_score': comparison['winners'][metric]['score']
            }
    
    # Add recommendations based on results
    if comparison.get('overall_winner', {}).get('method') == 'Reranked Search':
        summary['recommendations'].append(
            "Reranked search provides the best overall performance. "
            "Consider using it as the default search mode."
        )
    elif comparison.get('overall_winner', {}).get('method') == 'Hybrid Search':
        summary['recommendations'].append(
            "Hybrid search offers good balance between performance and speed. "
            "Consider using it for most use cases."
        )
    else:
        summary['recommendations'].append(
            "Dense search may be sufficient for simple keyword queries. "
            "Consider implementing query classification to route queries."
        )
    
    # Check if reranking provides significant improvement
    if 'Hybrid Search' in method_results and 'Reranked Search' in method_results:
        hybrid_f1 = method_results['Hybrid Search']['metrics'].get('f1@10', {}).get('mean', 0)
        reranked_f1 = method_results['Reranked Search']['metrics'].get('f1@10', {}).get('mean', 0)
        
        improvement = ((reranked_f1 - hybrid_f1) / hybrid_f1 * 100) if hybrid_f1 > 0 else 0
        
        if improvement > 10:
            summary['recommendations'].append(
                f"Reranking provides {improvement:.1f}% improvement in F1@10. "
                f"The computational cost is justified."
            )
        elif improvement > 0:
            summary['recommendations'].append(
                f"Reranking provides {improvement:.1f}% improvement in F1@10. "
                f"Consider using it for important queries only."
            )
        else:
            summary['recommendations'].append(
                "Reranking doesn't provide significant improvement. "
                "Consider optimizing the hybrid search parameters instead."
            )
    
    with open(summary_filename, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Saved evaluation summary to: {summary_filename}")
    
    print("\n" + "="*70)
    print("EVALUATION COMPLETE")
    print("="*70)
    
    # Print final recommendations
    print("\nRecommendations:")
    for i, rec in enumerate(summary['recommendations'], 1):
        print(f"{i}. {rec}")


if __name__ == "__main__":
    main()