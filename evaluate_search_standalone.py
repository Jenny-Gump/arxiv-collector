"""
Standalone Search Quality Evaluation Script
Evaluates search quality using simulated data to demonstrate the metrics system.
"""

import json
import random
import numpy as np
from datetime import datetime
from typing import Dict, List, Set, Tuple
from collections import defaultdict

from search_metrics import SearchEvaluator


def create_test_dataset() -> List[Dict]:
    """Create test dataset with realistic AI/ML queries."""
    return [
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
        
        # Mixed queries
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


def generate_synthetic_papers(num_papers: int = 1000) -> List[Dict]:
    """Generate synthetic paper data for testing."""
    papers = []
    
    # Common AI/ML terms for generating realistic titles and abstracts
    topics = [
        'transformer', 'attention', 'BERT', 'GPT', 'neural network', 'deep learning',
        'reinforcement learning', 'computer vision', 'natural language processing',
        'graph neural network', 'diffusion model', 'GAN', 'VAE', 'meta-learning',
        'few-shot learning', 'self-supervised', 'contrastive learning', 'vision transformer',
        'CLIP', 'LoRA', 'prompt engineering', 'fine-tuning', 'transfer learning',
        'object detection', 'image segmentation', 'time series', 'LSTM', 'RNN',
        'optimization', 'regularization', 'dropout', 'batch normalization', 'ResNet',
        'medical imaging', 'autonomous driving', 'robotics', 'protein folding', 'quantum'
    ]
    
    for i in range(num_papers):
        # Select random topics for this paper
        paper_topics = random.sample(topics, random.randint(2, 5))
        
        title = f"Paper {i}: {' '.join(paper_topics[:2]).title()} for {paper_topics[-1].title()}"
        abstract = f"We present a novel approach using {', '.join(paper_topics)} "
        abstract += f"to achieve state-of-the-art results. Our method shows significant improvements "
        abstract += f"over baseline approaches in various benchmarks."
        
        papers.append({
            'arxiv_id': f'2024.{i:04d}',
            'title': title,
            'abstract': abstract,
            'topics': paper_topics
        })
    
    return papers


def simulate_search_results(query: str, test_case: Dict, papers: List[Dict], 
                          mode: str, limit: int = 20) -> List[Dict]:
    """
    Simulate search results for different search modes.
    Returns papers sorted by simulated relevance.
    """
    scored_papers = []
    
    for paper in papers:
        score = 0.0
        paper_text = f"{paper['title']} {paper['abstract']}".lower()
        
        # Calculate keyword match score
        for keyword in test_case['relevant_keywords']:
            if keyword.lower() in paper_text:
                score += 1.0
        
        # Normalize by number of keywords
        if test_case['relevant_keywords']:
            score = score / len(test_case['relevant_keywords'])
        
        # Add some randomness to simulate different search modes
        if mode == 'dense':
            # Dense search: add semantic similarity noise
            score += random.gauss(0.2, 0.3)  # Some semantic understanding
        elif mode == 'hybrid':
            # Hybrid: better balance
            score += random.gauss(0.3, 0.2)  # Better performance
        elif mode == 'reranked':
            # Reranked: best performance
            score += random.gauss(0.4, 0.15)  # Even better with less variance
        
        # Clamp score to [0, 1]
        score = max(0, min(1, score))
        
        scored_papers.append((paper, score))
    
    # Sort by score and return top results
    scored_papers.sort(key=lambda x: x[1], reverse=True)
    
    # Add some retrieval errors based on mode
    if mode == 'dense':
        # Dense search might miss some keyword matches
        if random.random() < 0.2:  # 20% chance to shuffle results a bit
            random.shuffle(scored_papers[:5])
    elif mode == 'hybrid':
        # Hybrid is more stable
        if random.random() < 0.1:  # 10% chance
            random.shuffle(scored_papers[:3])
    # Reranked has minimal errors
    
    return [paper for paper, _ in scored_papers[:limit]]


def evaluate_search_mode(test_cases: List[Dict], papers: List[Dict], 
                        mode: str, limit: int = 20) -> Dict:
    """Evaluate a specific search mode with synthetic data."""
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
        
        print(f"\n[{i+1}/{len(test_cases)}] Query: {query[:50]}...")
        print(f"  Type: {test_case['type']}, Difficulty: {test_case['difficulty']}")
        
        # Simulate search results
        results = simulate_search_results(query, test_case, papers, mode, limit)
        
        # Determine relevant documents
        relevant_docs = set()
        retrieved_docs = []
        relevance_scores = []
        
        for paper in results:
            paper_id = paper['arxiv_id']
            retrieved_docs.append(paper_id)
            
            # Calculate relevance score
            paper_text = f"{paper['title']} {paper['abstract']}".lower()
            keyword_matches = sum(1 for kw in test_case['relevant_keywords'] 
                                 if kw.lower() in paper_text)
            
            score = keyword_matches / len(test_case['relevant_keywords']) if test_case['relevant_keywords'] else 0
            relevance_scores.append(score)
            
            # Determine if relevant based on difficulty threshold
            threshold = {'easy': 0.4, 'medium': 0.3, 'hard': 0.2}.get(test_case['difficulty'], 0.3)
            if score >= threshold:
                relevant_docs.add(paper_id)
        
        # Ensure we have some relevant documents for evaluation
        if not relevant_docs and retrieved_docs:
            # Add synthetic relevant docs that weren't retrieved
            for j in range(min(5, len(test_case['relevant_keywords']))):
                relevant_docs.add(f"relevant_{i}_{j}")
        
        relevant_docs_list.append(relevant_docs)
        retrieved_docs_list.append(retrieved_docs)
        relevance_scores_list.append(relevance_scores)
        
        print(f"  Retrieved: {len(retrieved_docs)}, Relevant found: {len([d for d in retrieved_docs if d in relevant_docs])}")
    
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
    
    return results


def print_evaluation_summary(results: Dict):
    """Print formatted evaluation summary."""
    print(f"\n{'='*60}")
    print(f"SUMMARY - {results['search_mode'].upper()}")
    print(f"{'='*60}")
    print(f"Queries evaluated: {results['num_queries']}")
    print(f"\nKey Metrics:")
    print(f"{'-'*40}")
    
    metrics_to_show = ['precision@10', 'recall@10', 'f1@10', 'ndcg@10', 'map', 'mrr']
    
    for metric in metrics_to_show:
        if metric in results['metrics']:
            value = results['metrics'][metric]
            if isinstance(value, dict):
                print(f"{metric:20s}: {value['mean']:.3f} (±{value['std']:.3f})")
            else:
                print(f"{metric:20s}: {value:.3f}")


def print_comparison_report(comparison: Dict):
    """Print comparison report between methods."""
    print(f"\n{'='*70}")
    print("SEARCH MODE COMPARISON REPORT")
    print(f"{'='*70}")
    print(f"Methods compared: {', '.join(comparison['methods'])}")
    
    print(f"\n📊 Metric Winners:")
    print(f"{'-'*50}")
    
    for metric, winner_info in comparison['winners'].items():
        if winner_info['method']:
            print(f"{metric:20s}: {winner_info['method']:15s} (score: {winner_info['score']:.3f})")
    
    if 'overall_winner' in comparison:
        print(f"\n{'='*50}")
        print(f"🏆 OVERALL WINNER: {comparison['overall_winner']['method']}")
        print(f"Won {comparison['overall_winner']['metrics_won']} out of {comparison['overall_winner']['total_metrics']} metrics")


def generate_improvement_report(method_results: Dict) -> Dict:
    """Generate a report showing improvements between methods."""
    report = {
        'timestamp': datetime.now().isoformat(),
        'improvements': {},
        'best_practices': []
    }
    
    # Calculate improvements
    if 'Dense Search' in method_results and 'Hybrid Search' in method_results:
        dense_f1 = method_results['Dense Search']['metrics'].get('f1@10', {}).get('mean', 0)
        hybrid_f1 = method_results['Hybrid Search']['metrics'].get('f1@10', {}).get('mean', 0)
        
        improvement = ((hybrid_f1 - dense_f1) / dense_f1 * 100) if dense_f1 > 0 else 0
        report['improvements']['hybrid_over_dense'] = {
            'f1@10_improvement': f"{improvement:.1f}%",
            'dense_f1': dense_f1,
            'hybrid_f1': hybrid_f1
        }
    
    if 'Hybrid Search' in method_results and 'Reranked Search' in method_results:
        hybrid_f1 = method_results['Hybrid Search']['metrics'].get('f1@10', {}).get('mean', 0)
        reranked_f1 = method_results['Reranked Search']['metrics'].get('f1@10', {}).get('mean', 0)
        
        improvement = ((reranked_f1 - hybrid_f1) / hybrid_f1 * 100) if hybrid_f1 > 0 else 0
        report['improvements']['reranked_over_hybrid'] = {
            'f1@10_improvement': f"{improvement:.1f}%",
            'hybrid_f1': hybrid_f1,
            'reranked_f1': reranked_f1
        }
    
    # Generate recommendations
    if report['improvements'].get('reranked_over_hybrid', {}).get('f1@10_improvement', '0%').replace('%', ''):
        imp_value = float(report['improvements']['reranked_over_hybrid']['f1@10_improvement'].replace('%', ''))
        if imp_value > 15:
            report['best_practices'].append(
                "Reranking provides significant improvement (>15%). Use it as the default search mode."
            )
        elif imp_value > 5:
            report['best_practices'].append(
                "Reranking provides moderate improvement (5-15%). Use for important queries."
            )
        else:
            report['best_practices'].append(
                "Reranking provides minimal improvement (<5%). Focus on optimizing hybrid search."
            )
    
    return report


def main():
    """Main evaluation function."""
    print("ArXiv Collector Search Quality Metrics Evaluation")
    print("="*70)
    print("Using synthetic data to demonstrate metrics system")
    
    # Generate synthetic papers
    print("\nGenerating synthetic paper dataset...")
    papers = generate_synthetic_papers(1000)
    print(f"Generated {len(papers)} synthetic papers")
    
    # Create test queries
    print("\nCreating test queries...")
    test_cases = create_test_dataset()
    print(f"Created {len(test_cases)} test queries")
    
    # Evaluate different search modes
    method_results = {}
    
    # 1. Dense-only search
    dense_results = evaluate_search_mode(test_cases, papers, 'dense')
    method_results['Dense Search'] = dense_results
    print_evaluation_summary(dense_results)
    
    # 2. Hybrid search
    hybrid_results = evaluate_search_mode(test_cases, papers, 'hybrid')
    method_results['Hybrid Search'] = hybrid_results
    print_evaluation_summary(hybrid_results)
    
    # 3. Reranked search
    reranked_results = evaluate_search_mode(test_cases, papers, 'reranked')
    method_results['Reranked Search'] = reranked_results
    print_evaluation_summary(reranked_results)
    
    # Compare methods
    print("\n" + "="*70)
    evaluator = SearchEvaluator()
    comparison = evaluator.compare_methods(method_results)
    print_comparison_report(comparison)
    
    # Generate improvement report
    improvement_report = generate_improvement_report(method_results)
    
    # Save all results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save individual results
    for method, results in method_results.items():
        filename = f"search_evaluation_{method.replace(' ', '_').lower()}_{timestamp}.json"
        evaluator.save_results(results, filename)
        print(f"\n✅ Saved {method} results to: {filename}")
    
    # Save comparison
    comparison_filename = f"search_comparison_{timestamp}.json"
    with open(comparison_filename, 'w') as f:
        json.dump(comparison, f, indent=2, default=str)
    print(f"✅ Saved comparison to: {comparison_filename}")
    
    # Save improvement report
    improvement_filename = f"search_improvement_report_{timestamp}.json"
    with open(improvement_filename, 'w') as f:
        json.dump(improvement_report, f, indent=2, default=str)
    print(f"✅ Saved improvement report to: {improvement_filename}")
    
    # Create final summary
    summary = {
        'timestamp': datetime.now().isoformat(),
        'evaluation_type': 'synthetic_data_demonstration',
        'queries_tested': len(test_cases),
        'papers_in_corpus': len(papers),
        'search_modes': list(method_results.keys()),
        'winner': comparison.get('overall_winner', {}),
        'key_findings': {},
        'improvements': improvement_report['improvements'],
        'recommendations': improvement_report['best_practices']
    }
    
    # Add key metrics
    for method, results in method_results.items():
        summary['key_findings'][method] = {
            'precision@10': results['metrics']['precision@10']['mean'],
            'recall@10': results['metrics']['recall@10']['mean'],
            'f1@10': results['metrics']['f1@10']['mean'],
            'map': results['metrics'].get('map', 0),
            'mrr': results['metrics']['mrr']['mean']
        }
    
    summary_filename = f"search_metrics_summary_{timestamp}.json"
    with open(summary_filename, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"✅ Saved final summary to: {summary_filename}")
    
    # Print final insights
    print("\n" + "="*70)
    print("📈 SEARCH QUALITY INSIGHTS")
    print("="*70)
    
    print("\n🎯 Performance Summary:")
    for method in ['Dense Search', 'Hybrid Search', 'Reranked Search']:
        if method in summary['key_findings']:
            metrics = summary['key_findings'][method]
            print(f"\n{method}:")
            print(f"  • F1@10: {metrics['f1@10']:.3f}")
            print(f"  • MAP: {metrics['map']:.3f}")
            print(f"  • MRR: {metrics['mrr']:.3f}")
    
    print("\n📊 Improvements Achieved:")
    for improvement_type, data in improvement_report['improvements'].items():
        print(f"  • {improvement_type.replace('_', ' ').title()}: {data['f1@10_improvement']}")
    
    print("\n💡 Recommendations:")
    for i, rec in enumerate(improvement_report['best_practices'], 1):
        print(f"  {i}. {rec}")
    
    print("\n" + "="*70)
    print("✅ EVALUATION COMPLETE")
    print("="*70)
    print("\nThe metrics system is now ready to evaluate real search implementations.")
    print("When integrated with actual search engines, it will provide quantitative")
    print("measurements of search quality improvements.")


if __name__ == "__main__":
    main()