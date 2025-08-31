"""
Search Quality Metrics Evaluator for ArXiv Collector
Implements standard information retrieval metrics for evaluating search performance.
"""

import numpy as np
from typing import List, Set, Dict, Tuple, Optional
from collections import defaultdict
import json
from datetime import datetime


class SearchEvaluator:
    """Evaluates search quality using standard IR metrics."""
    
    def __init__(self):
        """Initialize the search evaluator."""
        self.results_history = []
    
    def calculate_precision_at_k(self, relevant_docs: Set[str], retrieved_docs: List[str], k: int) -> float:
        """
        Calculate Precision@K metric.
        
        Args:
            relevant_docs: Set of relevant document IDs
            retrieved_docs: Ordered list of retrieved document IDs
            k: Number of top results to consider
            
        Returns:
            Precision@K score (0-1)
        """
        if k <= 0 or not retrieved_docs:
            return 0.0
        
        top_k = retrieved_docs[:k]
        relevant_in_top_k = sum(1 for doc in top_k if doc in relevant_docs)
        
        return relevant_in_top_k / k
    
    def calculate_recall_at_k(self, relevant_docs: Set[str], retrieved_docs: List[str], k: int) -> float:
        """
        Calculate Recall@K metric.
        
        Args:
            relevant_docs: Set of relevant document IDs
            retrieved_docs: Ordered list of retrieved document IDs
            k: Number of top results to consider
            
        Returns:
            Recall@K score (0-1)
        """
        if not relevant_docs or k <= 0:
            return 0.0
        
        top_k = retrieved_docs[:k]
        relevant_in_top_k = sum(1 for doc in top_k if doc in relevant_docs)
        
        return relevant_in_top_k / len(relevant_docs)
    
    def calculate_f1_at_k(self, relevant_docs: Set[str], retrieved_docs: List[str], k: int) -> float:
        """
        Calculate F1@K metric (harmonic mean of precision and recall).
        
        Args:
            relevant_docs: Set of relevant document IDs
            retrieved_docs: Ordered list of retrieved document IDs
            k: Number of top results to consider
            
        Returns:
            F1@K score (0-1)
        """
        precision = self.calculate_precision_at_k(relevant_docs, retrieved_docs, k)
        recall = self.calculate_recall_at_k(relevant_docs, retrieved_docs, k)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)
    
    def calculate_ndcg_at_k(self, relevance_scores: List[float], k: int) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain at K.
        
        Args:
            relevance_scores: List of relevance scores for retrieved documents (higher is better)
            k: Number of top results to consider
            
        Returns:
            NDCG@K score (0-1)
        """
        if not relevance_scores or k <= 0:
            return 0.0
        
        # Calculate DCG@K
        dcg = 0.0
        for i, score in enumerate(relevance_scores[:k]):
            # Using log2(i+2) as per standard NDCG formula (position starts at 1)
            dcg += score / np.log2(i + 2)
        
        # Calculate ideal DCG@K (perfect ranking)
        ideal_scores = sorted(relevance_scores, reverse=True)[:k]
        idcg = 0.0
        for i, score in enumerate(ideal_scores):
            idcg += score / np.log2(i + 2)
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    def calculate_mrr(self, relevant_docs: Set[str], retrieved_docs: List[str]) -> float:
        """
        Calculate Mean Reciprocal Rank for a single query.
        
        Args:
            relevant_docs: Set of relevant document IDs
            retrieved_docs: Ordered list of retrieved document IDs
            
        Returns:
            Reciprocal rank score (0-1)
        """
        if not relevant_docs or not retrieved_docs:
            return 0.0
        
        for rank, doc in enumerate(retrieved_docs, 1):
            if doc in relevant_docs:
                return 1.0 / rank
        
        return 0.0
    
    def calculate_map(self, relevant_docs_list: List[Set[str]], 
                     retrieved_docs_list: List[List[str]]) -> float:
        """
        Calculate Mean Average Precision across multiple queries.
        
        Args:
            relevant_docs_list: List of relevant document sets for each query
            retrieved_docs_list: List of retrieved document lists for each query
            
        Returns:
            MAP score (0-1)
        """
        if not relevant_docs_list or not retrieved_docs_list:
            return 0.0
        
        if len(relevant_docs_list) != len(retrieved_docs_list):
            raise ValueError("Number of queries must match between relevant and retrieved lists")
        
        ap_scores = []
        
        for relevant_docs, retrieved_docs in zip(relevant_docs_list, retrieved_docs_list):
            if not relevant_docs:
                continue
            
            # Calculate Average Precision for this query
            precisions = []
            relevant_found = 0
            
            for rank, doc in enumerate(retrieved_docs, 1):
                if doc in relevant_docs:
                    relevant_found += 1
                    precision_at_rank = relevant_found / rank
                    precisions.append(precision_at_rank)
            
            # Average Precision for this query
            if precisions:
                ap = sum(precisions) / len(relevant_docs)
            else:
                ap = 0.0
            
            ap_scores.append(ap)
        
        if not ap_scores:
            return 0.0
        
        return sum(ap_scores) / len(ap_scores)
    
    def evaluate_batch(self, queries: List[str], 
                      relevant_docs_list: List[Set[str]], 
                      retrieved_docs_list: List[List[str]],
                      relevance_scores_list: Optional[List[List[float]]] = None,
                      k_values: List[int] = [5, 10, 20]) -> Dict:
        """
        Evaluate a batch of queries with multiple metrics.
        
        Args:
            queries: List of query strings
            relevant_docs_list: List of relevant document sets for each query
            retrieved_docs_list: List of retrieved document lists for each query
            relevance_scores_list: Optional list of relevance scores for NDCG calculation
            k_values: List of k values to evaluate at
            
        Returns:
            Dictionary containing all metric results
        """
        if len(queries) != len(relevant_docs_list) or len(queries) != len(retrieved_docs_list):
            raise ValueError("All input lists must have the same length")
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'num_queries': len(queries),
            'metrics': defaultdict(dict),
            'per_query': []
        }
        
        # Calculate per-query metrics
        for i, (query, relevant, retrieved) in enumerate(
            zip(queries, relevant_docs_list, retrieved_docs_list)
        ):
            query_metrics = {
                'query': query,
                'num_relevant': len(relevant),
                'num_retrieved': len(retrieved),
                'metrics': {}
            }
            
            # Calculate metrics at different k values
            for k in k_values:
                query_metrics['metrics'][f'precision@{k}'] = self.calculate_precision_at_k(
                    relevant, retrieved, k
                )
                query_metrics['metrics'][f'recall@{k}'] = self.calculate_recall_at_k(
                    relevant, retrieved, k
                )
                query_metrics['metrics'][f'f1@{k}'] = self.calculate_f1_at_k(
                    relevant, retrieved, k
                )
                
                # Calculate NDCG if relevance scores are provided
                if relevance_scores_list and i < len(relevance_scores_list):
                    query_metrics['metrics'][f'ndcg@{k}'] = self.calculate_ndcg_at_k(
                        relevance_scores_list[i], k
                    )
            
            # Calculate MRR
            query_metrics['metrics']['mrr'] = self.calculate_mrr(relevant, retrieved)
            
            results['per_query'].append(query_metrics)
        
        # Calculate aggregate metrics
        for k in k_values:
            precision_scores = [q['metrics'][f'precision@{k}'] for q in results['per_query']]
            recall_scores = [q['metrics'][f'recall@{k}'] for q in results['per_query']]
            f1_scores = [q['metrics'][f'f1@{k}'] for q in results['per_query']]
            
            results['metrics'][f'precision@{k}'] = {
                'mean': np.mean(precision_scores),
                'std': np.std(precision_scores),
                'min': np.min(precision_scores),
                'max': np.max(precision_scores)
            }
            
            results['metrics'][f'recall@{k}'] = {
                'mean': np.mean(recall_scores),
                'std': np.std(recall_scores),
                'min': np.min(recall_scores),
                'max': np.max(recall_scores)
            }
            
            results['metrics'][f'f1@{k}'] = {
                'mean': np.mean(f1_scores),
                'std': np.std(f1_scores),
                'min': np.min(f1_scores),
                'max': np.max(f1_scores)
            }
            
            if relevance_scores_list:
                ndcg_scores = [q['metrics'].get(f'ndcg@{k}', 0) for q in results['per_query']]
                results['metrics'][f'ndcg@{k}'] = {
                    'mean': np.mean(ndcg_scores),
                    'std': np.std(ndcg_scores),
                    'min': np.min(ndcg_scores),
                    'max': np.max(ndcg_scores)
                }
        
        # Calculate MAP
        results['metrics']['map'] = self.calculate_map(relevant_docs_list, retrieved_docs_list)
        
        # Calculate mean MRR
        mrr_scores = [q['metrics']['mrr'] for q in results['per_query']]
        results['metrics']['mrr'] = {
            'mean': np.mean(mrr_scores),
            'std': np.std(mrr_scores),
            'min': np.min(mrr_scores),
            'max': np.max(mrr_scores)
        }
        
        # Store results in history
        self.results_history.append(results)
        
        return results
    
    def compare_methods(self, method_results: Dict[str, Dict]) -> Dict:
        """
        Compare results from different search methods.
        
        Args:
            method_results: Dictionary mapping method names to their evaluation results
            
        Returns:
            Comparison summary with winner for each metric
        """
        comparison = {
            'timestamp': datetime.now().isoformat(),
            'methods': list(method_results.keys()),
            'comparison': {},
            'winners': {}
        }
        
        # Extract all metrics
        all_metrics = set()
        for results in method_results.values():
            all_metrics.update(results['metrics'].keys())
        
        # Compare each metric
        for metric in all_metrics:
            comparison['comparison'][metric] = {}
            best_score = -1
            best_method = None
            
            for method, results in method_results.items():
                if metric in results['metrics']:
                    value = results['metrics'][metric]
                    
                    # Handle different metric formats
                    if isinstance(value, dict):
                        score = value.get('mean', 0)
                        comparison['comparison'][metric][method] = value
                    else:
                        score = value
                        comparison['comparison'][metric][method] = score
                    
                    # Track best performer
                    if score > best_score:
                        best_score = score
                        best_method = method
            
            comparison['winners'][metric] = {
                'method': best_method,
                'score': best_score
            }
        
        # Determine overall winner (method that wins most metrics)
        method_wins = defaultdict(int)
        for winner_info in comparison['winners'].values():
            if winner_info['method']:
                method_wins[winner_info['method']] += 1
        
        if method_wins:
            overall_winner = max(method_wins.items(), key=lambda x: x[1])
            comparison['overall_winner'] = {
                'method': overall_winner[0],
                'metrics_won': overall_winner[1],
                'total_metrics': len(comparison['winners'])
            }
        
        return comparison
    
    def save_results(self, results: Dict, filename: str):
        """Save evaluation results to JSON file."""
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2, default=str)
    
    def load_results(self, filename: str) -> Dict:
        """Load evaluation results from JSON file."""
        with open(filename, 'r') as f:
            return json.load(f)