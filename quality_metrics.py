"""
Quality Metrics for ArXiv Collector Search System
Comprehensive evaluation metrics for search quality and performance monitoring
Supports Hit@k, nDCG@k, MRR, and comparative analysis across search methods
"""

import logging
import numpy as np
from typing import List, Dict, Any, Tuple, Optional, Set
from dataclasses import dataclass, field
from datetime import datetime
import json
import time
from pathlib import Path
from collections import defaultdict
import statistics

logger = logging.getLogger(__name__)

@dataclass
class QueryResult:
    """Individual query result for evaluation"""
    query: str
    retrieved_ids: List[str]
    relevance_scores: List[float]
    ground_truth_ids: List[str]
    ground_truth_scores: Dict[str, float]  # arxiv_id -> relevance score
    retrieval_time: float
    method: str  # 'dense', 'hybrid', 'reranked'
    
@dataclass
class QualityMetrics:
    """Comprehensive quality metrics for search evaluation"""
    hit_at_1: float = 0.0
    hit_at_3: float = 0.0
    hit_at_5: float = 0.0
    hit_at_10: float = 0.0
    
    ndcg_at_1: float = 0.0
    ndcg_at_3: float = 0.0
    ndcg_at_5: float = 0.0
    ndcg_at_10: float = 0.0
    
    mrr: float = 0.0  # Mean Reciprocal Rank
    map_score: float = 0.0  # Mean Average Precision
    
    precision_at_5: float = 0.0
    precision_at_10: float = 0.0
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    f1_at_10: float = 0.0
    
    avg_retrieval_time: float = 0.0
    p95_retrieval_time: float = 0.0
    p99_retrieval_time: float = 0.0
    
    total_queries: int = 0
    successful_queries: int = 0
    failed_queries: int = 0
    
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary for JSON serialization"""
        return {
            'hit_metrics': {
                'hit@1': round(self.hit_at_1, 4),
                'hit@3': round(self.hit_at_3, 4),
                'hit@5': round(self.hit_at_5, 4),
                'hit@10': round(self.hit_at_10, 4)
            },
            'ndcg_metrics': {
                'ndcg@1': round(self.ndcg_at_1, 4),
                'ndcg@3': round(self.ndcg_at_3, 4),
                'ndcg@5': round(self.ndcg_at_5, 4),
                'ndcg@10': round(self.ndcg_at_10, 4)
            },
            'ranking_metrics': {
                'mrr': round(self.mrr, 4),
                'map': round(self.map_score, 4)
            },
            'precision_recall': {
                'precision@5': round(self.precision_at_5, 4),
                'precision@10': round(self.precision_at_10, 4),
                'recall@5': round(self.recall_at_5, 4),
                'recall@10': round(self.recall_at_10, 4),
                'f1@10': round(self.f1_at_10, 4)
            },
            'performance': {
                'avg_time': round(self.avg_retrieval_time, 3),
                'p95_time': round(self.p95_retrieval_time, 3),
                'p99_time': round(self.p99_retrieval_time, 3)
            },
            'summary': {
                'total_queries': self.total_queries,
                'successful': self.successful_queries,
                'failed': self.failed_queries,
                'success_rate': round(self.successful_queries / max(1, self.total_queries), 4)
            },
            'timestamp': self.timestamp.isoformat()
        }

class SearchQualityEvaluator:
    """
    Comprehensive search quality evaluation system
    Calculates Hit@k, nDCG@k, MRR, and other metrics for search results
    """
    
    def __init__(self, validation_dataset_path: Optional[str] = None):
        """
        Initialize quality evaluator
        
        Args:
            validation_dataset_path: Path to validation dataset JSON file
        """
        self.validation_dataset = None
        if validation_dataset_path:
            self.load_validation_dataset(validation_dataset_path)
        
        self.evaluation_history = []
        self.comparison_results = defaultdict(list)
        
    def load_validation_dataset(self, path: str):
        """Load validation dataset from JSON file"""
        try:
            with open(path, 'r') as f:
                self.validation_dataset = json.load(f)
            logger.info(f"Loaded validation dataset with {len(self.validation_dataset['queries'])} queries")
        except Exception as e:
            logger.error(f"Failed to load validation dataset: {e}")
            self.validation_dataset = None
    
    def calculate_hit_at_k(self, retrieved_ids: List[str], ground_truth_ids: List[str], k: int) -> float:
        """
        Calculate Hit@k metric
        
        Args:
            retrieved_ids: List of retrieved document IDs
            ground_truth_ids: List of relevant document IDs
            k: Top-k cutoff
            
        Returns:
            1.0 if any relevant document in top-k, 0.0 otherwise
        """
        if not ground_truth_ids:
            return 0.0
        
        top_k_retrieved = set(retrieved_ids[:k])
        ground_truth_set = set(ground_truth_ids)
        
        return 1.0 if top_k_retrieved & ground_truth_set else 0.0
    
    def calculate_ndcg_at_k(self, retrieved_ids: List[str], ground_truth_scores: Dict[str, float], k: int) -> float:
        """
        Calculate nDCG@k (Normalized Discounted Cumulative Gain)
        
        Args:
            retrieved_ids: List of retrieved document IDs
            ground_truth_scores: Dictionary mapping document IDs to relevance scores
            k: Top-k cutoff
            
        Returns:
            nDCG@k score between 0 and 1
        """
        if not ground_truth_scores:
            return 0.0
        
        # Calculate DCG@k
        dcg = 0.0
        for i, doc_id in enumerate(retrieved_ids[:k]):
            if doc_id in ground_truth_scores:
                relevance = ground_truth_scores[doc_id]
                # Using log2(i+2) as per standard nDCG formula
                dcg += relevance / np.log2(i + 2)
        
        # Calculate ideal DCG@k
        ideal_scores = sorted(ground_truth_scores.values(), reverse=True)[:k]
        idcg = sum(score / np.log2(i + 2) for i, score in enumerate(ideal_scores))
        
        # Return nDCG
        return dcg / idcg if idcg > 0 else 0.0
    
    def calculate_mrr(self, retrieved_ids: List[str], ground_truth_ids: List[str]) -> float:
        """
        Calculate Reciprocal Rank
        
        Args:
            retrieved_ids: List of retrieved document IDs
            ground_truth_ids: List of relevant document IDs
            
        Returns:
            Reciprocal rank (1/rank of first relevant document)
        """
        if not ground_truth_ids:
            return 0.0
        
        ground_truth_set = set(ground_truth_ids)
        
        for i, doc_id in enumerate(retrieved_ids):
            if doc_id in ground_truth_set:
                return 1.0 / (i + 1)
        
        return 0.0
    
    def calculate_precision_at_k(self, retrieved_ids: List[str], ground_truth_ids: List[str], k: int) -> float:
        """
        Calculate Precision@k
        
        Args:
            retrieved_ids: List of retrieved document IDs
            ground_truth_ids: List of relevant document IDs
            k: Top-k cutoff
            
        Returns:
            Precision@k score
        """
        if not retrieved_ids or not ground_truth_ids:
            return 0.0
        
        top_k_retrieved = set(retrieved_ids[:k])
        ground_truth_set = set(ground_truth_ids)
        
        relevant_retrieved = len(top_k_retrieved & ground_truth_set)
        return relevant_retrieved / k
    
    def calculate_recall_at_k(self, retrieved_ids: List[str], ground_truth_ids: List[str], k: int) -> float:
        """
        Calculate Recall@k
        
        Args:
            retrieved_ids: List of retrieved document IDs
            ground_truth_ids: List of relevant document IDs
            k: Top-k cutoff
            
        Returns:
            Recall@k score
        """
        if not ground_truth_ids:
            return 0.0
        
        top_k_retrieved = set(retrieved_ids[:k])
        ground_truth_set = set(ground_truth_ids)
        
        relevant_retrieved = len(top_k_retrieved & ground_truth_set)
        return relevant_retrieved / len(ground_truth_set)
    
    def calculate_f1_at_k(self, retrieved_ids: List[str], ground_truth_ids: List[str], k: int) -> float:
        """
        Calculate F1@k score
        
        Args:
            retrieved_ids: List of retrieved document IDs
            ground_truth_ids: List of relevant document IDs
            k: Top-k cutoff
            
        Returns:
            F1@k score
        """
        precision = self.calculate_precision_at_k(retrieved_ids, ground_truth_ids, k)
        recall = self.calculate_recall_at_k(retrieved_ids, ground_truth_ids, k)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)
    
    def calculate_average_precision(self, retrieved_ids: List[str], ground_truth_ids: List[str]) -> float:
        """
        Calculate Average Precision for a single query
        
        Args:
            retrieved_ids: List of retrieved document IDs
            ground_truth_ids: List of relevant document IDs
            
        Returns:
            Average precision score
        """
        if not ground_truth_ids:
            return 0.0
        
        ground_truth_set = set(ground_truth_ids)
        precision_sum = 0.0
        relevant_count = 0
        
        for i, doc_id in enumerate(retrieved_ids):
            if doc_id in ground_truth_set:
                relevant_count += 1
                precision_sum += relevant_count / (i + 1)
        
        return precision_sum / len(ground_truth_set) if relevant_count > 0 else 0.0
    
    def evaluate_query_results(self, query_results: List[QueryResult]) -> QualityMetrics:
        """
        Evaluate a set of query results
        
        Args:
            query_results: List of QueryResult objects
            
        Returns:
            QualityMetrics with calculated metrics
        """
        metrics = QualityMetrics()
        
        if not query_results:
            return metrics
        
        # Aggregate metrics
        hit_at_1_scores = []
        hit_at_3_scores = []
        hit_at_5_scores = []
        hit_at_10_scores = []
        
        ndcg_at_1_scores = []
        ndcg_at_3_scores = []
        ndcg_at_5_scores = []
        ndcg_at_10_scores = []
        
        mrr_scores = []
        ap_scores = []
        
        precision_at_5_scores = []
        precision_at_10_scores = []
        recall_at_5_scores = []
        recall_at_10_scores = []
        f1_at_10_scores = []
        
        retrieval_times = []
        
        for result in query_results:
            # Hit@k metrics
            hit_at_1_scores.append(self.calculate_hit_at_k(result.retrieved_ids, result.ground_truth_ids, 1))
            hit_at_3_scores.append(self.calculate_hit_at_k(result.retrieved_ids, result.ground_truth_ids, 3))
            hit_at_5_scores.append(self.calculate_hit_at_k(result.retrieved_ids, result.ground_truth_ids, 5))
            hit_at_10_scores.append(self.calculate_hit_at_k(result.retrieved_ids, result.ground_truth_ids, 10))
            
            # nDCG@k metrics
            ndcg_at_1_scores.append(self.calculate_ndcg_at_k(result.retrieved_ids, result.ground_truth_scores, 1))
            ndcg_at_3_scores.append(self.calculate_ndcg_at_k(result.retrieved_ids, result.ground_truth_scores, 3))
            ndcg_at_5_scores.append(self.calculate_ndcg_at_k(result.retrieved_ids, result.ground_truth_scores, 5))
            ndcg_at_10_scores.append(self.calculate_ndcg_at_k(result.retrieved_ids, result.ground_truth_scores, 10))
            
            # MRR and MAP
            mrr_scores.append(self.calculate_mrr(result.retrieved_ids, result.ground_truth_ids))
            ap_scores.append(self.calculate_average_precision(result.retrieved_ids, result.ground_truth_ids))
            
            # Precision/Recall metrics
            precision_at_5_scores.append(self.calculate_precision_at_k(result.retrieved_ids, result.ground_truth_ids, 5))
            precision_at_10_scores.append(self.calculate_precision_at_k(result.retrieved_ids, result.ground_truth_ids, 10))
            recall_at_5_scores.append(self.calculate_recall_at_k(result.retrieved_ids, result.ground_truth_ids, 5))
            recall_at_10_scores.append(self.calculate_recall_at_k(result.retrieved_ids, result.ground_truth_ids, 10))
            f1_at_10_scores.append(self.calculate_f1_at_k(result.retrieved_ids, result.ground_truth_ids, 10))
            
            # Performance metrics
            retrieval_times.append(result.retrieval_time)
        
        # Calculate averages
        metrics.hit_at_1 = np.mean(hit_at_1_scores)
        metrics.hit_at_3 = np.mean(hit_at_3_scores)
        metrics.hit_at_5 = np.mean(hit_at_5_scores)
        metrics.hit_at_10 = np.mean(hit_at_10_scores)
        
        metrics.ndcg_at_1 = np.mean(ndcg_at_1_scores)
        metrics.ndcg_at_3 = np.mean(ndcg_at_3_scores)
        metrics.ndcg_at_5 = np.mean(ndcg_at_5_scores)
        metrics.ndcg_at_10 = np.mean(ndcg_at_10_scores)
        
        metrics.mrr = np.mean(mrr_scores)
        metrics.map_score = np.mean(ap_scores)
        
        metrics.precision_at_5 = np.mean(precision_at_5_scores)
        metrics.precision_at_10 = np.mean(precision_at_10_scores)
        metrics.recall_at_5 = np.mean(recall_at_5_scores)
        metrics.recall_at_10 = np.mean(recall_at_10_scores)
        metrics.f1_at_10 = np.mean(f1_at_10_scores)
        
        # Performance metrics
        metrics.avg_retrieval_time = np.mean(retrieval_times)
        metrics.p95_retrieval_time = np.percentile(retrieval_times, 95)
        metrics.p99_retrieval_time = np.percentile(retrieval_times, 99)
        
        metrics.total_queries = len(query_results)
        metrics.successful_queries = sum(1 for r in query_results if r.retrieved_ids)
        metrics.failed_queries = metrics.total_queries - metrics.successful_queries
        
        return metrics
    
    def compare_methods(self, results_by_method: Dict[str, List[QueryResult]]) -> Dict[str, Any]:
        """
        Compare different search methods
        
        Args:
            results_by_method: Dictionary mapping method names to query results
            
        Returns:
            Comparison report with metrics for each method
        """
        comparison = {}
        
        for method, results in results_by_method.items():
            metrics = self.evaluate_query_results(results)
            comparison[method] = metrics.to_dict()
        
        # Calculate improvements
        if 'dense' in comparison and 'hybrid' in comparison:
            comparison['hybrid_vs_dense'] = self._calculate_improvement(
                comparison['dense'], comparison['hybrid']
            )
        
        if 'hybrid' in comparison and 'reranked' in comparison:
            comparison['reranked_vs_hybrid'] = self._calculate_improvement(
                comparison['hybrid'], comparison['reranked']
            )
        
        if 'dense' in comparison and 'reranked' in comparison:
            comparison['reranked_vs_dense'] = self._calculate_improvement(
                comparison['dense'], comparison['reranked']
            )
        
        return comparison
    
    def _calculate_improvement(self, baseline: Dict[str, Any], improved: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate percentage improvement between two methods"""
        improvements = {}
        
        # Hit metrics improvements
        for k in [1, 3, 5, 10]:
            baseline_hit = baseline['hit_metrics'][f'hit@{k}']
            improved_hit = improved['hit_metrics'][f'hit@{k}']
            if baseline_hit > 0:
                improvements[f'hit@{k}_improvement'] = round(
                    ((improved_hit - baseline_hit) / baseline_hit) * 100, 2
                )
        
        # nDCG improvements
        for k in [1, 3, 5, 10]:
            baseline_ndcg = baseline['ndcg_metrics'][f'ndcg@{k}']
            improved_ndcg = improved['ndcg_metrics'][f'ndcg@{k}']
            if baseline_ndcg > 0:
                improvements[f'ndcg@{k}_improvement'] = round(
                    ((improved_ndcg - baseline_ndcg) / baseline_ndcg) * 100, 2
                )
        
        # MRR improvement
        baseline_mrr = baseline['ranking_metrics']['mrr']
        improved_mrr = improved['ranking_metrics']['mrr']
        if baseline_mrr > 0:
            improvements['mrr_improvement'] = round(
                ((improved_mrr - baseline_mrr) / baseline_mrr) * 100, 2
            )
        
        # Performance comparison (negative is better for time)
        baseline_time = baseline['performance']['avg_time']
        improved_time = improved['performance']['avg_time']
        if baseline_time > 0:
            improvements['time_change'] = round(
                ((improved_time - baseline_time) / baseline_time) * 100, 2
            )
        
        return improvements
    
    def detect_performance_degradation(self, current_metrics: QualityMetrics, 
                                      baseline_metrics: QualityMetrics,
                                      threshold: float = 0.05) -> Dict[str, Any]:
        """
        Detect performance degradation compared to baseline
        
        Args:
            current_metrics: Current evaluation metrics
            baseline_metrics: Baseline metrics to compare against
            threshold: Degradation threshold (default 5%)
            
        Returns:
            Dictionary with degradation alerts
        """
        degradations = []
        
        # Check Hit@10 degradation
        if baseline_metrics.hit_at_10 > 0:
            hit_degradation = (baseline_metrics.hit_at_10 - current_metrics.hit_at_10) / baseline_metrics.hit_at_10
            if hit_degradation > threshold:
                degradations.append({
                    'metric': 'hit@10',
                    'baseline': baseline_metrics.hit_at_10,
                    'current': current_metrics.hit_at_10,
                    'degradation': round(hit_degradation * 100, 2)
                })
        
        # Check nDCG@10 degradation
        if baseline_metrics.ndcg_at_10 > 0:
            ndcg_degradation = (baseline_metrics.ndcg_at_10 - current_metrics.ndcg_at_10) / baseline_metrics.ndcg_at_10
            if ndcg_degradation > threshold:
                degradations.append({
                    'metric': 'ndcg@10',
                    'baseline': baseline_metrics.ndcg_at_10,
                    'current': current_metrics.ndcg_at_10,
                    'degradation': round(ndcg_degradation * 100, 2)
                })
        
        # Check MRR degradation
        if baseline_metrics.mrr > 0:
            mrr_degradation = (baseline_metrics.mrr - current_metrics.mrr) / baseline_metrics.mrr
            if mrr_degradation > threshold:
                degradations.append({
                    'metric': 'mrr',
                    'baseline': baseline_metrics.mrr,
                    'current': current_metrics.mrr,
                    'degradation': round(mrr_degradation * 100, 2)
                })
        
        # Check latency increase
        if baseline_metrics.p95_retrieval_time > 0:
            time_increase = (current_metrics.p95_retrieval_time - baseline_metrics.p95_retrieval_time) / baseline_metrics.p95_retrieval_time
            if time_increase > threshold:
                degradations.append({
                    'metric': 'p95_latency',
                    'baseline': baseline_metrics.p95_retrieval_time,
                    'current': current_metrics.p95_retrieval_time,
                    'increase': round(time_increase * 100, 2)
                })
        
        return {
            'has_degradation': len(degradations) > 0,
            'degradations': degradations,
            'threshold': threshold
        }
    
    def generate_quality_report(self, metrics: QualityMetrics, output_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate comprehensive quality report
        
        Args:
            metrics: Quality metrics to report
            output_path: Optional path to save report
            
        Returns:
            Quality report dictionary
        """
        report = {
            'summary': {
                'timestamp': datetime.now().isoformat(),
                'overall_quality': self._calculate_overall_quality_score(metrics),
                'performance_grade': self._calculate_performance_grade(metrics)
            },
            'metrics': metrics.to_dict(),
            'targets': {
                'hit@10': {'target': 0.85, 'achieved': metrics.hit_at_10, 'met': metrics.hit_at_10 >= 0.85},
                'ndcg@10': {'target': 0.75, 'achieved': metrics.ndcg_at_10, 'met': metrics.ndcg_at_10 >= 0.75},
                'p95_latency': {'target': 2.0, 'achieved': metrics.p95_retrieval_time, 'met': metrics.p95_retrieval_time <= 2.0},
                'p95_rerank': {'target': 5.0, 'note': 'Measured separately in reranker module'}
            },
            'recommendations': self._generate_recommendations(metrics)
        }
        
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
            logger.info(f"Quality report saved to {output_path}")
        
        return report
    
    def _calculate_overall_quality_score(self, metrics: QualityMetrics) -> float:
        """Calculate overall quality score (0-100)"""
        score = 0.0
        
        # Weight different metrics
        score += metrics.hit_at_10 * 25  # 25 points for Hit@10
        score += metrics.ndcg_at_10 * 25  # 25 points for nDCG@10
        score += metrics.mrr * 20  # 20 points for MRR
        score += metrics.f1_at_10 * 15  # 15 points for F1@10
        
        # Performance component (15 points, inversely proportional to latency)
        if metrics.p95_retrieval_time <= 2.0:
            score += 15
        elif metrics.p95_retrieval_time <= 3.0:
            score += 10
        elif metrics.p95_retrieval_time <= 5.0:
            score += 5
        
        return min(100, score)
    
    def _calculate_performance_grade(self, metrics: QualityMetrics) -> str:
        """Calculate performance grade (A-F)"""
        score = self._calculate_overall_quality_score(metrics)
        
        if score >= 90:
            return 'A'
        elif score >= 80:
            return 'B'
        elif score >= 70:
            return 'C'
        elif score >= 60:
            return 'D'
        else:
            return 'F'
    
    def _generate_recommendations(self, metrics: QualityMetrics) -> List[str]:
        """Generate recommendations based on metrics"""
        recommendations = []
        
        if metrics.hit_at_10 < 0.85:
            recommendations.append(f"Hit@10 ({metrics.hit_at_10:.3f}) below target (0.85). Consider improving embedding quality or increasing candidate pool.")
        
        if metrics.ndcg_at_10 < 0.75:
            recommendations.append(f"nDCG@10 ({metrics.ndcg_at_10:.3f}) below target (0.75). Focus on ranking quality improvements.")
        
        if metrics.mrr < 0.5:
            recommendations.append(f"MRR ({metrics.mrr:.3f}) is low. The best results are not appearing early in rankings.")
        
        if metrics.p95_retrieval_time > 2.0:
            recommendations.append(f"P95 latency ({metrics.p95_retrieval_time:.3f}s) exceeds 2s target. Consider performance optimizations.")
        
        if metrics.precision_at_10 < 0.6:
            recommendations.append(f"Precision@10 ({metrics.precision_at_10:.3f}) is low. Too many irrelevant results in top-10.")
        
        if not recommendations:
            recommendations.append("All metrics meet or exceed targets. System is performing well.")
        
        return recommendations


def test_quality_metrics():
    """Test the quality metrics system"""
    print("🧪 Testing Quality Metrics System")
    
    # Create evaluator
    evaluator = SearchQualityEvaluator()
    
    # Create sample query results
    query_results = [
        QueryResult(
            query="machine learning transformers",
            retrieved_ids=["paper1", "paper2", "paper3", "paper4", "paper5"],
            relevance_scores=[0.9, 0.85, 0.8, 0.75, 0.7],
            ground_truth_ids=["paper1", "paper3", "paper6"],
            ground_truth_scores={"paper1": 1.0, "paper3": 0.8, "paper6": 0.6},
            retrieval_time=0.15,
            method="hybrid"
        ),
        QueryResult(
            query="quantum computing algorithms",
            retrieved_ids=["paper7", "paper8", "paper9", "paper10"],
            relevance_scores=[0.88, 0.82, 0.78, 0.72],
            ground_truth_ids=["paper8", "paper11"],
            ground_truth_scores={"paper8": 1.0, "paper11": 0.7},
            retrieval_time=0.18,
            method="hybrid"
        )
    ]
    
    # Evaluate
    metrics = evaluator.evaluate_query_results(query_results)
    
    print("\n📊 Quality Metrics:")
    print(f"   Hit@10: {metrics.hit_at_10:.3f}")
    print(f"   nDCG@10: {metrics.ndcg_at_10:.3f}")
    print(f"   MRR: {metrics.mrr:.3f}")
    print(f"   P95 Latency: {metrics.p95_retrieval_time:.3f}s")
    
    # Generate report
    report = evaluator.generate_quality_report(metrics)
    print(f"\n📈 Overall Quality Score: {report['summary']['overall_quality']:.1f}/100")
    print(f"   Performance Grade: {report['summary']['performance_grade']}")
    
    print("\n✅ Quality metrics test completed!")
    return True


if __name__ == "__main__":
    test_quality_metrics()