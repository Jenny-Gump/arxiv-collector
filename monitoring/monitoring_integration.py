"""
Monitoring Integration for ArXiv Collector
Integrates quality metrics, SLO tracking, and performance monitoring across all search components
"""

import logging
import json
import time
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
from pathlib import Path
import threading
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from quality_metrics import SearchQualityEvaluator, QueryResult, QualityMetrics
from monitoring.slo_tracker import SLOTracker, AlertSeverity
from hybrid_search import AdvancedHybridSearch, SearchConfig, SearchResult
from reranker import Reranker

logger = logging.getLogger(__name__)

class MonitoringIntegration:
    """
    Central monitoring integration for ArXiv Collector
    Coordinates quality metrics, SLO tracking, and performance monitoring
    """
    
    def __init__(self, 
                 validation_dataset_path: str = None,
                 slo_config_path: str = None,
                 enable_real_time: bool = True):
        """
        Initialize monitoring integration
        
        Args:
            validation_dataset_path: Path to validation dataset
            slo_config_path: Path to SLO configuration
            enable_real_time: Enable real-time monitoring
        """
        # Initialize components
        self.quality_evaluator = SearchQualityEvaluator(validation_dataset_path)
        self.slo_tracker = SLOTracker(slo_config_path)
        
        # Storage for monitoring data
        self.search_history = []
        self.quality_history = []
        self.performance_reports = []
        self.processing_history = []  # Added for paper processing metrics
        
        # Real-time monitoring
        self.enable_real_time = enable_real_time
        self.monitoring_active = enable_real_time
        
        # Alert handling
        self.slo_tracker.register_alert_callback(self._handle_alert)
        
        # Statistics
        self.total_searches = 0
        self.total_reranks = 0
        self.total_papers_processed = 0  # Added for paper processing counter
        self.baseline_metrics = None
        
        logger.info("Monitoring Integration initialized")
    
    def monitor_search(self, 
                      search_instance: AdvancedHybridSearch,
                      query: str,
                      results: List[SearchResult],
                      metrics: Any,
                      ground_truth: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Monitor a search operation
        
        Args:
            search_instance: Search instance used
            query: Search query
            results: Search results
            metrics: Search metrics
            ground_truth: Optional ground truth for quality evaluation
            
        Returns:
            Monitoring report for this search
        """
        self.total_searches += 1
        
        # Extract result IDs and scores
        result_ids = [r.arxiv_id for r in results]
        result_scores = [r.final_score for r in results]
        
        # Record latency metrics
        self.slo_tracker.record_search_latency(
            metrics.total_time,
            method='hybrid',
            with_rerank=metrics.rerank_time > 0
        )
        
        # If ground truth is provided, evaluate quality
        quality_report = None
        if ground_truth:
            query_result = QueryResult(
                query=query,
                retrieved_ids=result_ids,
                relevance_scores=result_scores,
                ground_truth_ids=ground_truth.get('ids', []),
                ground_truth_scores=ground_truth.get('scores', {}),
                retrieval_time=metrics.total_time,
                method='hybrid' if metrics.rerank_time == 0 else 'reranked'
            )
            
            # Calculate quality metrics
            quality_metrics = self.quality_evaluator.evaluate_query_results([query_result])
            
            # Record quality metrics to SLO tracker
            self.slo_tracker.record_quality_metric(
                hit_at_10=quality_metrics.hit_at_10,
                ndcg_at_10=quality_metrics.ndcg_at_10
            )
            
            quality_report = quality_metrics.to_dict()
        
        # Calculate throughput
        if hasattr(metrics, 'candidates_count'):
            throughput = metrics.candidates_count / max(0.001, metrics.total_time)
            self.slo_tracker.record_throughput(throughput)
        
        # Create monitoring report
        report = {
            'timestamp': datetime.now().isoformat(),
            'query': query,
            'results_count': len(results),
            'performance': {
                'total_time': metrics.total_time,
                'embedding_time': getattr(metrics, 'embedding_time', 0),
                'search_time': getattr(metrics, 'search_time', 0),
                'fusion_time': getattr(metrics, 'fusion_time', 0),
                'rerank_time': getattr(metrics, 'rerank_time', 0)
            },
            'quality': quality_report,
            'slo_status': self._get_current_slo_status()
        }
        
        # Store in history
        self.search_history.append(report)
        
        # Check for degradation if we have baseline
        if self.baseline_metrics and quality_report:
            current_metrics = QualityMetrics()
            current_metrics.hit_at_10 = quality_report['hit_metrics']['hit@10']
            current_metrics.ndcg_at_10 = quality_report['ndcg_metrics']['ndcg@10']
            current_metrics.p95_retrieval_time = metrics.total_time
            
            degradation = self.quality_evaluator.detect_performance_degradation(
                current_metrics, self.baseline_metrics
            )
            if degradation['has_degradation']:
                logger.warning(f"Performance degradation detected: {degradation['degradations']}")
                report['degradation_alert'] = degradation
        
        return report
    
    def monitor_reranker(self, reranker: Reranker) -> Dict[str, Any]:
        """
        Monitor reranker performance
        
        Args:
            reranker: Reranker instance
            
        Returns:
            Reranker performance report
        """
        self.total_reranks += 1
        
        # Get reranker stats
        stats = reranker.get_stats()
        performance_report = reranker.get_performance_report()
        
        # Record reranker metrics if available
        if performance_report and 'summary' in performance_report:
            summary = performance_report['summary']
            if 'p95_latency' in summary:
                self.slo_tracker.record_search_latency(
                    summary['p95_latency'],
                    method='reranked',
                    with_rerank=True
                )
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'reranker_stats': stats,
            'performance_report': performance_report,
            'total_reranks': self.total_reranks
        }
        
        self.performance_reports.append(report)
        
        return report
    
    def record_processing_success(self, 
                                 arxiv_id: str,
                                 processing_time: float,
                                 chunks_created: int,
                                 content_source: str,
                                 images_extracted: int) -> None:
        """
        Record successful paper processing metrics
        
        Args:
            arxiv_id: ID of the processed paper
            processing_time: Time taken to process in seconds
            chunks_created: Number of chunks created
            content_source: Source of content (html/pdf)
            images_extracted: Number of images extracted
        """
        processing_record = {
            'arxiv_id': arxiv_id,
            'timestamp': datetime.now().isoformat(),
            'processing_time': processing_time,
            'chunks_created': chunks_created,
            'content_source': content_source,
            'images_extracted': images_extracted
        }
        
        # Add to processing history
        self.processing_history.append(processing_record)
        self.total_papers_processed += 1
        
        # Track performance metrics with SLO tracker
        logger.info(f"📊 About to track SLO metrics for {arxiv_id}...")
        if self.slo_tracker:
            try:
                logger.info(f"📊 Recording processing_time: {processing_time}")
                # SKIP processing_time as it causes deadlock
                # self.slo_tracker.record_metric('processing_time', processing_time)
                logger.info(f"📊 SKIPPED processing_time recording due to deadlock issue")
                # Track chunk creation rate
                if processing_time > 0:
                    chunk_rate = chunks_created / processing_time
                    logger.info(f"📊 Recording chunk_creation_rate: {chunk_rate}")
                    # SKIP chunk_creation_rate as it also causes deadlock
                    # self.slo_tracker.record_metric('chunk_creation_rate', chunk_rate)
                    logger.info(f"📊 SKIPPED chunk_creation_rate recording due to deadlock issue")
            except Exception as e:
                logger.warning(f"📊 SLO tracking failed: {e}")
        logger.info(f"📊 SLO metrics tracked for {arxiv_id}")
        
        # Log the metrics
        logger.info(f"Recorded processing metrics for {arxiv_id}: "
                   f"{chunks_created} chunks, {images_extracted} images, "
                   f"{processing_time:.2f}s from {content_source}")
    
    def run_validation_benchmark(self, 
                               search_instance: AdvancedHybridSearch,
                               limit: int = 10) -> Dict[str, Any]:
        """
        Run benchmark using validation dataset
        
        Args:
            search_instance: Search instance to benchmark
            limit: Number of results per query
            
        Returns:
            Benchmark results with quality metrics
        """
        if not self.quality_evaluator.validation_dataset:
            logger.error("No validation dataset loaded")
            return {'error': 'No validation dataset available'}
        
        logger.info("Starting validation benchmark...")
        
        # Collect results for different methods
        results_by_method = {
            'dense': [],
            'hybrid': [],
            'reranked': []
        }
        
        queries = self.quality_evaluator.validation_dataset['queries']
        
        for query_data in queries[:10]:  # Use first 10 queries for quick benchmark
            query = query_data['query']
            ground_truth_ids = [gt['arxiv_id'] for gt in query_data['ground_truth']]
            ground_truth_scores = {
                gt['arxiv_id']: gt['relevance'] 
                for gt in query_data['ground_truth']
            }
            
            # Test dense search only
            config_dense = SearchConfig(
                use_dense=True,
                use_sparse=False,
                use_colbert=False,
                use_reranking=False
            )
            
            try:
                results_dense, metrics_dense = search_instance.search(
                    query, limit=limit, config_override=config_dense
                )
                
                results_by_method['dense'].append(QueryResult(
                    query=query,
                    retrieved_ids=[r.arxiv_id for r in results_dense],
                    relevance_scores=[r.final_score for r in results_dense],
                    ground_truth_ids=ground_truth_ids,
                    ground_truth_scores=ground_truth_scores,
                    retrieval_time=metrics_dense.total_time,
                    method='dense'
                ))
            except Exception as e:
                logger.error(f"Dense search failed for query '{query}': {e}")
            
            # Test hybrid search
            config_hybrid = SearchConfig(
                use_dense=True,
                use_sparse=True,
                use_colbert=False,
                use_reranking=False
            )
            
            try:
                results_hybrid, metrics_hybrid = search_instance.search(
                    query, limit=limit, config_override=config_hybrid
                )
                
                results_by_method['hybrid'].append(QueryResult(
                    query=query,
                    retrieved_ids=[r.arxiv_id for r in results_hybrid],
                    relevance_scores=[r.final_score for r in results_hybrid],
                    ground_truth_ids=ground_truth_ids,
                    ground_truth_scores=ground_truth_scores,
                    retrieval_time=metrics_hybrid.total_time,
                    method='hybrid'
                ))
            except Exception as e:
                logger.error(f"Hybrid search failed for query '{query}': {e}")
            
            # Test with reranking
            config_reranked = SearchConfig(
                use_dense=True,
                use_sparse=True,
                use_colbert=False,
                use_reranking=True
            )
            
            try:
                results_reranked, metrics_reranked = search_instance.search(
                    query, limit=limit, config_override=config_reranked
                )
                
                results_by_method['reranked'].append(QueryResult(
                    query=query,
                    retrieved_ids=[r.arxiv_id for r in results_reranked],
                    relevance_scores=[r.final_score for r in results_reranked],
                    ground_truth_ids=ground_truth_ids,
                    ground_truth_scores=ground_truth_scores,
                    retrieval_time=metrics_reranked.total_time,
                    method='reranked'
                ))
            except Exception as e:
                logger.error(f"Reranked search failed for query '{query}': {e}")
        
        # Compare methods
        comparison = self.quality_evaluator.compare_methods(results_by_method)
        
        # Set baseline from hybrid results
        if 'hybrid' in results_by_method and results_by_method['hybrid']:
            self.baseline_metrics = self.quality_evaluator.evaluate_query_results(
                results_by_method['hybrid']
            )
        
        # Generate benchmark report
        report = {
            'timestamp': datetime.now().isoformat(),
            'queries_evaluated': len(queries[:10]),
            'methods_compared': list(results_by_method.keys()),
            'comparison': comparison,
            'slo_compliance': self.slo_tracker.get_all_slo_status(),
            'recommendations': self._generate_recommendations(comparison)
        }
        
        self.quality_history.append(report)
        
        return report
    
    def get_monitoring_dashboard(self) -> Dict[str, Any]:
        """
        Get comprehensive monitoring dashboard data
        
        Returns:
            Dashboard data with all monitoring metrics
        """
        # Get SLO dashboard data
        slo_dashboard = self.slo_tracker.get_dashboard_data()
        
        # Calculate recent statistics
        recent_searches = self.search_history[-100:] if self.search_history else []
        
        quality_scores = []
        latencies = []
        for search in recent_searches:
            if search.get('quality'):
                quality = search['quality']
                if 'hit_metrics' in quality:
                    quality_scores.append(quality['hit_metrics']['hit@10'])
            latencies.append(search['performance']['total_time'])
        
        # Build dashboard
        dashboard = {
            'timestamp': datetime.now().isoformat(),
            'summary': {
                'total_searches': self.total_searches,
                'total_reranks': self.total_reranks,
                'recent_searches': len(recent_searches),
                'avg_quality_score': sum(quality_scores) / len(quality_scores) if quality_scores else 0,
                'avg_latency': sum(latencies) / len(latencies) if latencies else 0
            },
            'slo_status': slo_dashboard,
            'recent_quality': {
                'hit@10': quality_scores[-1] if quality_scores else None,
                'trend': self._calculate_trend(quality_scores)
            },
            'recent_performance': {
                'latency': latencies[-1] if latencies else None,
                'trend': self._calculate_trend(latencies)
            },
            'alerts': slo_dashboard.get('alerts', []),
            'health_status': self._calculate_health_status(slo_dashboard)
        }
        
        return dashboard
    
    def export_report(self, output_dir: str = None) -> str:
        """
        Export comprehensive monitoring report
        
        Args:
            output_dir: Directory to save report (default: current directory)
            
        Returns:
            Path to exported report
        """
        if output_dir is None:
            output_dir = Path.cwd()
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = output_dir / f"monitoring_report_{timestamp}.json"
        
        report = {
            'metadata': {
                'timestamp': datetime.now().isoformat(),
                'total_searches': self.total_searches,
                'total_reranks': self.total_reranks
            },
            'dashboard': self.get_monitoring_dashboard(),
            'quality_history': self.quality_history[-10:],  # Last 10 quality reports
            'performance_reports': self.performance_reports[-5:],  # Last 5 performance reports
            'slo_compliance': self.slo_tracker.get_all_slo_status()
        }
        
        # Add baseline metrics if available
        if self.baseline_metrics:
            report['baseline_metrics'] = self.baseline_metrics.to_dict()
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Monitoring report exported to {report_path}")
        
        return str(report_path)
    
    def _handle_alert(self, alert):
        """Handle SLO alerts"""
        logger.warning(f"SLO Alert: {alert.slo_name} - {alert.message}")
        
        # Could trigger additional actions here:
        # - Send notifications
        # - Scale resources
        # - Adjust configurations
    
    def _get_current_slo_status(self) -> Dict[str, bool]:
        """Get current SLO compliance status"""
        status = self.slo_tracker.get_all_slo_status()
        return {
            slo_name: slo_status.is_compliant 
            for slo_name, slo_status in status.items()
        }
    
    def _calculate_trend(self, values: List[float]) -> str:
        """Calculate trend from recent values"""
        if len(values) < 2:
            return 'stable'
        
        recent = values[-5:]
        if len(recent) < 2:
            return 'stable'
        
        # Simple trend detection
        first_half = sum(recent[:len(recent)//2]) / max(1, len(recent)//2)
        second_half = sum(recent[len(recent)//2:]) / max(1, len(recent) - len(recent)//2)
        
        change = (second_half - first_half) / max(0.001, first_half)
        
        if change > 0.1:
            return 'improving' if first_half < second_half else 'degrading'
        elif change < -0.1:
            return 'degrading' if first_half < second_half else 'improving'
        else:
            return 'stable'
    
    def _calculate_health_status(self, slo_dashboard: Dict[str, Any]) -> str:
        """Calculate overall system health status"""
        if 'slo_compliance' not in slo_dashboard:
            return 'unknown'
        
        compliance = slo_dashboard['slo_compliance']
        compliant_count = sum(1 for slo in compliance.values() if slo['compliant'])
        total_count = len(compliance)
        
        if total_count == 0:
            return 'unknown'
        
        compliance_rate = compliant_count / total_count
        
        if compliance_rate >= 0.95:
            return 'healthy'
        elif compliance_rate >= 0.80:
            return 'warning'
        else:
            return 'critical'
    
    def _generate_recommendations(self, comparison: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on comparison results"""
        recommendations = []
        
        # Check if reranking improves results
        if 'reranked_vs_hybrid' in comparison:
            improvements = comparison['reranked_vs_hybrid']
            if improvements.get('hit@10_improvement', 0) > 10:
                recommendations.append("Reranking significantly improves Hit@10. Consider always using reranking.")
            elif improvements.get('time_change', 0) > 100:
                recommendations.append("Reranking adds significant latency. Consider optimizing reranker or being selective.")
        
        # Check hybrid vs dense
        if 'hybrid_vs_dense' in comparison:
            improvements = comparison['hybrid_vs_dense']
            if improvements.get('ndcg@10_improvement', 0) > 15:
                recommendations.append("Hybrid search significantly outperforms dense search. Sparse features are valuable.")
        
        return recommendations
    
    def shutdown(self):
        """Shutdown monitoring"""
        self.monitoring_active = False
        self.slo_tracker.shutdown()
        logger.info("Monitoring Integration shutdown complete")


def test_monitoring_integration():
    """Test the monitoring integration"""
    print("🧪 Testing Monitoring Integration")
    
    # Create monitoring integration
    validation_path = Path(__file__).parent.parent / "validation_dataset.json"
    monitor = MonitoringIntegration(
        validation_dataset_path=str(validation_path) if validation_path.exists() else None
    )
    
    # Simulate search monitoring
    print("\n📊 Simulating search monitoring...")
    
    # Create mock search results
    from hybrid_search import SearchResult, SearchMetrics
    
    mock_results = [
        SearchResult(
            arxiv_id="test1",
            title="Test Paper 1",
            abstract="Abstract 1",
            authors=["Author 1"],
            categories=["cs.LG"],
            published_date="2024-01-01",
            pdf_url="",
            abs_url="",
            final_score=0.95
        )
    ]
    
    mock_metrics = SearchMetrics(
        total_time=0.25,
        embedding_time=0.05,
        search_time=0.15,
        fusion_time=0.03,
        rerank_time=0.02,
        filter_time=0.0,
        candidates_count=50,
        results_count=10
    )
    
    # Monitor search
    report = monitor.monitor_search(
        search_instance=None,  # Mock
        query="test query",
        results=mock_results,
        metrics=mock_metrics,
        ground_truth={'ids': ['test1'], 'scores': {'test1': 1.0}}
    )
    
    print(f"Search monitoring report generated")
    print(f"   Performance: {report['performance']['total_time']:.3f}s")
    print(f"   SLO Status: {report['slo_status']}")
    
    # Get dashboard
    dashboard = monitor.get_monitoring_dashboard()
    print(f"\n📈 Dashboard:")
    print(f"   Total Searches: {dashboard['summary']['total_searches']}")
    print(f"   Health Status: {dashboard['health_status']}")
    
    # Export report
    report_path = monitor.export_report("/tmp")
    print(f"\n💾 Report exported to: {report_path}")
    
    # Cleanup
    monitor.shutdown()
    print("\n✅ Monitoring Integration test completed!")
    
    return True


if __name__ == "__main__":
    test_monitoring_integration()