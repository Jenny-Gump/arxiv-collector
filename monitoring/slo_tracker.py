"""
SLO (Service Level Objective) Tracker for ArXiv Collector
Real-time monitoring of performance targets and quality metrics
Tracks P95 latencies, quality scores, and generates alerts for degradation
"""

import logging
import time
import json
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from pathlib import Path
from collections import deque
import threading
import statistics
import numpy as np
from enum import Enum

logger = logging.getLogger(__name__)

class AlertSeverity(Enum):
    """Alert severity levels"""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"

@dataclass
class SLODefinition:
    """Service Level Objective definition"""
    name: str
    target_value: float
    threshold: float  # Threshold for alerting
    metric_type: str  # 'latency', 'quality', 'throughput'
    comparison: str  # 'less_than', 'greater_than'
    description: str
    
    def is_violated(self, current_value: float) -> bool:
        """Check if SLO is violated"""
        if self.comparison == 'less_than':
            return current_value > self.threshold
        else:  # greater_than
            return current_value < self.threshold

@dataclass
class PerformanceMetric:
    """Individual performance metric"""
    timestamp: datetime
    metric_name: str
    value: float
    method: str  # 'dense', 'hybrid', 'reranked'
    query_id: Optional[str] = None
    
@dataclass
class Alert:
    """Performance alert"""
    timestamp: datetime
    severity: AlertSeverity
    slo_name: str
    message: str
    current_value: float
    target_value: float
    action_required: str

@dataclass
class SLOStatus:
    """Current SLO compliance status"""
    slo_name: str
    is_compliant: bool
    current_value: float
    target_value: float
    samples_count: int
    violation_rate: float
    last_updated: datetime

class SLOTracker:
    """
    Service Level Objective tracking and monitoring system
    Tracks performance metrics, detects violations, and generates alerts
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize SLO tracker
        
        Args:
            config_path: Path to SLO configuration file
        """
        # Define standard SLOs
        self.slos = self._initialize_slos()
        
        # Metrics storage (rolling windows)
        self.metrics_window_size = 1000
        self.metrics = {
            'search_latency': deque(maxlen=self.metrics_window_size),
            'search_rerank_latency': deque(maxlen=self.metrics_window_size),
            'hit_at_10': deque(maxlen=self.metrics_window_size),
            'ndcg_at_10': deque(maxlen=self.metrics_window_size),
            'throughput': deque(maxlen=self.metrics_window_size)
        }
        
        # Alert management
        self.alerts = deque(maxlen=100)
        self.alert_callbacks = []
        
        # Status tracking
        self.last_status_update = datetime.now()
        self.status_update_interval = timedelta(seconds=60)
        
        # Thread safety
        self.lock = threading.Lock()
        
        # Load custom config if provided
        if config_path:
            self.load_config(config_path)
        
        # Start monitoring thread
        self.monitoring_active = True
        self.monitoring_thread = threading.Thread(target=self._monitoring_loop, daemon=True)
        self.monitoring_thread.start()
        
        logger.info(f"SLO Tracker initialized with {len(self.slos)} SLOs")
    
    def _initialize_slos(self) -> Dict[str, SLODefinition]:
        """Initialize standard SLO definitions"""
        return {
            'search_p95': SLODefinition(
                name='search_p95',
                target_value=2.0,
                threshold=2.5,
                metric_type='latency',
                comparison='less_than',
                description='Search P95 latency ≤ 2 seconds'
            ),
            'search_rerank_p95': SLODefinition(
                name='search_rerank_p95',
                target_value=5.0,
                threshold=6.0,
                metric_type='latency',
                comparison='less_than',
                description='Search+Rerank P95 latency ≤ 5 seconds'
            ),
            'hit_at_10': SLODefinition(
                name='hit_at_10',
                target_value=0.85,
                threshold=0.80,
                metric_type='quality',
                comparison='greater_than',
                description='Hit@10 > 0.85'
            ),
            'ndcg_at_10': SLODefinition(
                name='ndcg_at_10',
                target_value=0.75,
                threshold=0.70,
                metric_type='quality',
                comparison='greater_than',
                description='nDCG@10 > 0.75'
            ),
            'throughput': SLODefinition(
                name='throughput',
                target_value=10.0,
                threshold=5.0,
                metric_type='throughput',
                comparison='greater_than',
                description='Throughput > 10 queries/second'
            )
        }
    
    def record_metric(self, metric_name: str, value: float, 
                     method: str = 'unknown', query_id: Optional[str] = None):
        """
        Record a performance metric
        
        Args:
            metric_name: Name of the metric
            value: Metric value
            method: Search method used
            query_id: Optional query identifier
        """
        with self.lock:
            metric = PerformanceMetric(
                timestamp=datetime.now(),
                metric_name=metric_name,
                value=value,
                method=method,
                query_id=query_id
            )
            
            # Store in appropriate bucket
            if metric_name in self.metrics:
                self.metrics[metric_name].append(metric)
            
            # Check for SLO violations
            self._check_violations(metric_name)
    
    def record_search_latency(self, latency: float, method: str = 'hybrid', 
                            with_rerank: bool = False):
        """
        Record search latency
        
        Args:
            latency: Search latency in seconds
            method: Search method used
            with_rerank: Whether reranking was applied
        """
        metric_name = 'search_rerank_latency' if with_rerank else 'search_latency'
        self.record_metric(metric_name, latency, method)
    
    def record_quality_metric(self, hit_at_10: float, ndcg_at_10: float):
        """
        Record quality metrics
        
        Args:
            hit_at_10: Hit@10 score
            ndcg_at_10: nDCG@10 score
        """
        self.record_metric('hit_at_10', hit_at_10)
        self.record_metric('ndcg_at_10', ndcg_at_10)
    
    def record_throughput(self, queries_per_second: float):
        """
        Record throughput metric
        
        Args:
            queries_per_second: Current throughput
        """
        self.record_metric('throughput', queries_per_second)
    
    def get_percentile(self, metric_name: str, percentile: float) -> Optional[float]:
        """
        Get percentile value for a metric
        
        Args:
            metric_name: Name of the metric
            percentile: Percentile to calculate (0-100)
            
        Returns:
            Percentile value or None if insufficient data
        """
        with self.lock:
            if metric_name not in self.metrics or not self.metrics[metric_name]:
                return None
            
            values = [m.value for m in self.metrics[metric_name]]
            return np.percentile(values, percentile)
    
    def get_slo_status(self, slo_name: str) -> Optional[SLOStatus]:
        """
        Get current status for a specific SLO
        
        Args:
            slo_name: Name of the SLO
            
        Returns:
            SLOStatus object or None if SLO not found
        """
        if slo_name not in self.slos:
            return None
        
        slo = self.slos[slo_name]
        
        with self.lock:
            # Calculate current value based on SLO type
            if slo.metric_type == 'latency':
                if 'search_p95' in slo_name:
                    metric_name = 'search_latency'
                else:
                    metric_name = 'search_rerank_latency'
                current_value = self.get_percentile(metric_name, 95) or 0.0
                samples = len(self.metrics.get(metric_name, []))
            elif slo.metric_type == 'quality':
                metric_name = slo_name  # hit_at_10 or ndcg_at_10
                if metric_name in self.metrics and self.metrics[metric_name]:
                    current_value = statistics.mean([m.value for m in self.metrics[metric_name]])
                    samples = len(self.metrics[metric_name])
                else:
                    current_value = 0.0
                    samples = 0
            else:  # throughput
                if 'throughput' in self.metrics and self.metrics['throughput']:
                    current_value = statistics.mean([m.value for m in self.metrics['throughput']])
                    samples = len(self.metrics['throughput'])
                else:
                    current_value = 0.0
                    samples = 0
            
            # Calculate violation rate
            violation_rate = self._calculate_violation_rate(slo_name)
            
            return SLOStatus(
                slo_name=slo_name,
                is_compliant=not slo.is_violated(current_value),
                current_value=current_value,
                target_value=slo.target_value,
                samples_count=samples,
                violation_rate=violation_rate,
                last_updated=datetime.now()
            )
    
    def get_all_slo_status(self) -> Dict[str, SLOStatus]:
        """Get status for all SLOs"""
        status = {}
        for slo_name in self.slos:
            slo_status = self.get_slo_status(slo_name)
            if slo_status:
                status[slo_name] = slo_status
        return status
    
    def _check_violations(self, metric_name: str):
        """Check for SLO violations and generate alerts"""
        # Map metric names to SLOs
        slo_mapping = {
            'search_latency': 'search_p95',
            'search_rerank_latency': 'search_rerank_p95',
            'hit_at_10': 'hit_at_10',
            'ndcg_at_10': 'ndcg_at_10',
            'throughput': 'throughput'
        }
        
        if metric_name not in slo_mapping:
            return
        
        slo_name = slo_mapping[metric_name]
        slo_status = self.get_slo_status(slo_name)
        
        if slo_status and not slo_status.is_compliant:
            self._generate_alert(slo_name, slo_status)
    
    def _generate_alert(self, slo_name: str, status: SLOStatus):
        """Generate alert for SLO violation"""
        slo = self.slos[slo_name]
        
        # Determine severity based on violation magnitude
        if slo.metric_type == 'latency':
            violation_pct = (status.current_value - slo.target_value) / slo.target_value
        else:
            violation_pct = (slo.target_value - status.current_value) / slo.target_value
        
        if violation_pct > 0.5:
            severity = AlertSeverity.CRITICAL
        elif violation_pct > 0.25:
            severity = AlertSeverity.ERROR
        elif violation_pct > 0.1:
            severity = AlertSeverity.WARNING
        else:
            severity = AlertSeverity.INFO
        
        # Generate action recommendations
        action = self._get_recommended_action(slo_name, status)
        
        alert = Alert(
            timestamp=datetime.now(),
            severity=severity,
            slo_name=slo_name,
            message=f"SLO violation: {slo.description}",
            current_value=status.current_value,
            target_value=slo.target_value,
            action_required=action
        )
        
        with self.lock:
            self.alerts.append(alert)
        
        # Trigger callbacks
        for callback in self.alert_callbacks:
            try:
                callback(alert)
            except Exception as e:
                logger.error(f"Alert callback failed: {e}")
        
        logger.warning(f"SLO Alert [{severity.value}]: {alert.message} - Current: {status.current_value:.3f}, Target: {slo.target_value:.3f}")
    
    def _get_recommended_action(self, slo_name: str, status: SLOStatus) -> str:
        """Get recommended action for SLO violation"""
        actions = {
            'search_p95': "Consider: 1) Reduce candidate_limit, 2) Disable ColBERT search, 3) Increase cache size",
            'search_rerank_p95': "Consider: 1) Reduce max_input_docs for reranker, 2) Optimize batch size, 3) Enable GPU if available",
            'hit_at_10': "Consider: 1) Improve embedding quality, 2) Increase candidate pool, 3) Tune fusion weights",
            'ndcg_at_10': "Consider: 1) Improve reranker model, 2) Adjust score thresholds, 3) Review ground truth data",
            'throughput': "Consider: 1) Enable parallel search, 2) Optimize database queries, 3) Scale infrastructure"
        }
        return actions.get(slo_name, "Review system configuration and performance")
    
    def _calculate_violation_rate(self, slo_name: str) -> float:
        """Calculate violation rate for an SLO"""
        slo = self.slos[slo_name]
        
        # Map SLO to metric
        if 'search_p95' in slo_name:
            metric_name = 'search_latency'
        elif 'search_rerank_p95' in slo_name:
            metric_name = 'search_rerank_latency'
        else:
            metric_name = slo_name
        
        with self.lock:
            if metric_name not in self.metrics or not self.metrics[metric_name]:
                return 0.0
            
            metrics = self.metrics[metric_name]
            violations = sum(1 for m in metrics if slo.is_violated(m.value))
            return violations / len(metrics)
    
    def _monitoring_loop(self):
        """Background monitoring loop"""
        while self.monitoring_active:
            try:
                # Periodic status check
                if datetime.now() - self.last_status_update > self.status_update_interval:
                    self._perform_status_check()
                    self.last_status_update = datetime.now()
                
                time.sleep(10)  # Check every 10 seconds
                
            except Exception as e:
                logger.error(f"Monitoring loop error: {e}")
    
    def _perform_status_check(self):
        """Perform periodic status check"""
        all_status = self.get_all_slo_status()
        
        # Log summary
        compliant_count = sum(1 for s in all_status.values() if s.is_compliant)
        total_count = len(all_status)
        
        logger.info(f"SLO Status: {compliant_count}/{total_count} compliant")
        
        # Check for sustained violations
        for slo_name, status in all_status.items():
            if not status.is_compliant and status.violation_rate > 0.1:
                logger.warning(f"Sustained SLO violation: {slo_name} - Violation rate: {status.violation_rate:.2%}")
    
    def register_alert_callback(self, callback):
        """Register callback for alerts"""
        self.alert_callbacks.append(callback)
    
    def get_dashboard_data(self) -> Dict[str, Any]:
        """Get data for monitoring dashboard"""
        with self.lock:
            # Calculate current metrics
            search_p95 = self.get_percentile('search_latency', 95) or 0.0
            search_p99 = self.get_percentile('search_latency', 99) or 0.0
            rerank_p95 = self.get_percentile('search_rerank_latency', 95) or 0.0
            rerank_p99 = self.get_percentile('search_rerank_latency', 99) or 0.0
            
            # Quality metrics averages
            hit_at_10_avg = 0.0
            if 'hit_at_10' in self.metrics and self.metrics['hit_at_10']:
                hit_at_10_avg = statistics.mean([m.value for m in self.metrics['hit_at_10']])
            
            ndcg_at_10_avg = 0.0
            if 'ndcg_at_10' in self.metrics and self.metrics['ndcg_at_10']:
                ndcg_at_10_avg = statistics.mean([m.value for m in self.metrics['ndcg_at_10']])
            
            # Throughput
            throughput_avg = 0.0
            if 'throughput' in self.metrics and self.metrics['throughput']:
                throughput_avg = statistics.mean([m.value for m in self.metrics['throughput']])
            
            # Recent alerts
            recent_alerts = list(self.alerts)[-10:]  # Last 10 alerts
            
            return {
                'timestamp': datetime.now().isoformat(),
                'performance': {
                    'search_p95': round(search_p95, 3),
                    'search_p99': round(search_p99, 3),
                    'rerank_p95': round(rerank_p95, 3),
                    'rerank_p99': round(rerank_p99, 3),
                    'throughput': round(throughput_avg, 2)
                },
                'quality': {
                    'hit_at_10': round(hit_at_10_avg, 4),
                    'ndcg_at_10': round(ndcg_at_10_avg, 4)
                },
                'slo_compliance': {
                    slo_name: {
                        'compliant': status.is_compliant,
                        'current': round(status.current_value, 3),
                        'target': status.target_value,
                        'violation_rate': round(status.violation_rate, 3)
                    }
                    for slo_name, status in self.get_all_slo_status().items()
                },
                'alerts': [
                    {
                        'timestamp': alert.timestamp.isoformat(),
                        'severity': alert.severity.value,
                        'slo': alert.slo_name,
                        'message': alert.message,
                        'current': round(alert.current_value, 3),
                        'target': alert.target_value
                    }
                    for alert in recent_alerts
                ],
                'metrics_count': {
                    name: len(metrics) for name, metrics in self.metrics.items()
                }
            }
    
    def export_metrics(self, output_path: str):
        """Export metrics to JSON file"""
        dashboard_data = self.get_dashboard_data()
        
        with open(output_path, 'w') as f:
            json.dump(dashboard_data, f, indent=2)
        
        logger.info(f"Metrics exported to {output_path}")
    
    def load_config(self, config_path: str):
        """Load SLO configuration from file"""
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            # Update SLO definitions
            for slo_config in config.get('slos', []):
                slo = SLODefinition(**slo_config)
                self.slos[slo.name] = slo
            
            logger.info(f"Loaded SLO configuration from {config_path}")
            
        except Exception as e:
            logger.error(f"Failed to load SLO config: {e}")
    
    def shutdown(self):
        """Shutdown monitoring"""
        self.monitoring_active = False
        if self.monitoring_thread.is_alive():
            self.monitoring_thread.join(timeout=5)
        logger.info("SLO Tracker shutdown complete")


def test_slo_tracker():
    """Test the SLO tracking system"""
    print("🧪 Testing SLO Tracker")
    
    # Create tracker
    tracker = SLOTracker()
    
    # Simulate some metrics
    print("\n📊 Recording sample metrics...")
    
    # Good performance
    for _ in range(5):
        tracker.record_search_latency(0.15, method='hybrid')
        tracker.record_search_latency(0.45, method='hybrid', with_rerank=True)
        tracker.record_quality_metric(hit_at_10=0.88, ndcg_at_10=0.78)
        tracker.record_throughput(12.5)
    
    # Some violations
    for _ in range(3):
        tracker.record_search_latency(3.5, method='hybrid')  # Violation
        tracker.record_search_latency(7.2, method='hybrid', with_rerank=True)  # Violation
        tracker.record_quality_metric(hit_at_10=0.72, ndcg_at_10=0.65)  # Violation
        tracker.record_throughput(3.2)  # Violation
    
    time.sleep(1)  # Let monitoring thread process
    
    # Get status
    print("\n📈 SLO Status:")
    for slo_name, status in tracker.get_all_slo_status().items():
        print(f"   {slo_name}:")
        print(f"      Compliant: {status.is_compliant}")
        print(f"      Current: {status.current_value:.3f}")
        print(f"      Target: {status.target_value:.3f}")
        print(f"      Violation Rate: {status.violation_rate:.2%}")
    
    # Get dashboard data
    dashboard = tracker.get_dashboard_data()
    print(f"\n📊 Dashboard Summary:")
    print(f"   Search P95: {dashboard['performance']['search_p95']}s")
    print(f"   Quality Hit@10: {dashboard['quality']['hit_at_10']}")
    print(f"   Alerts: {len(dashboard['alerts'])} recent alerts")
    
    # Export metrics
    export_path = "/tmp/slo_metrics_test.json"
    tracker.export_metrics(export_path)
    print(f"\n💾 Metrics exported to {export_path}")
    
    # Cleanup
    tracker.shutdown()
    print("\n✅ SLO Tracker test completed!")
    
    return True


if __name__ == "__main__":
    test_slo_tracker()