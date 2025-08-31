#!/usr/bin/env python3
"""
Simple Monitoring Dashboard for ArXiv Collector
Provides real-time visualization of system metrics and SLO compliance
"""

import sys
import time
import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Any, Optional
import argparse

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from monitoring.monitoring_integration import MonitoringIntegration
from monitoring.slo_tracker import SLOTracker

class MonitoringDashboard:
    """
    Simple text-based monitoring dashboard
    """
    
    def __init__(self, refresh_interval: int = 5):
        """
        Initialize dashboard
        
        Args:
            refresh_interval: Refresh interval in seconds
        """
        self.refresh_interval = refresh_interval
        self.monitor = None
        self.running = False
        
    def start(self, validation_dataset_path: Optional[str] = None):
        """Start the dashboard"""
        print("🚀 Starting ArXiv Collector Monitoring Dashboard")
        print("=" * 80)
        
        # Initialize monitoring
        self.monitor = MonitoringIntegration(
            validation_dataset_path=validation_dataset_path,
            enable_real_time=True
        )
        
        self.running = True
        
        try:
            while self.running:
                self.display_dashboard()
                time.sleep(self.refresh_interval)
        except KeyboardInterrupt:
            print("\n\n👋 Dashboard stopped by user")
            self.stop()
    
    def display_dashboard(self):
        """Display the dashboard"""
        # Clear screen (works on Unix-like systems)
        print("\033[2J\033[H")
        
        # Get dashboard data
        dashboard = self.monitor.get_monitoring_dashboard()
        
        # Header
        print("🎯 ArXiv Collector Monitoring Dashboard")
        print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)
        
        # Summary Statistics
        summary = dashboard['summary']
        print("\n📊 Summary Statistics")
        print("-" * 40)
        print(f"Total Searches:     {summary['total_searches']:,}")
        print(f"Total Reranks:      {summary['total_reranks']:,}")
        print(f"Recent Searches:    {summary['recent_searches']:,}")
        print(f"Avg Quality Score:  {summary['avg_quality_score']:.4f}")
        print(f"Avg Latency:        {summary['avg_latency']:.3f}s")
        
        # SLO Status
        slo_status = dashboard['slo_status']
        if 'slo_compliance' in slo_status:
            print("\n🎯 SLO Compliance")
            print("-" * 40)
            
            for slo_name, status in slo_status['slo_compliance'].items():
                indicator = "✅" if status['compliant'] else "❌"
                print(f"{indicator} {slo_name:20s} Current: {status['current']:.3f} | Target: {status['target']:.3f}")
        
        # Performance Metrics
        if 'performance' in slo_status:
            perf = slo_status['performance']
            print("\n⚡ Performance Metrics")
            print("-" * 40)
            print(f"Search P95:         {perf.get('search_p95', 0):.3f}s")
            print(f"Search P99:         {perf.get('search_p99', 0):.3f}s")
            print(f"Rerank P95:         {perf.get('rerank_p95', 0):.3f}s")
            print(f"Rerank P99:         {perf.get('rerank_p99', 0):.3f}s")
            print(f"Throughput:         {perf.get('throughput', 0):.2f} queries/sec")
        
        # Quality Metrics
        if 'quality' in slo_status:
            quality = slo_status['quality']
            print("\n📈 Quality Metrics")
            print("-" * 40)
            print(f"Hit@10:             {quality.get('hit_at_10', 0):.4f}")
            print(f"nDCG@10:            {quality.get('ndcg_at_10', 0):.4f}")
        
        # Recent Trends
        print("\n📉 Recent Trends")
        print("-" * 40)
        if 'recent_quality' in dashboard:
            quality_trend = dashboard['recent_quality'].get('trend', 'unknown')
            quality_icon = {"improving": "📈", "stable": "➡️", "degrading": "📉"}.get(quality_trend, "❓")
            print(f"Quality Trend:      {quality_icon} {quality_trend}")
        
        if 'recent_performance' in dashboard:
            perf_trend = dashboard['recent_performance'].get('trend', 'unknown')
            perf_icon = {"improving": "📈", "stable": "➡️", "degrading": "📉"}.get(perf_trend, "❓")
            print(f"Performance Trend:  {perf_icon} {perf_trend}")
        
        # Health Status
        health = dashboard.get('health_status', 'unknown')
        health_icon = {
            'healthy': '💚',
            'warning': '💛',
            'critical': '❤️',
            'unknown': '❓'
        }.get(health, '❓')
        print(f"\nSystem Health:      {health_icon} {health.upper()}")
        
        # Recent Alerts
        if 'alerts' in dashboard and dashboard['alerts']:
            print("\n⚠️  Recent Alerts")
            print("-" * 40)
            for alert in dashboard['alerts'][:5]:  # Show last 5 alerts
                severity_icon = {
                    'info': 'ℹ️',
                    'warning': '⚠️',
                    'error': '❌',
                    'critical': '🚨'
                }.get(alert.get('severity', 'info'), '❓')
                
                print(f"{severity_icon} [{alert.get('slo', 'unknown')}] {alert.get('message', 'No message')}")
                print(f"   Current: {alert.get('current', 0):.3f} | Target: {alert.get('target', 0):.3f}")
        
        print("\n" + "=" * 80)
        print(f"Press Ctrl+C to exit | Refreshing every {self.refresh_interval} seconds")
    
    def stop(self):
        """Stop the dashboard"""
        self.running = False
        if self.monitor:
            self.monitor.shutdown()

def run_batch_test(monitor: MonitoringIntegration):
    """Run a batch test with simulated searches"""
    print("\n🧪 Running batch test with simulated searches...")
    
    from hybrid_search import SearchResult, SearchMetrics
    import random
    
    # Simulate 50 searches with varying performance
    for i in range(50):
        # Vary performance
        base_latency = 0.15 if i < 40 else 2.5  # Simulate some slow searches
        
        mock_results = [
            SearchResult(
                arxiv_id=f"paper{j}",
                title=f"Test Paper {j}",
                abstract=f"Abstract {j}",
                authors=[f"Author {j}"],
                categories=["cs.LG"],
                published_date="2024-01-01",
                pdf_url="",
                abs_url="",
                final_score=0.95 - j * 0.05
            )
            for j in range(10)
        ]
        
        mock_metrics = SearchMetrics(
            total_time=base_latency + random.uniform(-0.05, 0.1),
            embedding_time=0.05,
            search_time=0.10,
            fusion_time=0.03,
            rerank_time=0.02 if i % 2 == 0 else 0.5,
            filter_time=0.01,
            candidates_count=50,
            results_count=10
        )
        
        # Monitor search
        monitor.monitor_search(
            search_instance=None,
            query=f"test query {i}",
            results=mock_results,
            metrics=mock_metrics,
            ground_truth={
                'ids': [f"paper{j}" for j in range(3)],
                'scores': {f"paper{j}": 1.0 - j * 0.2 for j in range(3)}
            }
        )
        
        # Add some quality variations
        hit_at_10 = 0.88 if i < 35 else 0.72
        ndcg_at_10 = 0.78 if i < 35 else 0.65
        monitor.slo_tracker.record_quality_metric(hit_at_10, ndcg_at_10)
        
        if (i + 1) % 10 == 0:
            print(f"   Processed {i + 1} searches...")
    
    print("✅ Batch test completed!")
    
    # Show final dashboard
    dashboard = monitor.get_monitoring_dashboard()
    print("\n📊 Final Dashboard Summary:")
    print(f"   Total Searches: {dashboard['summary']['total_searches']}")
    print(f"   System Health: {dashboard['health_status']}")
    print(f"   Alerts Generated: {len(dashboard.get('alerts', []))}")
    
    # Export report
    report_path = monitor.export_report("/tmp")
    print(f"\n💾 Full report exported to: {report_path}")

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='ArXiv Collector Monitoring Dashboard')
    parser.add_argument('--mode', choices=['dashboard', 'test'], default='dashboard',
                       help='Run mode: dashboard for live monitoring, test for batch test')
    parser.add_argument('--refresh', type=int, default=5,
                       help='Dashboard refresh interval in seconds')
    parser.add_argument('--validation-dataset', type=str,
                       help='Path to validation dataset JSON')
    
    args = parser.parse_args()
    
    if args.mode == 'dashboard':
        # Run live dashboard
        dashboard = MonitoringDashboard(refresh_interval=args.refresh)
        dashboard.start(validation_dataset_path=args.validation_dataset)
    else:
        # Run batch test
        validation_path = args.validation_dataset
        if not validation_path:
            validation_path = Path(__file__).parent.parent / "validation_dataset.json"
            if validation_path.exists():
                validation_path = str(validation_path)
            else:
                validation_path = None
        
        monitor = MonitoringIntegration(
            validation_dataset_path=validation_path,
            enable_real_time=True
        )
        
        run_batch_test(monitor)
        
        monitor.shutdown()

if __name__ == "__main__":
    main()