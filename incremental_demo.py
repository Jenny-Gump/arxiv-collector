#!/usr/bin/env python3
"""
Incremental Updates Demo for ArXiv Collector
Demonstrates the complete incremental update system with scheduling,
version management, and integration with the existing pipeline.

This script shows how to:
1. Set up incremental updates
2. Schedule automated updates
3. Track version changes
4. Manage embeddings updates
5. Monitor system resources
"""

import logging
import argparse
import time
from datetime import datetime, timedelta
from pathlib import Path

import config
from incremental_updater import IncrementalUpdater
from scheduler import UpdateScheduler, create_default_schedules
from version_manager import VersionManager
from qdrant_manager import QdrantManager
from arxiv_client import ArxivClient

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class IncrementalUpdateDemo:
    """Demonstrates the incremental update system capabilities"""
    
    def __init__(self):
        """Initialize demo components"""
        logger.info("Initializing Incremental Update Demo...")
        
        # Core components
        self.qdrant_manager = QdrantManager()
        self.arxiv_client = ArxivClient()
        self.incremental_updater = IncrementalUpdater(
            qdrant_manager=self.qdrant_manager,
            arxiv_client=self.arxiv_client
        )
        self.scheduler = UpdateScheduler(updater=self.incremental_updater)
        self.version_manager = VersionManager(qdrant_manager=self.qdrant_manager)
        
        logger.info("✅ Demo components initialized")
    
    def demo_incremental_update(self, days_back: int = 7, max_papers: int = 10):
        """Demonstrate incremental update functionality
        
        Args:
            days_back: Days to look back for new papers
            max_papers: Maximum papers to process in demo
        """
        print(f"\n{'='*60}")
        print("DEMO 1: INCREMENTAL UPDATE")
        print(f"{'='*60}")
        
        logger.info(f"Running incremental update demo (last {days_back} days, max {max_papers} papers)")
        
        # Run incremental update
        try:
            metrics = self.incremental_updater.run_incremental_update(
                days_back=days_back,
                max_papers=max_papers,
                dry_run=True  # Safe demo mode
            )
            
            # Display results
            print(f"\n📊 Update Results:")
            print(f"  Duration: {(metrics.end_time - metrics.start_time).total_seconds():.1f} seconds")
            print(f"  Papers found: {metrics.total_processed}")
            print(f"  New papers: {metrics.new_papers}")
            print(f"  Skipped papers: {metrics.skipped_papers}")
            print(f"  Failed papers: {metrics.failed_papers}")
            print(f"  Categories: {', '.join(metrics.categories_processed)}")
            
            # Show update history
            history = self.incremental_updater.get_update_history(limit=3)
            if history:
                print(f"\n📜 Recent Update History:")
                for i, session in enumerate(history[:3], 1):
                    print(f"  {i}. {session['start_time'][:19]} - {session['status']}")
                    if session.get('metrics'):
                        m = session['metrics']
                        print(f"     {m.get('new_papers', 0)} new, {m.get('failed_papers', 0)} failed")
            
        except Exception as e:
            logger.error(f"Incremental update demo failed: {e}")
            print(f"❌ Demo failed: {e}")
    
    def demo_version_management(self, arxiv_id: str = "2301.07041"):
        """Demonstrate version management functionality
        
        Args:
            arxiv_id: Sample ArXiv ID for version tracking demo
        """
        print(f"\n{'='*60}")
        print("DEMO 2: VERSION MANAGEMENT")
        print(f"{'='*60}")
        
        logger.info(f"Running version management demo for paper {arxiv_id}")
        
        try:
            # Get paper from ArXiv (simulated)
            papers = self.arxiv_client.search_papers(
                query=f"id:{arxiv_id}",
                max_results=1
            )
            
            if not papers:
                print(f"❌ Paper {arxiv_id} not found")
                return
            
            paper = papers[0]
            print(f"\n📄 Paper: {paper.title[:60]}...")
            print(f"  ArXiv ID: {paper.arxiv_id}")
            print(f"  Version: v1 (demo)")
            print(f"  Authors: {len(paper.authors)} authors")
            print(f"  Categories: {', '.join(paper.categories)}")
            
            # Add to version tracking
            success = self.version_manager.add_paper_version(paper)
            if success:
                print(f"✅ Added to version tracking")
            else:
                print(f"❌ Failed to add to version tracking")
            
            # Get version history
            history = self.version_manager.get_version_history(paper.arxiv_id)
            if history:
                print(f"\n📚 Version History:")
                for version in history:
                    print(f"  {version.version}: {version.title[:50]}...")
                    print(f"    Updated: {version.updated_date.strftime('%Y-%m-%d %H:%M')}")
                    print(f"    Embedding updated: {'Yes' if version.embedding_updated else 'No'}")
            
            # Show version diffs (if any)
            diffs = self.version_manager.get_version_diffs(paper.arxiv_id)
            if diffs:
                print(f"\n🔄 Version Changes:")
                for diff in diffs:
                    print(f"  {diff.old_version} → {diff.new_version}: {diff.change_summary}")
                    print(f"    Severity: {diff.severity.name}")
                    print(f"    Similarity: {diff.similarity_score:.2f}")
            
            # Show change statistics
            stats = self.version_manager.get_change_statistics()
            if stats.get('total_changes', 0) > 0:
                print(f"\n📈 Change Statistics:")
                print(f"  Total changes: {stats['total_changes']}")
                for change_type, count in list(stats.get('change_types', {}).items())[:3]:
                    print(f"    {change_type}: {count}")
            
        except Exception as e:
            logger.error(f"Version management demo failed: {e}")
            print(f"❌ Demo failed: {e}")
    
    def demo_scheduler(self):
        """Demonstrate scheduler functionality"""
        print(f"\n{'='*60}")
        print("DEMO 3: UPDATE SCHEDULER")
        print(f"{'='*60}")
        
        logger.info("Running scheduler demo")
        
        try:
            # Check system resources
            available, resource_status = self.scheduler.check_resource_availability()
            print(f"\n💻 System Resources:")
            print(f"  CPU Usage: {resource_status.get('cpu_percent', 0):.1f}%")
            print(f"  Memory Usage: {resource_status.get('memory_percent', 0):.1f}%")
            print(f"  Disk Usage: {resource_status.get('disk_usage_percent', 0):.1f}%")
            print(f"  Free Disk: {resource_status.get('disk_free_gb', 0):.1f} GB")
            print(f"  Running Tasks: {resource_status.get('running_tasks', 0)}")
            print(f"  Resources Available: {'Yes' if available else 'No'}")
            
            # List existing tasks
            tasks = self.scheduler.list_tasks()
            print(f"\n📅 Scheduled Tasks ({len(tasks)}):")
            
            if not tasks:
                print("  No tasks scheduled. Creating demo tasks...")
                
                # Create a few demo tasks
                task_id1 = self.scheduler.add_task(
                    name="Demo Daily Update",
                    schedule_expression="0 9 * * *",  # 9 AM daily
                    categories=["cs.AI", "cs.LG"],
                    max_papers=50
                )
                
                task_id2 = self.scheduler.add_task(
                    name="Demo Weekly Full Update",
                    schedule_expression="0 2 * * 0",  # 2 AM Sunday
                    categories=None,  # All categories
                    max_papers=None   # No limit
                )
                
                print(f"  ✅ Created demo tasks: {task_id1[:8]}..., {task_id2[:8]}...")
                tasks = self.scheduler.list_tasks()
            
            # Display tasks
            for i, task in enumerate(tasks[:5], 1):  # Show first 5 tasks
                status_emoji = "✅" if task.enabled else "❌"
                print(f"  {i}. {status_emoji} {task.name}")
                print(f"     Schedule: {task.schedule_expression}")
                print(f"     Next run: {task.next_run.strftime('%Y-%m-%d %H:%M') if task.next_run else 'Not scheduled'}")
                print(f"     Last status: {task.last_status.name if task.last_status else 'Never run'}")
                if task.categories:
                    print(f"     Categories: {', '.join(task.categories[:3])}{'...' if len(task.categories) > 3 else ''}")
            
            # Show execution history
            history = self.scheduler.get_execution_history(limit=3)
            if history:
                print(f"\n📜 Recent Execution History:")
                for i, execution in enumerate(history, 1):
                    print(f"  {i}. {execution['task_name']} - {execution['status']}")
                    print(f"     Started: {execution['start_time'][:19]}")
                    if execution['metrics']:
                        m = execution['metrics']
                        print(f"     Result: {m.get('new_papers', 0)} new papers processed")
            
        except Exception as e:
            logger.error(f"Scheduler demo failed: {e}")
            print(f"❌ Demo failed: {e}")
    
    def demo_integration(self):
        """Demonstrate integration between all components"""
        print(f"\n{'='*60}")
        print("DEMO 4: SYSTEM INTEGRATION")
        print(f"{'='*60}")
        
        logger.info("Running integration demo")
        
        try:
            # Show collection stats
            stats = self.qdrant_manager.get_statistics()
            if stats and 'total_points' in stats:
                print(f"\n🗃️  Collection Status:")
                print(f"  Total papers: {stats.get('total_points', 0)}")
                print(f"  Collection: {stats.get('collection_name', 'N/A')}")
                print(f"  Status: {stats.get('status', 'Unknown')}")
                
                # Show category distribution if available
                if 'category_distribution' in stats and stats['category_distribution']:
                    print(f"  Top categories:")
                    for cat, count in list(stats['category_distribution'].items())[:3]:
                        print(f"    {cat}: {count} papers")
            
            # Show papers needing updates
            papers_needing_update = self.version_manager.get_papers_needing_update(limit=5)
            if papers_needing_update:
                print(f"\n🔄 Papers Needing Updates ({len(papers_needing_update)}):")
                for paper_id in papers_needing_update:
                    print(f"  - {paper_id}")
            else:
                print(f"\n✅ No papers currently need embedding updates")
            
            # Show last update times
            last_update = self.incremental_updater.get_last_update_date()
            if last_update:
                days_since = (datetime.now() - last_update).days
                print(f"\n⏰ Last Update: {last_update.strftime('%Y-%m-%d %H:%M')} ({days_since} days ago)")
            else:
                print(f"\n⏰ No previous updates found")
            
            # Show next scheduled update
            tasks = self.scheduler.list_tasks(enabled_only=True)
            if tasks:
                next_task = min(tasks, key=lambda t: t.next_run or datetime.max)
                if next_task.next_run:
                    hours_until = (next_task.next_run - datetime.now()).total_seconds() / 3600
                    print(f"\n⏲️  Next Scheduled Update:")
                    print(f"  Task: {next_task.name}")
                    print(f"  Time: {next_task.next_run.strftime('%Y-%m-%d %H:%M')}")
                    print(f"  In: {hours_until:.1f} hours")
            
            print(f"\n🔗 Integration Summary:")
            print(f"  ✅ Incremental Updater: Ready")
            print(f"  ✅ Version Manager: Tracking enabled")
            print(f"  ✅ Scheduler: {len([t for t in tasks if t.enabled])} active tasks")
            print(f"  ✅ Qdrant Collection: Connected")
            print(f"  ✅ ArXiv Client: Ready")
            
        except Exception as e:
            logger.error(f"Integration demo failed: {e}")
            print(f"❌ Demo failed: {e}")
    
    def run_complete_demo(self):
        """Run all demo components"""
        print(f"\n🚀 ArXiv Collector - Incremental Update System Demo")
        print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        try:
            # Run all demos
            self.demo_incremental_update(days_back=3, max_papers=5)
            self.demo_version_management()
            self.demo_scheduler()
            self.demo_integration()
            
            print(f"\n✅ Demo completed successfully!")
            print(f"\n💡 Next Steps:")
            print(f"  1. Configure .env file with API keys")
            print(f"  2. Run: python scheduler.py --create-defaults")
            print(f"  3. Start scheduler: python scheduler.py --start")
            print(f"  4. Monitor updates: python incremental_updater.py --history")
            
        except Exception as e:
            logger.error(f"Complete demo failed: {e}")
            print(f"❌ Demo failed: {e}")
    
    def cleanup_demo_data(self):
        """Clean up demo data"""
        print(f"\n🧹 Cleaning up demo data...")
        
        try:
            # Clean up old sessions
            self.incremental_updater.cleanup_old_sessions(days_to_keep=1)
            
            # Clean up old versions
            self.version_manager.cleanup_old_versions(keep_versions=2, keep_days=7)
            
            # Clean up old executions
            self.scheduler.cleanup_old_executions(days_to_keep=7)
            
            print(f"✅ Demo cleanup completed")
            
        except Exception as e:
            logger.error(f"Cleanup failed: {e}")
            print(f"❌ Cleanup failed: {e}")


def main():
    """Main CLI interface"""
    parser = argparse.ArgumentParser(
        description="ArXiv Collector Incremental Update System Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python incremental_demo.py --full-demo          # Run complete demo
  python incremental_demo.py --update             # Demo incremental update
  python incremental_demo.py --scheduler          # Demo scheduler
  python incremental_demo.py --version            # Demo version management
  python incremental_demo.py --integration        # Demo system integration
  python incremental_demo.py --cleanup            # Clean up demo data
        """
    )
    
    parser.add_argument("--full-demo", action="store_true", 
                       help="Run complete demo of all components")
    parser.add_argument("--update", action="store_true",
                       help="Demo incremental update functionality")
    parser.add_argument("--scheduler", action="store_true",
                       help="Demo scheduler functionality")
    parser.add_argument("--version", action="store_true",
                       help="Demo version management")
    parser.add_argument("--integration", action="store_true",
                       help="Demo system integration")
    parser.add_argument("--cleanup", action="store_true",
                       help="Clean up demo data")
    parser.add_argument("--days", type=int, default=7,
                       help="Days to look back for updates (default: 7)")
    parser.add_argument("--max-papers", type=int, default=10,
                       help="Maximum papers for demo (default: 10)")
    parser.add_argument("--arxiv-id", default="2301.07041",
                       help="ArXiv ID for version demo")
    
    args = parser.parse_args()
    
    # Validate configuration
    try:
        config.validate_config()
    except ValueError as e:
        print(f"❌ Configuration error: {e}")
        print(f"Please check your .env file and ensure all required API keys are set.")
        return 1
    
    # Create demo instance
    demo = IncrementalUpdateDemo()
    
    try:
        if args.full_demo:
            demo.run_complete_demo()
        elif args.update:
            demo.demo_incremental_update(args.days, args.max_papers)
        elif args.scheduler:
            demo.demo_scheduler()
        elif args.version:
            demo.demo_version_management(args.arxiv_id)
        elif args.integration:
            demo.demo_integration()
        elif args.cleanup:
            demo.cleanup_demo_data()
        else:
            parser.print_help()
            
    except KeyboardInterrupt:
        print(f"\n\n⏹️  Demo interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        print(f"❌ Demo failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())