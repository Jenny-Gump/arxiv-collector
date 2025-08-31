#!/usr/bin/env python3
"""
ArXiv Collector - Usage Examples
Demonstrates how to use the pipeline programmatically
"""

import sys
from datetime import datetime, timedelta

# Add current directory to Python path
sys.path.append('.')

# Example 1: Basic usage
def example_test_collection():
    """Example: Run a small test collection"""
    print("=" * 50)
    print("Example 1: Test Collection (100 papers)")
    print("=" * 50)
    
    try:
        from main import ArxivCollector
        
        # Initialize collector
        collector = ArxivCollector()
        
        # Run test collection
        results = collector.collect_papers(test_mode=True)
        
        print(f"Collection completed!")
        print(f"  - Total found: {results['total_found']}")
        print(f"  - New papers: {results['new_papers']}")
        print(f"  - Duration: {results.get('duration_seconds', 0):.1f}s")
        
        return collector
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

# Example 2: Search functionality
def example_search(collector):
    """Example: Search for papers"""
    if not collector:
        return
        
    print("\n" + "=" * 50)
    print("Example 2: Semantic Search")
    print("=" * 50)
    
    search_queries = [
        "machine learning neural networks",
        "natural language processing transformers",
        "computer vision deep learning"
    ]
    
    for query in search_queries:
        print(f"\n🔍 Searching: '{query}'")
        results = collector.search_papers(query, limit=3)
        
        if results:
            for i, paper in enumerate(results, 1):
                print(f"  {i}. {paper['title'][:80]}...")
                print(f"     Score: {paper.get('score', 0):.3f} | ArXiv: {paper.get('arxiv_id', 'N/A')}")
        else:
            print("  No results found")

# Example 3: Date range collection
def example_date_range():
    """Example: Collect papers from specific date range"""
    print("\n" + "=" * 50)
    print("Example 3: Date Range Collection")
    print("=" * 50)
    
    try:
        from main import ArxivCollector
        
        collector = ArxivCollector()
        
        # Last 3 days
        end_date = datetime.now()
        start_date = end_date - timedelta(days=3)
        
        print(f"Collecting papers from {start_date.date()} to {end_date.date()}")
        
        results = collector.collect_papers(
            from_date=start_date.strftime("%Y-%m-%d"),
            to_date=end_date.strftime("%Y-%m-%d")
        )
        
        print(f"Date range collection completed!")
        print(f"  - Papers found: {results['total_found']}")
        print(f"  - New papers: {results['new_papers']}")
        
    except Exception as e:
        print(f"❌ Error: {e}")

# Example 4: Category-specific collection
def example_category_collection():
    """Example: Collect from specific categories"""
    print("\n" + "=" * 50)
    print("Example 4: Category-Specific Collection")
    print("=" * 50)
    
    try:
        from main import ArxivCollector
        
        collector = ArxivCollector()
        
        # Focus on AI and ML categories
        categories = ['cs.AI', 'cs.LG']
        
        print(f"Collecting papers from categories: {categories}")
        
        results = collector.collect_papers(
            categories=categories,
            test_mode=True  # Limit to 100 papers for example
        )
        
        print(f"Category collection completed!")
        print(f"  - Papers found: {results['total_found']}")
        print(f"  - New papers: {results['new_papers']}")
        
    except Exception as e:
        print(f"❌ Error: {e}")

# Example 5: Statistics and monitoring
def example_statistics():
    """Example: Get collection statistics"""
    print("\n" + "=" * 50)
    print("Example 5: Collection Statistics")
    print("=" * 50)
    
    try:
        from main import ArxivCollector
        
        collector = ArxivCollector()
        stats = collector.get_stats()
        
        print("📊 Current Collection Statistics:")
        for key, value in stats.items():
            if isinstance(value, dict):
                print(f"  {key}:")
                for sub_key, sub_value in value.items():
                    print(f"    {sub_key}: {sub_value}")
            else:
                print(f"  {key}: {value}")
                
    except Exception as e:
        print(f"❌ Error: {e}")

# Example 6: Resume functionality
def example_resume():
    """Example: Resume interrupted collection"""
    print("\n" + "=" * 50)
    print("Example 6: Resume Functionality")
    print("=" * 50)
    
    try:
        from main import ArxivCollector
        from pathlib import Path
        
        collector = ArxivCollector()
        
        # Check if checkpoint exists
        progress_file = Path("progress.json")
        if progress_file.exists():
            print("📋 Found existing checkpoint file")
            
            # Resume collection
            results = collector.collect_papers(
                test_mode=True,
                resume=True
            )
            
            print(f"Resume completed!")
            print(f"  - Skipped papers: {results['skipped_papers']}")
            print(f"  - New papers: {results['new_papers']}")
        else:
            print("📋 No checkpoint file found - would start fresh collection")
            
    except Exception as e:
        print(f"❌ Error: {e}")

def main():
    """Run all examples"""
    print("🚀 ArXiv Collector - Usage Examples")
    print("This demonstrates programmatic usage of the pipeline")
    print("Note: Ensure you have installed dependencies and configured .env file\n")
    
    # Check if we can import the main module
    try:
        import main
        print("✅ Main module imported successfully")
    except ImportError as e:
        print(f"❌ Cannot import main module: {e}")
        print("Make sure you've installed the requirements:")
        print("  pip install -r requirements.txt")
        return 1
    
    # Run examples (commented out to avoid actual collection during demo)
    print("\n📝 Available examples (uncomment to run):")
    
    print("1. Test Collection:")
    print("   collector = example_test_collection()")
    
    print("\n2. Search Papers:")
    print("   example_search(collector)")
    
    print("\n3. Date Range Collection:")
    print("   example_date_range()")
    
    print("\n4. Category Collection:")
    print("   example_category_collection()")
    
    print("\n5. Statistics:")
    print("   example_statistics()")
    
    print("\n6. Resume Collection:")
    print("   example_resume()")
    
    print("\n🔧 To run these examples:")
    print("   1. Install dependencies: pip install -r requirements.txt")
    print("   2. Configure .env with Qdrant credentials")
    print("   3. Uncomment the desired example functions below")
    print("   4. Run: python3 example_usage.py")
    
    # Uncomment these lines to actually run the examples:
    
    # collector = example_test_collection()
    # example_search(collector)
    # example_date_range()
    # example_category_collection()
    # example_statistics()
    # example_resume()
    
    return 0

if __name__ == "__main__":
    sys.exit(main())