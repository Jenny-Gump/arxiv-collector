#!/usr/bin/env python3
"""
Check ArXiv statistics for different categories
"""

import arxiv
from datetime import datetime, timedelta
from collections import defaultdict
import time

def get_category_stats(category, days_back=365):
    """Get statistics for a specific category"""
    
    # Calculate date range
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days_back)
    
    # Format dates for ArXiv query
    start_str = start_date.strftime("%Y%m%d")
    end_str = end_date.strftime("%Y%m%d")
    
    # Build query with date range
    query = f'cat:{category} AND submittedDate:[{start_str}0000 TO {end_str}2359]'
    
    # Create search with limited results just to get count
    search = arxiv.Search(
        query=query,
        max_results=1,  # We only need count, not all papers
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending
    )
    
    # Get total count
    client = arxiv.Client()
    results = list(client.results(search))
    
    # For actual count, we need to do a different approach
    # ArXiv API doesn't provide total count directly, so we'll estimate
    # by fetching in batches
    
    total_count = 0
    batch_size = 1000
    max_batches = 100  # Limit to avoid too many requests
    
    for batch in range(max_batches):
        batch_search = arxiv.Search(
            query=query,
            max_results=batch_size,
            start=batch * batch_size,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending
        )
        
        batch_results = list(client.results(batch_search))
        batch_count = len(batch_results)
        total_count += batch_count
        
        print(f"  Batch {batch+1}: {batch_count} papers (total so far: {total_count})")
        
        if batch_count < batch_size:
            # We've fetched all results
            break
            
        time.sleep(0.5)  # Be nice to the API
    
    return total_count

def check_multiple_categories():
    """Check statistics for multiple AI/ML related categories"""
    
    # Main AI/ML categories on ArXiv
    categories = {
        'cs.AI': 'Artificial Intelligence',
        'cs.LG': 'Machine Learning',
        'cs.CV': 'Computer Vision and Pattern Recognition',
        'cs.CL': 'Computation and Language',
        'cs.NE': 'Neural and Evolutionary Computing',
        'stat.ML': 'Machine Learning (Statistics)',
        'cs.RO': 'Robotics',
        'cs.IR': 'Information Retrieval',
    }
    
    print("ArXiv Statistics for the Last Year")
    print("=" * 50)
    print(f"Date range: {(datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')} to {datetime.now().strftime('%Y-%m-%d')}")
    print()
    
    total_all = 0
    results = {}
    
    for category, name in categories.items():
        print(f"\nChecking {category} ({name})...")
        
        try:
            count = get_category_stats(category, days_back=365)
            results[category] = count
            total_all += count
            print(f"✅ {category}: {count:,} papers")
        except Exception as e:
            print(f"❌ Error checking {category}: {e}")
            results[category] = 0
        
        time.sleep(1)  # Rate limiting
    
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    
    # Sort by count
    sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
    
    for category, count in sorted_results:
        name = categories.get(category, '')
        percentage = (count / total_all * 100) if total_all > 0 else 0
        print(f"{category:10} {name:40} {count:7,} papers ({percentage:5.1f}%)")
    
    print("-" * 50)
    print(f"{'TOTAL':10} {'All categories':40} {total_all:7,} papers")
    
    # Additional analysis
    print("\n" + "=" * 50)
    print("DAILY AVERAGES")
    print("=" * 50)
    
    days = 365
    for category, count in sorted_results:
        daily_avg = count / days
        name = categories.get(category, '')
        print(f"{category:10} {name:40} {daily_avg:6.1f} papers/day")
    
    print("-" * 50)
    print(f"{'TOTAL':10} {'All categories':40} {total_all/days:6.1f} papers/day")

def check_recent_papers(category='cs.LG', days=7):
    """Check recent papers in a category"""
    
    print(f"\n" + "=" * 50)
    print(f"Recent papers in {category} (last {days} days)")
    print("=" * 50)
    
    # Calculate date range
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    
    # Format dates for ArXiv query
    start_str = start_date.strftime("%Y%m%d")
    end_str = end_date.strftime("%Y%m%d")
    
    # Build query
    query = f'cat:{category} AND submittedDate:[{start_str}0000 TO {end_str}2359]'
    
    search = arxiv.Search(
        query=query,
        max_results=10,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending
    )
    
    client = arxiv.Client()
    
    for i, paper in enumerate(client.results(search), 1):
        print(f"\n{i}. {paper.title}")
        print(f"   Authors: {', '.join([a.name for a in paper.authors[:3]])}")
        if len(paper.authors) > 3:
            print(f"            + {len(paper.authors) - 3} more")
        print(f"   Date: {paper.published.strftime('%Y-%m-%d')}")
        print(f"   Categories: {', '.join(paper.categories)}")
        print(f"   URL: {paper.entry_id}")

if __name__ == "__main__":
    print("Checking ArXiv statistics...\n")
    
    # Check multiple categories
    check_multiple_categories()
    
    # Show some recent papers
    check_recent_papers('cs.LG', days=3)