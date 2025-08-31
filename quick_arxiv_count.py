#!/usr/bin/env python3
"""
Quick check of ArXiv paper counts by category
"""

import arxiv
from datetime import datetime, timedelta
import time

def estimate_category_count(category, days_back=365):
    """Quickly estimate papers in category"""
    
    # Calculate date range
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days_back)
    
    # Format dates for ArXiv query
    start_str = start_date.strftime("%Y%m%d")
    end_str = end_date.strftime("%Y%m%d")
    
    # Build query
    query = f'cat:{category} AND submittedDate:[{start_str}0000 TO {end_str}2359]'
    
    # Try to get count by fetching papers in steps
    client = arxiv.Client()
    total = 0
    step = 200
    max_offset = 10000  # ArXiv API limit
    
    print(f"Counting {category}...")
    
    for offset in range(0, max_offset, step):
        search = arxiv.Search(
            query=query,
            max_results=step,
            start=offset
        )
        
        results = list(client.results(search))
        count = len(results)
        total += count
        
        if count < step:
            # Reached the end
            break
            
        if offset % 1000 == 0 and offset > 0:
            print(f"  ...checked {offset} papers")
        
        time.sleep(0.3)  # Rate limiting
    
    if total >= max_offset:
        return f"{total}+"  # Indicates there might be more
    
    return total

# Main AI categories
categories = {
    'cs.LG': 'Machine Learning',
    'cs.AI': 'Artificial Intelligence',
    'cs.CV': 'Computer Vision',
    'cs.CL': 'Natural Language Processing',
    'cs.NE': 'Neural Computing',
}

print("ArXiv Paper Count (Last 365 days)")
print("=" * 50)
print(f"Period: {(datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')} to {datetime.now().strftime('%Y-%m-%d')}")
print()

total_count = 0

for cat, name in categories.items():
    count = estimate_category_count(cat, 365)
    
    if isinstance(count, int):
        total_count += count
        daily = count / 365
        print(f"{cat:8} {name:30} {count:6,} papers (~{daily:.1f}/day)")
    else:
        print(f"{cat:8} {name:30} {count:>6} papers")
    
    time.sleep(1)

print("-" * 50)
print(f"{'TOTAL':8} {'Estimated':30} {total_count:6,}+ papers")
print()

# Check last 30 days for comparison
print("\nLast 30 days for comparison:")
print("-" * 50)

for cat, name in list(categories.items())[:3]:  # Just first 3 to be quick
    count = estimate_category_count(cat, 30)
    
    if isinstance(count, int):
        daily = count / 30
        print(f"{cat:8} {name:30} {count:6,} papers (~{daily:.1f}/day)")
    else:
        print(f"{cat:8} {name:30} {count:>6} papers")
    
    time.sleep(1)