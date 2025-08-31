#!/usr/bin/env python3
"""
Quick test for keyword search functionality
"""

import sys
from datetime import datetime, timedelta
from arxiv_client import ArxivClient

def test_keyword_search():
    """Test keyword search functionality"""
    
    client = ArxivClient()
    
    # Search for "prompt engineering" papers from last 7 days
    print("\n" + "="*60)
    print("🔍 Searching for 'prompt engineering' papers")
    print("   From last 7 days, max 5 results")
    print("="*60)
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=7)
    
    papers = client.search_papers(
        query="prompt engineering",
        categories=['cs.AI', 'cs.CL', 'cs.LG'],
        max_results=5,
        start_date=start_date,
        end_date=end_date,
        sort_by='submittedDate'
    )
    
    print(f"\n✅ Found {len(papers)} papers:")
    for i, paper in enumerate(papers, 1):
        print(f"\n{i}. {paper.title}")
        print(f"   ArXiv ID: {paper.arxiv_id}")
        print(f"   Categories: {', '.join(paper.categories)}")
        print(f"   Published: {paper.published_date.strftime('%Y-%m-%d')}")
        
        # Show if abstract mentions prompt
        if 'prompt' in paper.abstract.lower():
            print(f"   ✓ Abstract mentions 'prompt'")
    
    # Build and show the actual query
    query_str = client._build_query(
        query="prompt engineering",
        categories=['cs.AI', 'cs.CL', 'cs.LG'],
        start_date=start_date,
        end_date=end_date
    )
    
    print(f"\n📝 Actual ArXiv API query:")
    print(f"   {query_str}")
    
    print("\n" + "="*60)
    print("✅ Keyword search test completed!")
    print("="*60)
    
    return papers

if __name__ == "__main__":
    try:
        papers = test_keyword_search()
        sys.exit(0 if papers else 1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)