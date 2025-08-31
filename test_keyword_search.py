#!/usr/bin/env python3
"""
Test keyword search functionality in ArXiv Collector
"""

import sys
from datetime import datetime, timedelta
from arxiv_client import ArxivClient

def test_keyword_search():
    """Test searching ArXiv by keywords"""
    
    client = ArxivClient()
    
    # Test 1: Search for "prompt" related papers
    print("\n" + "="*60)
    print("TEST 1: Searching for 'prompt' related papers")
    print("="*60)
    
    # Search with keyword "prompt" in all AI-related categories
    papers = client.search_papers(
        query="prompt",  # Keyword search
        categories=['cs.AI', 'cs.CL', 'cs.LG'],  # AI categories
        max_results=5,
        sort_by='relevance'
    )
    
    print(f"\nFound {len(papers)} papers about 'prompt':")
    for i, paper in enumerate(papers, 1):
        print(f"\n{i}. {paper.title}")
        print(f"   ArXiv ID: {paper.arxiv_id}")
        print(f"   Categories: {', '.join(paper.categories)}")
        print(f"   Published: {paper.published_date.strftime('%Y-%m-%d')}")
        print(f"   Abstract snippet: {paper.abstract[:200]}...")
    
    # Test 2: Search for "prompt engineering" papers from last 30 days
    print("\n" + "="*60)
    print("TEST 2: Recent 'prompt engineering' papers (last 30 days)")
    print("="*60)
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30)
    
    papers = client.search_papers(
        query="prompt engineering",  # More specific search
        categories=['cs.AI', 'cs.CL'],
        max_results=5,
        start_date=start_date,
        end_date=end_date,
        sort_by='submittedDate'
    )
    
    print(f"\nFound {len(papers)} recent papers about 'prompt engineering':")
    for i, paper in enumerate(papers, 1):
        print(f"\n{i}. {paper.title}")
        print(f"   ArXiv ID: {paper.arxiv_id}")
        print(f"   Published: {paper.published_date.strftime('%Y-%m-%d')}")
    
    # Test 3: Search for "LLM prompting techniques"
    print("\n" + "="*60)
    print("TEST 3: Papers about 'LLM prompting techniques'")
    print("="*60)
    
    papers = client.search_papers(
        query="LLM prompting techniques",
        categories=['cs.CL', 'cs.AI'],
        max_results=5,
        sort_by='relevance'
    )
    
    print(f"\nFound {len(papers)} papers about 'LLM prompting techniques':")
    for i, paper in enumerate(papers, 1):
        print(f"\n{i}. {paper.title}")
        print(f"   ArXiv ID: {paper.arxiv_id}")
    
    # Test 4: Show the actual query being sent to ArXiv
    print("\n" + "="*60)
    print("TEST 4: Demonstrating query construction")
    print("="*60)
    
    # Build query to see what's actually sent
    query_str = client._build_query(
        query="prompt optimization",
        categories=['cs.AI', 'cs.CL'],
        start_date=start_date,
        end_date=end_date
    )
    
    print(f"\nActual ArXiv API query:")
    print(f"{query_str}")
    
    print("\n" + "="*60)
    print("✅ Keyword search functionality is working!")
    print("="*60)

if __name__ == "__main__":
    try:
        test_keyword_search()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)