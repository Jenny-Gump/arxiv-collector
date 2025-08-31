#!/usr/bin/env python3
"""
Find what paper comes after 2508.15214 in the search results
"""

from datetime import datetime, timedelta
from arxiv_client import ArxivClient

# Search for "prompt engineering" papers from last 7 days
client = ArxivClient()

end_date = datetime.now()
start_date = end_date - timedelta(days=7)

papers = client.search_papers(
    query="prompt engineering",
    categories=['cs.AI', 'cs.CL', 'cs.LG'],
    max_results=10,  # Get more to see what's after
    start_date=start_date,
    end_date=end_date,
    sort_by='submittedDate'
)

print(f"Found {len(papers)} papers:")
print("="*60)

found_target = False
for i, paper in enumerate(papers, 1):
    marker = ""
    if paper.arxiv_id == "2508.15214":
        marker = " ← THIS ONE COMPLETED"
        found_target = True
    elif found_target and not marker:
        marker = " ← NEXT PAPER (HANGS HERE?)"
        found_target = False
        
    print(f"\n{i}. [{paper.arxiv_id}] {paper.title}{marker}")
    print(f"   Published: {paper.published_date.strftime('%Y-%m-%d')}")
    
    # Check if this is the problematic paper
    if marker == " ← NEXT PAPER (HANGS HERE?)":
        print(f"\n🔍 Testing HTML sources for {paper.arxiv_id}:")
        
        # Test ar5iv
        ar5iv_url = f"https://ar5iv.org/html/{paper.arxiv_id}"
        print(f"   ar5iv: {ar5iv_url}")
        
        # Test arxiv HTML
        arxiv_html_url = f"https://arxiv.org/html/{paper.arxiv_id}v1"
        print(f"   arxiv HTML: {arxiv_html_url}")
        
        print("\n   Try opening these URLs manually to see if they hang!")