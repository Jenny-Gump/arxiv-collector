#!/usr/bin/env python3
"""
Test different query formats for ArXiv API to find best approach
for prompt engineering papers
"""

import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import time
from typing import List, Tuple

def test_arxiv_query(query: str, max_results: int = 10) -> Tuple[int, List[str]]:
    """
    Test a specific query format and return count and sample titles
    """
    base_url = "http://export.arxiv.org/api/query"
    params = {
        'search_query': query,
        'start': 0,
        'max_results': max_results,
        'sortBy': 'submittedDate',
        'sortOrder': 'descending'
    }
    
    query_string = urllib.parse.urlencode(params)
    url = f"{base_url}?{query_string}"
    
    try:
        with urllib.request.urlopen(url) as response:
            xml_content = response.read().decode('utf-8')
        
        root = ET.fromstring(xml_content)
        namespaces = {'atom': 'http://www.w3.org/2005/Atom'}
        
        entries = root.findall('atom:entry', namespaces)
        titles = []
        
        for entry in entries[:5]:  # Get first 5 titles
            title_elem = entry.find('atom:title', namespaces)
            if title_elem is not None:
                titles.append(title_elem.text.strip().replace('\n', ' '))
        
        return len(entries), titles
        
    except Exception as e:
        print(f"Error: {e}")
        return 0, []

def analyze_relevance(titles: List[str]) -> float:
    """
    Simple relevance check based on titles
    """
    relevant_keywords = [
        'prompt', 'prompting', 'few-shot', 'zero-shot', 
        'in-context', 'chain-of-thought', 'cot', 'instruction',
        'demonstration', 'example', 'llm', 'language model'
    ]
    
    relevant_count = 0
    for title in titles:
        title_lower = title.lower()
        if any(keyword in title_lower for keyword in relevant_keywords):
            relevant_count += 1
    
    return (relevant_count / len(titles) * 100) if titles else 0

# Test different query formats
test_queries = [
    # Current approach - too broad
    ("all:prompt engineering", "Current: all fields"),
    
    # Title/abstract only
    ("ti:prompt OR abs:prompt", "Title OR Abstract: prompt"),
    ("(ti:prompt OR abs:prompt) AND (ti:engineering OR abs:engineering)", "Title/Abstract: prompt AND engineering"),
    
    # More specific combinations
    ("abs:(prompt engineering) OR abs:(prompting) OR abs:(few-shot)", "Abstract: exact phrases"),
    ("(abs:prompt AND abs:LLM) OR (abs:prompt AND abs:language model)", "Abstract: prompt + LLM context"),
    
    # Category-specific
    ("cat:cs.CL AND (abs:prompt OR ti:prompt)", "NLP category + prompt"),
    ("cat:cs.CL AND abs:prompt AND abs:learning", "NLP + prompt + learning"),
    
    # Complex query
    ("(ti:prompt OR abs:prompt) AND (abs:LLM OR abs:GPT OR abs:language model) AND cat:cs.CL", "Complex: NLP + prompt + LLM"),
]

print("=" * 80)
print("Testing ArXiv Query Formats for Prompt Engineering Papers")
print("=" * 80)

for query, description in test_queries:
    print(f"\n{description}")
    print(f"Query: {query}")
    print("-" * 40)
    
    count, titles = test_arxiv_query(query)
    relevance = analyze_relevance(titles)
    
    print(f"Results: {count} papers")
    print(f"Relevance (based on titles): {relevance:.1f}%")
    
    if titles:
        print("\nSample titles:")
        for i, title in enumerate(titles[:3], 1):
            print(f"  {i}. {title[:80]}...")
    
    time.sleep(3)  # Respect API rate limits

print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print("\nBest queries appear to be those that:")
print("1. Use abs: or ti: instead of all:")
print("2. Include context terms like LLM, GPT, language model")
print("3. Optionally filter by cs.CL category")