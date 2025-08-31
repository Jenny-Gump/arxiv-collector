#!/usr/bin/env python3
"""Debug search issues with detailed logging"""

import logging
from hybrid_search import AdvancedHybridSearch, SearchConfig

# Setup detailed logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(levelname)s - %(name)s - %(message)s'
)

def test_search():
    """Test search with debug output"""
    print("\n=== Testing Search with Debug Logging ===\n")
    
    # Initialize search
    search = AdvancedHybridSearch()
    
    # Create search config with only dense search
    config = SearchConfig(
        use_dense=True,
        use_sparse=False,
        use_colbert=False,
        use_reranking=False,
        score_threshold=0.0  # Accept all scores for debugging
    )
    
    # Test query
    query = "machine learning"
    print(f"Searching for: '{query}'")
    print(f"Config: {config}")
    
    try:
        results, metrics = search.search(query, limit=5, config_override=config)
        
        print(f"\n=== Search Metrics ===")
        print(f"Candidates found: {metrics.candidates_count}")
        print(f"Final results: {metrics.results_count}")
        print(f"Search time: {metrics.search_time:.3f}s")
        print(f"Fusion time: {metrics.fusion_time:.3f}s")
        
        if results:
            print(f"\n=== Found {len(results)} results ===")
            for i, result in enumerate(results):
                print(f"\n{i+1}. {result.title}")
                print(f"   Score: {result.score:.4f}")
                print(f"   ArXiv ID: {result.arxiv_id}")
        else:
            print("\n❌ No results found!")
            
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_search()