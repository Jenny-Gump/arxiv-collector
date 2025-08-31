#!/usr/bin/env python3
"""Simple search debug"""

import logging
logging.basicConfig(level=logging.DEBUG, format='%(message)s')

from hybrid_search import AdvancedHybridSearch, SearchConfig

search = AdvancedHybridSearch()

# Simplest possible config - only dense search, no threshold
config = SearchConfig(
    use_dense=True, 
    use_sparse=False, 
    use_colbert=False,
    use_reranking=False,
    score_threshold=0.0,
    parallel_search=False  # Sequential for clearer debug
)

print("\n=== Starting Search ===")
results, metrics = search.search('machine learning', limit=5, config_override=config)

print(f"\n=== Results Summary ===")
print(f"Candidates found: {metrics.candidates_count}")
print(f"Final results: {len(results)}")

if results:
    for r in results[:3]:
        print(f"\n- {r.title[:60]}...")
        print(f"  Score: {r.score:.4f}")
else:
    print("\nNo results returned!")