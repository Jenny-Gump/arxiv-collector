#!/usr/bin/env python3
"""Check ArXiv ToU compliance from logs"""

import json
import time
from datetime import datetime
from arxiv_client import ArxivClient

def test_arxiv_delays():
    """Test ArXiv API compliance with delays"""
    
    client = ArxivClient()
    
    print("Testing ArXiv API Compliance")
    print("="*50)
    print(f"Configured delay: {client.throttle_delay} seconds")
    print(f"ArXiv ToU requires: ≥3 seconds between requests")
    print("="*50)
    
    # Track request intervals
    intervals = []
    
    # Make 5 test requests
    test_queries = ["machine learning", "deep learning", "neural networks", "transformer", "attention"]
    
    for i, query in enumerate(test_queries):
        print(f"\nRequest {i+1}: Searching for '{query}'")
        
        start_time = time.time()
        
        # Make request (will be throttled internally)
        results = client.search_papers(
            query=query,
            max_results=1,
            categories=["cs.LG"]
        )
        
        end_time = time.time()
        
        if i > 0:
            # Calculate interval from previous request
            interval = start_time - prev_request_end
            intervals.append(interval)
            print(f"  Interval from previous: {interval:.3f}s")
            
            if interval < 3.0:
                print(f"  ⚠️ VIOLATION: Interval < 3s!")
            else:
                print(f"  ✅ Compliant: Interval ≥ 3s")
        
        if results:
            print(f"  Found: {results[0].title[:60]}...")
        
        prev_request_end = end_time
    
    # Summary
    if intervals:
        print("\n" + "="*50)
        print("ARXIV COMPLIANCE SUMMARY")
        print("="*50)
        print(f"Total requests: {len(test_queries)}")
        print(f"Intervals tracked: {len(intervals)}")
        print(f"Min interval: {min(intervals):.3f}s")
        print(f"Avg interval: {sum(intervals)/len(intervals):.3f}s")
        print(f"P95 interval: {sorted(intervals)[int(0.95*len(intervals))]:.3f}s")
        
        violations = [i for i in intervals if i < 3.0]
        if violations:
            print(f"⚠️ VIOLATIONS: {len(violations)} intervals < 3s")
        else:
            print("✅ FULLY COMPLIANT: All intervals ≥ 3s")
        
        # Save report
        report = {
            "timestamp": datetime.now().isoformat(),
            "configured_delay": client.throttle_delay,
            "arxiv_requirement": 3.0,
            "total_requests": len(test_queries),
            "intervals": intervals,
            "min_interval": min(intervals),
            "avg_interval": sum(intervals)/len(intervals),
            "p95_interval": sorted(intervals)[int(0.95*len(intervals))],
            "violations": len(violations),
            "compliant": len(violations) == 0
        }
        
        with open("arxiv_compliance_report.json", "w") as f:
            json.dump(report, f, indent=2)
        
        print(f"\nReport saved to arxiv_compliance_report.json")

if __name__ == "__main__":
    test_arxiv_delays()