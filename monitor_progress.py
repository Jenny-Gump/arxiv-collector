#!/usr/bin/env python3
"""
Monitor and log ArXiv collection progress
"""

import time
import os
import json
from datetime import datetime
from qdrant_client import QdrantClient
from dotenv import load_dotenv

load_dotenv()

def get_stats():
    """Get current collection statistics"""
    # Get Qdrant stats
    client = QdrantClient(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY')
    )
    info = client.get_collection('arxiv_papers')
    
    # Parse log for progress
    if os.path.exists('full_collection.log'):
        with open('full_collection.log', 'r') as f:
            lines = f.readlines()[-200:]
        
        current = 0
        total = 1241
        last_paper = None
        
        for line in reversed(lines):
            if 'Processing papers:' in line and '/' in line:
                try:
                    parts = line.split('|')[2].strip()
                    current = int(parts.split('/')[0])
                    if 'paper_id=' in line:
                        last_paper = line.split('paper_id=')[1].split(',')[0]
                    break
                except:
                    pass
        
        # Count errors
        error_count = sum(1 for line in lines if 'ERROR' in line)
    else:
        current = 0
        total = 0
        last_paper = None
        error_count = 0
    
    return {
        'timestamp': datetime.now().isoformat(),
        'papers_in_qdrant': info.points_count,
        'papers_processed': current,
        'total_papers': total,
        'progress_percent': round(current * 100 / total, 2) if total > 0 else 0,
        'last_paper': last_paper,
        'errors': error_count,
        'collection_status': info.status
    }

def log_progress():
    """Log progress to file"""
    stats = get_stats()
    
    # Write to progress log
    with open('collection_progress.jsonl', 'a') as f:
        f.write(json.dumps(stats) + '\n')
    
    # Print summary
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Collection Progress")
    print("-" * 40)
    print(f"Papers in Qdrant: {stats['papers_in_qdrant']}")
    print(f"Progress: {stats['papers_processed']}/{stats['total_papers']} ({stats['progress_percent']}%)")
    print(f"Errors: {stats['errors']}")
    if stats['last_paper']:
        print(f"Last paper: {stats['last_paper']}")
    
    return stats

if __name__ == "__main__":
    print("Starting collection monitor...")
    print("Logging progress every 5 minutes")
    print("Press Ctrl+C to stop")
    
    while True:
        try:
            stats = log_progress()
            
            # Check if completed
            if stats['papers_processed'] >= stats['total_papers'] and stats['total_papers'] > 0:
                print("\n✅ Collection completed!")
                break
            
            # Wait 5 minutes
            time.sleep(300)
            
        except KeyboardInterrupt:
            print("\n\nMonitoring stopped")
            break
        except Exception as e:
            print(f"Error: {e}")
            time.sleep(60)  # Wait 1 minute on error