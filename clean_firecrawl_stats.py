#!/usr/bin/env python3
"""
Clean Firecrawl Statistics - Remove duplicates and fix counts
Author: ArXiv Collector Team
Date: August 21, 2025
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Set, Tuple

def clean_firecrawl_stats(log_file: str = 'logs/firecrawl_usage.jsonl') -> Dict:
    """
    Clean Firecrawl statistics by removing duplicates and recalculating counts
    
    Args:
        log_file: Path to the firecrawl usage log file
        
    Returns:
        Dictionary with cleaned statistics
    """
    if not os.path.exists(log_file):
        print(f"❌ Log file not found: {log_file}")
        return {}
    
    print(f"📊 Cleaning Firecrawl statistics from {log_file}")
    
    logs = []
    seen_keys: Set[Tuple[str, str]] = set()
    duplicates_removed = 0
    
    # Read all logs and remove duplicates
    with open(log_file, 'r') as f:
        for line_num, line in enumerate(f, 1):
            try:
                log_entry = json.loads(line.strip())
                
                # Create unique key based on arxiv_id and timestamp
                key = (log_entry.get('arxiv_id', ''), log_entry.get('timestamp', ''))
                
                if key in seen_keys:
                    duplicates_removed += 1
                    print(f"  Duplicate found at line {line_num}: {key[0]}")
                else:
                    logs.append(log_entry)
                    seen_keys.add(key)
                    
            except json.JSONDecodeError as e:
                print(f"  ⚠️ Invalid JSON at line {line_num}: {e}")
                continue
    
    print(f"\n✅ Removed {duplicates_removed} duplicate entries")
    
    # Calculate cleaned statistics
    successful = [l for l in logs if l.get('success', False)]
    failed = [l for l in logs if not l.get('success', False)]
    
    # Group by processing method
    by_method = {
        'html_ar5iv': [],
        'html_arxiv_vanity': [],
        'html_basic': [],
        'pdf_firecrawl': [],
        'pdf_pypdf2': [],
        'abstract_only': []
    }
    
    for log in logs:
        source = log.get('source', 'unknown')
        if source in by_method:
            by_method[source].append(log)
        elif 'html' in source.lower():
            by_method['html_basic'].append(log)
        elif 'pdf' in source.lower():
            by_method['pdf_firecrawl'].append(log)
    
    # Calculate final statistics
    stats = {
        'total_attempts': len(logs),
        'unique_papers': len(set(l.get('arxiv_id', '') for l in logs)),
        'successful': len(successful),
        'failed': len(failed),
        'success_rate': len(successful) / len(logs) if logs else 0,
        'duplicates_removed': duplicates_removed,
        'by_method': {
            method: {
                'count': len(entries),
                'percentage': len(entries) / len(logs) * 100 if logs else 0
            }
            for method, entries in by_method.items()
        },
        'timestamp': datetime.now().isoformat()
    }
    
    # Save cleaned logs
    backup_file = log_file.replace('.jsonl', f'_backup_{datetime.now().strftime("%Y%m%d_%H%M%S")}.jsonl')
    print(f"\n💾 Creating backup: {backup_file}")
    os.rename(log_file, backup_file)
    
    print(f"💾 Writing cleaned logs to {log_file}")
    with open(log_file, 'w') as f:
        for log in logs:
            f.write(json.dumps(log) + '\n')
    
    # Save statistics report
    stats_file = 'logs/firecrawl_stats_cleaned.json'
    print(f"📊 Saving statistics to {stats_file}")
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    
    return stats

def print_statistics(stats: Dict):
    """Print formatted statistics"""
    print("\n" + "="*60)
    print("📊 CLEANED FIRECRAWL STATISTICS")
    print("="*60)
    
    print(f"\n📈 Overall Statistics:")
    print(f"  Total attempts: {stats['total_attempts']}")
    print(f"  Unique papers: {stats['unique_papers']}")
    print(f"  Successful: {stats['successful']}")
    print(f"  Failed: {stats['failed']}")
    print(f"  Success rate: {stats['success_rate']:.1%}")
    print(f"  Duplicates removed: {stats['duplicates_removed']}")
    
    print(f"\n📊 Processing Methods:")
    for method, data in stats['by_method'].items():
        if data['count'] > 0:
            print(f"  {method}: {data['count']} ({data['percentage']:.1f}%)")
    
    print(f"\n✅ Cleaning completed at {stats['timestamp']}")
    print("="*60)

if __name__ == "__main__":
    # Clean the main firecrawl usage log
    stats = clean_firecrawl_stats('logs/firecrawl_usage.jsonl')
    
    if stats:
        print_statistics(stats)
        
        # Also check for other log files that might need cleaning
        log_dir = Path('logs')
        if log_dir.exists():
            jsonl_files = list(log_dir.glob('*.jsonl'))
            if len(jsonl_files) > 1:
                print(f"\n📝 Found {len(jsonl_files)} JSONL files in logs/")
                print("Consider cleaning these files as well:")
                for file in jsonl_files:
                    if 'backup' not in file.name:
                        print(f"  - {file}")