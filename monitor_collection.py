#!/usr/bin/env python3
"""
Monitor the ArXiv collection process
"""

import time
import os
import sys
from datetime import datetime
from qdrant_client import QdrantClient
from dotenv import load_dotenv
import subprocess
import psutil

load_dotenv()

def get_qdrant_stats():
    """Get current Qdrant collection statistics"""
    try:
        client = QdrantClient(
            url=os.getenv('QDRANT_URL'),
            api_key=os.getenv('QDRANT_API_KEY')
        )
        info = client.get_collection('arxiv_papers')
        return {
            'papers_count': info.points_count,
            'status': info.status
        }
    except Exception as e:
        return {'papers_count': 0, 'status': 'error', 'error': str(e)}

def get_log_progress():
    """Parse log file for progress"""
    log_file = 'full_collection.log'
    if not os.path.exists(log_file):
        return {'status': 'not started'}
    
    # Get last 1000 lines for efficiency
    with open(log_file, 'r') as f:
        lines = f.readlines()[-1000:]
    
    # Find progress indicators
    papers_fetched = 1241  # We know this from initial fetch
    papers_processed = 0
    errors = []
    last_paper = None
    current_progress = 0
    
    for line in lines:
        # Look for processing progress bars
        if 'Processing papers:' in line and '%' in line:
            try:
                # Extract from format: "Processing papers:  11%|█         | 136/1241"
                if '|' in line and '/' in line:
                    parts = line.split('|')[2].strip()
                    if '/' in parts:
                        current = int(parts.split('/')[0])
                        total = int(parts.split('/')[1].split('[')[0])
                        papers_processed = current
                        papers_fetched = total
                        
                        # Extract paper_id
                        if 'paper_id=' in line:
                            last_paper = line.split('paper_id=')[1].split(',')[0]
            except:
                pass
        
        if 'ERROR' in line:
            errors.append(line.strip()[:200])  # Limit error length
    
    return {
        'papers_fetched': papers_fetched,
        'papers_processed': papers_processed,
        'errors_count': len(errors),
        'last_paper': last_paper,
        'recent_errors': errors[-5:] if errors else []
    }

def get_process_status():
    """Check if the collection process is running"""
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            if 'python' in proc.info['name']:
                cmdline = proc.info.get('cmdline', [])
                if any('main.py' in cmd and '--days' in ' '.join(cmdline) for cmd in cmdline):
                    return {
                        'running': True,
                        'pid': proc.info['pid'],
                        'memory_mb': proc.memory_info().rss / 1024 / 1024,
                        'cpu_percent': proc.cpu_percent(interval=1)
                    }
        except:
            pass
    return {'running': False}

def monitor():
    """Main monitoring loop"""
    print("🔍 ArXiv Collection Monitor")
    print("=" * 60)
    
    start_time = datetime.now()
    initial_count = get_qdrant_stats()['papers_count']
    
    while True:
        # Clear screen
        os.system('clear' if os.name == 'posix' else 'cls')
        
        # Get current stats
        qdrant_stats = get_qdrant_stats()
        log_progress = get_log_progress()
        process_status = get_process_status()
        
        # Calculate rates
        elapsed = (datetime.now() - start_time).total_seconds()
        papers_added = qdrant_stats['papers_count'] - initial_count
        rate = papers_added / (elapsed / 60) if elapsed > 0 else 0
        
        # Display status
        print(f"📊 ArXiv Collection Monitor - {datetime.now().strftime('%H:%M:%S')}")
        print("=" * 60)
        
        print(f"\n📦 Qdrant Status:")
        print(f"  Total papers: {qdrant_stats['papers_count']}")
        print(f"  Papers added this session: {papers_added}")
        print(f"  Collection status: {qdrant_stats['status']}")
        print(f"  Rate: {rate:.1f} papers/min")
        
        print(f"\n🔄 Process Status:")
        if process_status['running']:
            print(f"  ✅ Process running (PID: {process_status['pid']})")
            print(f"  Memory: {process_status['memory_mb']:.1f} MB")
            print(f"  CPU: {process_status['cpu_percent']:.1f}%")
        else:
            print(f"  ⚠️ Process not running")
        
        print(f"\n📝 Log Progress:")
        print(f"  Papers fetched from ArXiv: {log_progress.get('papers_fetched', 0)}")
        print(f"  Papers processed: {log_progress.get('papers_processed', 0)}")
        print(f"  Errors: {log_progress.get('errors_count', 0)}")
        if log_progress.get('last_paper'):
            print(f"  Last paper: {log_progress.get('last_paper')}")
        
        if log_progress.get('recent_errors'):
            print(f"\n⚠️ Recent Errors:")
            for err in log_progress['recent_errors'][-3:]:
                print(f"  {err[:100]}...")
        
        # Estimate completion
        if papers_fetched := log_progress.get('papers_fetched'):
            if papers_processed := log_progress.get('papers_processed'):
                progress_pct = (papers_processed / papers_fetched) * 100
                print(f"\n📈 Progress: {progress_pct:.1f}%")
                
                if rate > 0:
                    remaining = papers_fetched - papers_processed
                    eta_minutes = remaining / rate
                    print(f"⏱️ ETA: {eta_minutes:.0f} minutes")
        
        print(f"\n⏰ Running for: {elapsed/60:.1f} minutes")
        print("\nPress Ctrl+C to stop monitoring")
        
        # Check if process completed
        if not process_status['running'] and papers_added > 0:
            print("\n✅ Collection process completed!")
            break
        
        time.sleep(10)  # Update every 10 seconds

if __name__ == "__main__":
    try:
        monitor()
    except KeyboardInterrupt:
        print("\n\n👋 Monitoring stopped")
        sys.exit(0)