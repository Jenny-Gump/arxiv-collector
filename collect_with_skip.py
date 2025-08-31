#!/usr/bin/env python3
"""
Collector that skips already processed papers
"""

import subprocess
import sys
import time
import argparse
import psycopg2
from pathlib import Path

def get_processed_papers():
    """Get list of already processed paper IDs from PostgreSQL"""
    try:
        conn = psycopg2.connect(
            host="localhost",
            port=5432,
            database="arxiv_raw_data",
            user="skynet"
        )
        cur = conn.cursor()
        cur.execute("SELECT arxiv_id FROM raw_papers")
        processed = set(row[0] for row in cur.fetchall())
        cur.close()
        conn.close()
        return processed
    except Exception as e:
        print(f"Error getting processed papers: {e}")
        return set()

def collect_papers(keywords, days, total_papers):
    """
    Collect papers, skipping already processed ones
    """
    print(f"🚀 Starting collection of {total_papers} NEW papers")
    print(f"📊 Keywords: {keywords}")
    print(f"📊 Days: {days}")
    print()
    
    processed_papers = get_processed_papers()
    print(f"📊 Already processed: {len(processed_papers)} papers")
    print(f"📊 IDs: {', '.join(list(processed_papers)[:5])}..." if processed_papers else "None")
    print()
    
    successful = 0
    failed = 0
    attempts = 0
    max_attempts = total_papers * 10  # Try up to 10x more to find new papers
    
    while successful < total_papers and attempts < max_attempts:
        attempts += 1
        print(f"📄 Attempt {attempts} (collected {successful}/{total_papers})...")
        
        # Run collector for more papers than needed to find unprocessed ones
        cmd = [
            sys.executable, "main.py",
            "--keywords", keywords,
            "--days", str(days),
            "--max-papers", str(min(10, total_papers - successful + 5)),  # Get extras to filter
            "--no-batch",
            "--no-pipeline"
        ]
        
        try:
            # Run with timeout
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300,
                cwd=Path(__file__).parent
            )
            
            # Check what was processed
            new_processed = get_processed_papers()
            new_papers = new_processed - processed_papers
            
            if new_papers:
                successful += len(new_papers)
                processed_papers = new_processed
                print(f"✅ Added {len(new_papers)} new papers: {', '.join(new_papers)}")
            else:
                print(f"⚠️ No new papers found in this batch")
                
                # If we're not finding new papers, might need to search further
                if attempts > 5:
                    print("💡 Tip: May have processed all recent papers matching criteria")
                    break
                    
        except subprocess.TimeoutExpired:
            failed += 1
            print(f"⏱️ Attempt {attempts} timed out")
            subprocess.run(["pkill", "-f", "python.*main.py"], capture_output=True)
            
        except Exception as e:
            failed += 1
            print(f"❌ Attempt {attempts} error: {e}")
        
        # Small delay between attempts
        time.sleep(3)
        
        print(f"📊 Progress: {successful}/{total_papers} papers collected")
        print()
    
    print("=" * 50)
    print(f"🎉 Collection complete!")
    print(f"✅ Successfully collected: {successful} papers")
    print(f"❌ Failed attempts: {failed}")
    print(f"📊 Total attempts: {attempts}")

def main():
    parser = argparse.ArgumentParser(description="Collect ArXiv papers with duplicate detection")
    parser.add_argument("--keywords", type=str, required=True,
                        help="Keywords to search for")
    parser.add_argument("--days", type=int, default=30,
                        help="Number of days to look back")
    parser.add_argument("--papers", type=int, default=10,
                        help="Total number of NEW papers to collect")
    
    args = parser.parse_args()
    
    collect_papers(args.keywords, args.days, args.papers)

if __name__ == "__main__":
    main()