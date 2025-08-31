#!/usr/bin/env python3
"""
Check quality of collected papers in Qdrant
"""
import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from datetime import datetime

load_dotenv()

def main():
    # Initialize client
    client = QdrantClient(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY')
    )
    
    collection_name = 'arxiv_papers_full'
    
    try:
        # Get collection info
        info = client.get_collection(collection_name)
        print(f"📊 Collection Stats for '{collection_name}':")
        print(f"Total papers: {info.points_count}")
        print("="*70)
        
        # Get sample of recent papers
        result = client.scroll(
            collection_name=collection_name,
            limit=10,
            with_payload=True,
            with_vectors=False
        )
        
        if not result[0]:
            print("No papers found in collection!")
            return
        
        # Analyze papers
        stats = {
            'total': len(result[0]),
            'with_full_text': 0,
            'full_text_sizes': [],
            'with_human_categories': 0,
            'with_topics': 0,
            'categories_found': set(),
            'topics_found': set()
        }
        
        print("\n📄 Sample Papers Analysis:")
        print("-"*70)
        
        for i, paper in enumerate(result[0][:5], 1):  # Show first 5 in detail
            payload = paper.payload
            arxiv_id = payload.get('arxiv_id', 'N/A')
            title = payload.get('title', 'N/A')
            
            # Check full text
            full_text = payload.get('full_text', '')
            full_text_len = len(full_text)
            if full_text_len > 1000:
                stats['with_full_text'] += 1
            stats['full_text_sizes'].append(full_text_len)
            
            # Check human categories
            human_cats = payload.get('human_categories', [])
            if human_cats:
                stats['with_human_categories'] += 1
                stats['categories_found'].update(human_cats)
            
            # Check topics
            topics = payload.get('topics', [])
            if topics:
                stats['with_topics'] += 1
                stats['topics_found'].update(topics)
            
            # Print paper details
            print(f"\nPaper {i}: {arxiv_id}")
            print(f"  Title: {title[:80]}{'...' if len(title) > 80 else ''}")
            print(f"  Full text: {full_text_len:,} chars", end="")
            if full_text_len < 1000:
                print(" ❌ TOO SHORT!")
            elif full_text_len < 10000:
                print(" ⚠️ Short")
            else:
                print(" ✅")
            
            print(f"  Human categories: ", end="")
            if human_cats:
                print(f"✅ {', '.join(human_cats[:3])}")
            else:
                print("❌ MISSING")
            
            print(f"  Topics: ", end="")
            if topics:
                print(f"✅ {', '.join(topics[:3])}")
            else:
                print("❌ NO TOPICS (Gemini not working?)")
        
        # Process remaining papers for stats
        for paper in result[0][5:]:
            payload = paper.payload
            
            full_text = payload.get('full_text', '')
            if len(full_text) > 1000:
                stats['with_full_text'] += 1
            stats['full_text_sizes'].append(len(full_text))
            
            human_cats = payload.get('human_categories', [])
            if human_cats:
                stats['with_human_categories'] += 1
                stats['categories_found'].update(human_cats)
            
            topics = payload.get('topics', [])
            if topics:
                stats['with_topics'] += 1
                stats['topics_found'].update(topics)
        
        # Print summary statistics
        print("\n" + "="*70)
        print("📈 Summary Statistics (sample of 10 papers):")
        print("-"*70)
        
        avg_text_len = sum(stats['full_text_sizes']) / len(stats['full_text_sizes']) if stats['full_text_sizes'] else 0
        
        print(f"✓ Papers with full text (>1KB): {stats['with_full_text']}/{stats['total']} ({stats['with_full_text']*100/stats['total']:.0f}%)")
        print(f"✓ Average full text length: {avg_text_len:,.0f} chars")
        print(f"✓ Min/Max text length: {min(stats['full_text_sizes']):,} / {max(stats['full_text_sizes']):,} chars")
        
        print(f"\n✓ Papers with human categories: {stats['with_human_categories']}/{stats['total']} ({stats['with_human_categories']*100/stats['total']:.0f}%)")
        if stats['categories_found']:
            print(f"  Categories found: {', '.join(sorted(stats['categories_found']))}")
        
        print(f"\n✓ Papers with topics: {stats['with_topics']}/{stats['total']} ({stats['with_topics']*100/stats['total']:.0f}%)")
        if stats['topics_found']:
            print(f"  Sample topics: {', '.join(list(stats['topics_found'])[:10])}")
        
        # Quality assessment
        print("\n" + "="*70)
        print("🎯 Quality Assessment:")
        print("-"*70)
        
        if stats['with_full_text'] == stats['total']:
            print("✅ EXCELLENT: All papers have full text extracted")
        elif stats['with_full_text'] >= stats['total'] * 0.8:
            print("✅ GOOD: Most papers have full text extracted")
        else:
            print("❌ PROBLEM: Many papers missing full text")
        
        if stats['with_human_categories'] == stats['total']:
            print("✅ EXCELLENT: All papers have human-readable categories")
        elif stats['with_human_categories'] >= stats['total'] * 0.8:
            print("✅ GOOD: Most papers have human-readable categories")
        else:
            print("❌ PROBLEM: Many papers missing human categories")
        
        if stats['with_topics'] == 0:
            print("⚠️ WARNING: No topics extracted - Gemini API might not be working")
            print("  Check: 1) API key is valid, 2) API quota available")
        elif stats['with_topics'] >= stats['total'] * 0.8:
            print("✅ EXCELLENT: Topics are being extracted successfully")
        else:
            print("⚠️ PARTIAL: Some papers have topics extracted")
        
        print("\n" + "="*70)
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
    except Exception as e:
        print(f"Error accessing Qdrant: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())