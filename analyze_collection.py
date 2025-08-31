#!/usr/bin/env python3
"""
Comprehensive analysis of collected papers in Qdrant
Shows detailed statistics and sample data
"""
import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from datetime import datetime
from collections import Counter, defaultdict
import json

load_dotenv()

def format_number(num):
    """Format large numbers with commas"""
    return f"{num:,}"

def analyze_collection():
    # Initialize client
    client = QdrantClient(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY')
    )
    
    collection_name = 'arxiv_papers_full'
    
    try:
        # Get collection info
        info = client.get_collection(collection_name)
        total_count = info.points_count
        
        print("\n" + "="*80)
        print("📚 ARXIV COLLECTION ANALYSIS")
        print("="*80)
        print(f"Collection: {collection_name}")
        print(f"Total papers: {format_number(total_count)}")
        print(f"Vector dimension: {info.config.params.vectors.size}")
        print(f"Distance metric: {info.config.params.vectors.distance}")
        
        if total_count == 0:
            print("\n❌ No papers in collection yet!")
            return
        
        # Get ALL papers for analysis (up to 1000 for reasonable performance)
        limit = min(total_count, 1000)
        result = client.scroll(
            collection_name=collection_name,
            limit=limit,
            with_payload=True,
            with_vectors=False
        )
        
        papers = result[0]
        
        # Initialize statistics
        stats = {
            'text_lengths': [],
            'abstract_lengths': [],
            'authors_count': [],
            'categories_raw': Counter(),
            'categories_human': Counter(),
            'topics': Counter(),
            'years': Counter(),
            'papers_with_topics': 0,
            'papers_with_full_text': 0,
            'papers_with_human_categories': 0,
            'sample_papers': []
        }
        
        # Analyze each paper
        for paper in papers:
            payload = paper.payload
            
            # Full text analysis
            full_text = payload.get('full_text', '')
            if full_text:
                stats['text_lengths'].append(len(full_text))
                if len(full_text) > 1000:
                    stats['papers_with_full_text'] += 1
            
            # Abstract analysis
            abstract = payload.get('abstract', '')
            if abstract:
                stats['abstract_lengths'].append(len(abstract))
            
            # Authors analysis
            authors = payload.get('authors', [])
            stats['authors_count'].append(len(authors))
            
            # Categories analysis
            raw_cats = payload.get('categories', [])
            for cat in raw_cats:
                stats['categories_raw'][cat] += 1
            
            human_cats = payload.get('human_categories', [])
            if human_cats:
                stats['papers_with_human_categories'] += 1
                for cat in human_cats:
                    stats['categories_human'][cat] += 1
            
            # Topics analysis
            topics = payload.get('topics', [])
            if topics:
                stats['papers_with_topics'] += 1
                for topic in topics:
                    stats['topics'][topic] += 1
            
            # Date analysis
            pub_date = payload.get('published_date', '')
            if pub_date:
                try:
                    year = pub_date[:4]
                    stats['years'][year] += 1
                except:
                    pass
            
            # Collect sample papers (first 3)
            if len(stats['sample_papers']) < 3:
                stats['sample_papers'].append({
                    'arxiv_id': payload.get('arxiv_id', 'N/A'),
                    'title': payload.get('title', 'N/A'),
                    'authors': authors[:3] if authors else [],
                    'categories': raw_cats[:3] if raw_cats else [],
                    'human_categories': human_cats[:3] if human_cats else [],
                    'topics': topics[:3] if topics else [],
                    'abstract_len': len(abstract),
                    'full_text_len': len(full_text),
                    'pdf_url': payload.get('pdf_url', 'N/A')
                })
        
        # Print detailed statistics
        print("\n" + "-"*80)
        print("📊 TEXT STATISTICS")
        print("-"*80)
        
        if stats['text_lengths']:
            avg_text = sum(stats['text_lengths']) / len(stats['text_lengths'])
            min_text = min(stats['text_lengths'])
            max_text = max(stats['text_lengths'])
            print(f"Full text extracted: {stats['papers_with_full_text']}/{len(papers)} papers ({stats['papers_with_full_text']*100/len(papers):.1f}%)")
            print(f"Average text length: {format_number(int(avg_text))} characters")
            print(f"Min text length: {format_number(min_text)} characters")
            print(f"Max text length: {format_number(max_text)} characters")
        
        if stats['abstract_lengths']:
            avg_abstract = sum(stats['abstract_lengths']) / len(stats['abstract_lengths'])
            print(f"\nAverage abstract length: {format_number(int(avg_abstract))} characters")
        
        print("\n" + "-"*80)
        print("👥 AUTHORS STATISTICS")
        print("-"*80)
        
        if stats['authors_count']:
            avg_authors = sum(stats['authors_count']) / len(stats['authors_count'])
            print(f"Average authors per paper: {avg_authors:.1f}")
            print(f"Max authors on a paper: {max(stats['authors_count'])}")
        
        print("\n" + "-"*80)
        print("📂 CATEGORIES DISTRIBUTION")
        print("-"*80)
        
        print("\nTop Technical Categories:")
        for cat, count in stats['categories_raw'].most_common(10):
            print(f"  {cat:20} {count:4} papers")
        
        print(f"\nHuman-readable categories: {stats['papers_with_human_categories']}/{len(papers)} papers ({stats['papers_with_human_categories']*100/len(papers):.1f}%)")
        print("Top Human Categories (Russian):")
        for cat, count in stats['categories_human'].most_common(10):
            print(f"  {cat:30} {count:4} papers")
        
        print("\n" + "-"*80)
        print("🏷️ TOPICS ANALYSIS (Gemini Extraction)")
        print("-"*80)
        
        print(f"Papers with topics: {stats['papers_with_topics']}/{len(papers)} ({stats['papers_with_topics']*100/len(papers):.1f}%)")
        
        if stats['topics']:
            print(f"Total unique topics: {len(stats['topics'])}")
            print("\nTop 20 Topics:")
            for topic, count in stats['topics'].most_common(20):
                print(f"  {topic:40} {count:3} papers")
        
        print("\n" + "-"*80)
        print("📅 TEMPORAL DISTRIBUTION")
        print("-"*80)
        
        if stats['years']:
            print("Papers by year:")
            for year in sorted(stats['years'].keys(), reverse=True)[:10]:
                count = stats['years'][year]
                bar = '█' * min(50, count)
                print(f"  {year}: {bar} {count}")
        
        print("\n" + "-"*80)
        print("📄 SAMPLE PAPERS (First 3)")
        print("-"*80)
        
        for i, paper in enumerate(stats['sample_papers'], 1):
            print(f"\n{i}. ArXiv ID: {paper['arxiv_id']}")
            print(f"   Title: {paper['title'][:100]}{'...' if len(paper['title']) > 100 else ''}")
            
            if paper['authors']:
                authors_str = ', '.join(paper['authors'])
                print(f"   Authors: {authors_str}{'...' if len(paper['authors']) > 3 else ''}")
            
            print(f"   Categories: {', '.join(paper['categories'])}")
            
            if paper['human_categories']:
                print(f"   Human Categories: {', '.join(paper['human_categories'])}")
            
            if paper['topics']:
                print(f"   Topics: {', '.join(paper['topics'])}")
            
            print(f"   Abstract: {format_number(paper['abstract_len'])} chars")
            print(f"   Full text: {format_number(paper['full_text_len'])} chars")
            print(f"   PDF: {paper['pdf_url']}")
        
        # Summary quality assessment
        print("\n" + "="*80)
        print("🎯 QUALITY ASSESSMENT SUMMARY")
        print("="*80)
        
        quality_score = 0
        max_score = 5
        
        # Check full text extraction
        full_text_pct = stats['papers_with_full_text'] * 100 / len(papers) if papers else 0
        if full_text_pct >= 95:
            print("✅ EXCELLENT: Full text extraction (%.1f%%)" % full_text_pct)
            quality_score += 2
        elif full_text_pct >= 80:
            print("⚠️ GOOD: Full text extraction (%.1f%%)" % full_text_pct)
            quality_score += 1
        else:
            print("❌ POOR: Full text extraction (%.1f%%)" % full_text_pct)
        
        # Check human categories
        human_cat_pct = stats['papers_with_human_categories'] * 100 / len(papers) if papers else 0
        if human_cat_pct >= 95:
            print("✅ EXCELLENT: Human categories (%.1f%%)" % human_cat_pct)
            quality_score += 1
        elif human_cat_pct >= 80:
            print("⚠️ GOOD: Human categories (%.1f%%)" % human_cat_pct)
            quality_score += 0.5
        else:
            print("❌ POOR: Human categories (%.1f%%)" % human_cat_pct)
        
        # Check topics extraction
        topics_pct = stats['papers_with_topics'] * 100 / len(papers) if papers else 0
        if topics_pct >= 80:
            print("✅ EXCELLENT: Topic extraction (%.1f%%)" % topics_pct)
            quality_score += 2
        elif topics_pct >= 50:
            print("⚠️ PARTIAL: Topic extraction (%.1f%%)" % topics_pct)
            quality_score += 1
        else:
            print("❌ POOR: Topic extraction (%.1f%%)" % topics_pct)
        
        print(f"\n📈 Overall Quality Score: {quality_score:.1f}/{max_score} ", end="")
        if quality_score >= 4:
            print("⭐⭐⭐⭐⭐ EXCELLENT")
        elif quality_score >= 3:
            print("⭐⭐⭐⭐ GOOD")
        elif quality_score >= 2:
            print("⭐⭐⭐ ACCEPTABLE")
        else:
            print("⭐⭐ NEEDS IMPROVEMENT")
        
        print("\n" + "="*80)
        print(f"Analysis completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*80)
        
        # Export to JSON
        export_data = {
            'collection_name': collection_name,
            'total_papers': total_count,
            'analyzed_papers': len(papers),
            'timestamp': datetime.now().isoformat(),
            'statistics': {
                'avg_text_length': int(avg_text) if stats['text_lengths'] else 0,
                'avg_abstract_length': int(avg_abstract) if stats['abstract_lengths'] else 0,
                'avg_authors': avg_authors if stats['authors_count'] else 0,
                'papers_with_full_text_pct': full_text_pct,
                'papers_with_topics_pct': topics_pct,
                'papers_with_human_categories_pct': human_cat_pct,
                'top_categories_technical': dict(stats['categories_raw'].most_common(10)),
                'top_categories_human': dict(stats['categories_human'].most_common(10)),
                'top_topics': dict(stats['topics'].most_common(20))
            }
        }
        
        with open('collection_analysis.json', 'w', encoding='utf-8') as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)
        print(f"\n📁 Analysis exported to: collection_analysis.json")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    analyze_collection()