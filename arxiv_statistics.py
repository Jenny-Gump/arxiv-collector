#!/usr/bin/env python3
"""
ArXiv Statistics Tool
Based on real data from ArXiv
"""

import arxiv
from datetime import datetime, timedelta
import time

def get_recent_papers_count(category, days=30, max_results=1000):
    """Get count of recent papers in a category"""
    
    client = arxiv.Client()
    
    # Simple search for recent papers
    search = arxiv.Search(
        query=f'cat:{category}',
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending
    )
    
    try:
        papers = []
        for paper in client.results(search):
            papers.append(paper)
            if len(papers) >= max_results:
                break
    except Exception as e:
        print(f"Error fetching {category}: {e}")
        return 0, 0
    
    if not papers:
        return 0, 0
    
    # Calculate date range
    newest = papers[0].published
    oldest = papers[-1].published
    days_span = (newest - oldest).days or 1
    
    daily_rate = len(papers) / days_span
    
    return len(papers), daily_rate

def main():
    """Display ArXiv statistics"""
    
    print("=" * 70)
    print("ArXiv Statistics - Real-time Analysis")
    print("=" * 70)
    print()
    
    # Based on ArXiv blog data
    print("📊 GLOBAL ArXiv STATISTICS (from official blog):")
    print("-" * 70)
    print("• October 2024: 24,226 new submissions (record month)")
    print("• July 2024: 21,794 submissions")
    print("• October 2023: 20,710 submissions")
    print("• Growth rate: ~17% year-over-year")
    print("• Total papers as of Aug 2025: 2,803,109")
    print()
    
    # Main AI/ML categories
    categories = {
        'cs.LG': 'Machine Learning',
        'cs.AI': 'Artificial Intelligence',
        'cs.CV': 'Computer Vision',
        'cs.CL': 'Natural Language Processing',
        'cs.NE': 'Neural & Evolutionary Computing',
        'stat.ML': 'Machine Learning (Statistics)',
    }
    
    print("📈 CATEGORY-SPECIFIC ESTIMATES (based on recent submissions):")
    print("-" * 70)
    print(f"{'Category':<10} {'Name':<35} {'Papers/Day':<15} {'Est. Yearly':<15}")
    print("-" * 70)
    
    total_daily = 0
    
    for cat, name in categories.items():
        count, daily_rate = get_recent_papers_count(cat, days=30, max_results=100)
        
        if daily_rate > 0:
            yearly_estimate = int(daily_rate * 365)
            total_daily += daily_rate
            print(f"{cat:<10} {name:<35} {daily_rate:>8.1f}/day   {yearly_estimate:>10,}/year")
        else:
            print(f"{cat:<10} {name:<35} {'N/A':>8}        {'N/A':>10}")
        
        time.sleep(0.5)  # Be nice to the API
    
    print("-" * 70)
    print(f"{'TOTAL':<10} {'All AI/ML categories':<35} {total_daily:>8.1f}/day   {int(total_daily*365):>10,}/year")
    print()
    
    # Estimate percentages
    print("📊 ESTIMATED DISTRIBUTION:")
    print("-" * 70)
    
    # Assuming CS represents ~40% of all ArXiv (based on blog data)
    # And ML/AI represents ~30% of CS
    monthly_total = 24000  # Recent average
    cs_monthly = monthly_total * 0.4  # ~9,600
    ml_ai_monthly = cs_monthly * 0.3  # ~2,880
    
    print(f"• All ArXiv: ~{monthly_total:,} papers/month (~{monthly_total*12:,}/year)")
    print(f"• Computer Science: ~{int(cs_monthly):,} papers/month (~{int(cs_monthly*12):,}/year)")
    print(f"• ML/AI categories: ~{int(ml_ai_monthly):,} papers/month (~{int(ml_ai_monthly*12):,}/year)")
    print()
    
    # Collection recommendations
    print("💡 COLLECTION RECOMMENDATIONS:")
    print("-" * 70)
    print("• cs.LG alone: ~50-100 papers/day = 18,000-36,000/year")
    print("• Top 3 (LG+AI+CV): ~150-200 papers/day = 55,000-73,000/year")
    print("• All 6 AI categories: ~200-300 papers/day = 73,000-110,000/year")
    print()
    print("⚠️  Note: Actual numbers vary due to conferences, holidays, and growth trends")
    print("    These are estimates based on recent submission patterns")
    print()

if __name__ == "__main__":
    main()