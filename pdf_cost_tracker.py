"""
PDF Cost Tracker for Firecrawl API
Tracks credits usage and costs for PDF processing
"""
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

class PDFCostTracker:
    """Track Firecrawl API usage and costs for PDF processing"""
    
    def __init__(self, log_file: str = 'logs/firecrawl_usage.jsonl'):
        """
        Initialize PDF cost tracker
        
        Args:
            log_file: Path to JSONL log file for tracking usage
        """
        self.log_file = Path(log_file)
        self.credit_per_page = 1  # Firecrawl pricing: 1 credit per page
        
        # Ensure log directory exists
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        
    def log_pdf_processing(self, 
                          arxiv_id: str, 
                          pages: int, 
                          markdown_size: int, 
                          success: bool = True,
                          error: Optional[str] = None,
                          processing_time: Optional[float] = None):
        """
        Log PDF processing details
        
        Args:
            arxiv_id: ArXiv paper ID
            pages: Number of pages processed
            markdown_size: Size of resulting markdown in bytes
            success: Whether processing was successful
            error: Error message if processing failed
            processing_time: Time taken to process in seconds
        """
        entry = {
            'timestamp': datetime.now().isoformat(),
            'arxiv_id': arxiv_id,
            'pages': pages,
            'credits_used': pages * self.credit_per_page,
            'markdown_size': markdown_size,
            'success': success,
            'source': 'pdf_firecrawl'
        }
        
        if error:
            entry['error'] = error
        if processing_time:
            entry['processing_time_seconds'] = processing_time
        
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(entry) + '\n')
    
    def get_statistics(self, last_n: int = 20) -> Dict:
        """
        Get cost statistics for last N papers
        
        Args:
            last_n: Number of recent papers to analyze
            
        Returns:
            Dictionary with usage statistics
        """
        if not self.log_file.exists():
            return {
                'papers_processed': 0,
                'total_pages': 0,
                'total_credits': 0,
                'total_markdown_kb': 0,
                'avg_pages_per_paper': 0,
                'avg_credits_per_paper': 0,
                'success_rate': 0,
                'error_count': 0
            }
            
        entries = []
        with open(self.log_file, 'r') as f:
            for line in f:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        
        # Take last N entries
        recent = entries[-last_n:] if len(entries) > last_n else entries
        
        if not recent:
            return {
                'papers_processed': 0,
                'total_pages': 0,
                'total_credits': 0,
                'total_markdown_kb': 0,
                'avg_pages_per_paper': 0,
                'avg_credits_per_paper': 0,
                'success_rate': 0,
                'error_count': 0
            }
            
        total_pages = sum(e.get('pages', 0) for e in recent)
        total_credits = sum(e.get('credits_used', 0) for e in recent)
        total_markdown = sum(e.get('markdown_size', 0) for e in recent)
        successful = sum(1 for e in recent if e.get('success', False))
        errors = sum(1 for e in recent if not e.get('success', True))
        
        return {
            'papers_processed': len(recent),
            'total_pages': total_pages,
            'total_credits': total_credits,
            'total_markdown_kb': total_markdown / 1024,
            'avg_pages_per_paper': total_pages / len(recent) if recent else 0,
            'avg_credits_per_paper': total_credits / len(recent) if recent else 0,
            'credits_per_page_ratio': total_credits / total_pages if total_pages else 1,
            'success_rate': (successful / len(recent) * 100) if recent else 0,
            'error_count': errors,
            'avg_processing_time': sum(e.get('processing_time_seconds', 0) for e in recent) / len(recent) if recent else 0
        }
    
    def get_daily_usage(self) -> Dict[str, Dict]:
        """
        Get usage statistics grouped by day
        
        Returns:
            Dictionary with daily usage statistics
        """
        if not self.log_file.exists():
            return {}
        
        daily_stats = {}
        
        with open(self.log_file, 'r') as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    timestamp = datetime.fromisoformat(entry['timestamp'])
                    date_key = timestamp.date().isoformat()
                    
                    if date_key not in daily_stats:
                        daily_stats[date_key] = {
                            'papers': 0,
                            'pages': 0,
                            'credits': 0,
                            'markdown_kb': 0,
                            'errors': 0
                        }
                    
                    daily_stats[date_key]['papers'] += 1
                    daily_stats[date_key]['pages'] += entry.get('pages', 0)
                    daily_stats[date_key]['credits'] += entry.get('credits_used', 0)
                    daily_stats[date_key]['markdown_kb'] += entry.get('markdown_size', 0) / 1024
                    if not entry.get('success', True):
                        daily_stats[date_key]['errors'] += 1
                        
                except (json.JSONDecodeError, KeyError):
                    continue
        
        return daily_stats
    
    def estimate_cost(self, pages: int, credit_price: float = 0.001) -> float:
        """
        Estimate cost for processing given number of pages
        
        Args:
            pages: Number of pages to process
            credit_price: Price per credit in USD
            
        Returns:
            Estimated cost in USD
        """
        credits_needed = pages * self.credit_per_page
        return credits_needed * credit_price
    
    def print_summary(self):
        """Print a formatted summary of usage statistics"""
        stats = self.get_statistics(last_n=50)
        daily = self.get_daily_usage()
        
        print("\n" + "="*60)
        print("📊 FIRECRAWL PDF PROCESSING STATISTICS")
        print("="*60)
        
        print(f"\n📄 Overall Statistics (Last {stats['papers_processed']} papers):")
        print(f"  • Papers processed: {stats['papers_processed']}")
        print(f"  • Total pages: {stats['total_pages']}")
        print(f"  • Total credits used: {stats['total_credits']}")
        print(f"  • Total markdown size: {stats['total_markdown_kb']:.2f} KB")
        print(f"  • Average pages per paper: {stats['avg_pages_per_paper']:.1f}")
        print(f"  • Average credits per paper: {stats['avg_credits_per_paper']:.1f}")
        print(f"  • Success rate: {stats['success_rate']:.1f}%")
        print(f"  • Errors: {stats['error_count']}")
        print(f"  • Avg processing time: {stats['avg_processing_time']:.2f}s")
        
        if daily:
            print("\n📅 Daily Usage:")
            for date, data in sorted(daily.items())[-7:]:  # Last 7 days
                print(f"  {date}: {data['papers']} papers, {data['pages']} pages, "
                      f"{data['credits']} credits, {data['errors']} errors")
        
        # Cost estimation
        total_cost = self.estimate_cost(stats['total_pages'])
        print(f"\n💰 Estimated Cost (at $0.001/credit): ${total_cost:.2f}")
        print("="*60)


if __name__ == "__main__":
    # Test the tracker
    tracker = PDFCostTracker()
    
    # Print current statistics
    tracker.print_summary()
    
    # Test logging
    print("\n📝 Testing log entry...")
    tracker.log_pdf_processing(
        arxiv_id="2401.12345",
        pages=25,
        markdown_size=150000,
        success=True,
        processing_time=12.5
    )
    print("✅ Test entry logged successfully")