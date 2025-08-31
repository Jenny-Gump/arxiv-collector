#!/usr/bin/env python3
"""
Test the enhanced HTML processor with timeout and retry fixes
"""

import logging
import sys
from enhanced_html_processor import EnhancedHTMLProcessor

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def test_problematic_article():
    """Test with the article that caused the hang"""
    
    # The problematic article that caused the hang
    arxiv_id = "2508.15716"
    
    print(f"\n{'='*60}")
    print(f"Testing with problematic article: {arxiv_id}")
    print(f"{'='*60}\n")
    
    # Initialize processor with shorter timeout and fewer retries for testing
    processor = EnhancedHTMLProcessor(
        timeout=10,  # 10 seconds timeout
        max_retries=2  # Only 2 retries for faster testing
    )
    
    # Check all HTML sources
    print("Checking HTML sources availability...")
    sources = processor.check_all_html_sources(arxiv_id)
    
    for name, info in sources.items():
        status = "✅" if info.get('available') else "❌"
        error = f" ({info.get('error', '')})" if not info.get('available') else ""
        print(f"  {status} {name}: {info['url']}{error}")
    
    print("\n" + "-"*40 + "\n")
    
    # Try ar5iv specifically (the source that hung)
    print("Testing ar5iv.org specifically...")
    ar5iv_url = f"https://ar5iv.org/html/{arxiv_id}"
    
    result = processor.process_html(ar5iv_url, arxiv_id)
    
    if result and result.get('success'):
        print(f"✅ Successfully processed!")
        print(f"   Content length: {len(result.get('content', ''))}")
        print(f"   Images found: {len(result.get('images', []))}")
    else:
        print(f"❌ Failed to process")
        if result:
            print(f"   Error: {result.get('metadata', {}).get('error', 'Unknown error')}")
    
    print("\n" + "-"*40 + "\n")
    
    # Try with fallback
    print("Testing with automatic fallback...")
    result = processor.process_with_fallback(arxiv_id)
    
    if result and result.get('success'):
        print(f"✅ Successfully processed with fallback!")
        print(f"   Source used: {result.get('source_name', 'unknown')}")
        print(f"   Content length: {len(result.get('content', ''))}")
        print(f"   Images found: {len(result.get('images', []))}")
    else:
        print(f"❌ Failed to process even with fallback")
        if result:
            print(f"   Error: {result.get('metadata', {}).get('error', 'Unknown error')}")

def test_normal_article():
    """Test with a normal article to ensure we didn't break anything"""
    
    arxiv_id = "2508.15674"  # The article that worked before
    
    print(f"\n{'='*60}")
    print(f"Testing with normal article: {arxiv_id}")
    print(f"{'='*60}\n")
    
    processor = EnhancedHTMLProcessor(timeout=30, max_retries=3)
    
    result = processor.process_with_fallback(arxiv_id)
    
    if result and result.get('success'):
        print(f"✅ Successfully processed!")
        print(f"   Source used: {result.get('source_name', 'unknown')}")
        print(f"   Content length: {len(result.get('content', ''))}")
        print(f"   Images found: {len(result.get('images', []))}")
    else:
        print(f"❌ Failed to process")
        if result:
            print(f"   Error: {result.get('metadata', {}).get('error', 'Unknown error')}")

if __name__ == "__main__":
    try:
        # Test the problematic article
        test_problematic_article()
        
        # Test a normal article
        test_normal_article()
        
        print(f"\n{'='*60}")
        print("✅ Tests completed!")
        print(f"{'='*60}")
        
    except KeyboardInterrupt:
        print("\n\n⚠️ Test interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)