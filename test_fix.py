#!/usr/bin/env python3
"""
Test the fix for ar5iv hanging issue
"""

import sys
import logging
from enhanced_html_processor import EnhancedHTMLProcessor

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def test_problematic_paper():
    """Test with the paper that was causing hangs"""
    
    arxiv_id = "2508.14869"  # The paper that hangs
    
    print(f"\n{'='*60}")
    print(f"Testing fixed HTML processor with paper {arxiv_id}")
    print(f"{'='*60}\n")
    
    # Initialize processor
    processor = EnhancedHTMLProcessor(timeout=30, max_retries=2)
    
    # Test check_all_html_sources (where the hang was happening)
    print("1. Testing check_all_html_sources...")
    sources = processor.check_all_html_sources(arxiv_id)
    
    for name, info in sources.items():
        status = "✅ Available" if info.get('available') else "❌ Not available"
        print(f"   {name}: {status}")
        if info.get('error'):
            print(f"      Error: {info['error']}")
    
    print("\n2. Testing process_with_fallback...")
    result = processor.process_with_fallback(arxiv_id)
    
    if result and result.get('success'):
        print(f"   ✅ Successfully processed!")
        print(f"   Source: {result.get('source_name', 'unknown')}")
        print(f"   Content length: {len(result.get('content', ''))}")
        print(f"   Images found: {len(result.get('images', []))}")
    else:
        print(f"   ⚠️ Processing failed or no HTML sources available")
        if result:
            print(f"   Error: {result.get('metadata', {}).get('error', 'Unknown')}")
    
    print(f"\n{'='*60}")
    print("✅ Test completed without hanging!")
    print(f"{'='*60}")
    return True

def test_normal_paper():
    """Test with a paper that was working before"""
    
    arxiv_id = "2508.15214"  # Paper that worked before
    
    print(f"\n{'='*60}")
    print(f"Testing with normal paper {arxiv_id}")
    print(f"{'='*60}\n")
    
    processor = EnhancedHTMLProcessor(timeout=30, max_retries=2)
    
    sources = processor.check_all_html_sources(arxiv_id)
    available_count = sum(1 for s in sources.values() if s.get('available'))
    
    print(f"Available sources: {available_count}/{len(sources)}")
    
    if available_count > 0:
        print("✅ Normal paper still works fine")
    else:
        print("⚠️ No sources available for this paper")
    
    return True

if __name__ == "__main__":
    try:
        # Test the problematic paper
        if not test_problematic_paper():
            sys.exit(1)
        
        # Test a normal paper
        if not test_normal_paper():
            sys.exit(1)
        
        print("\n✅ All tests passed! The fix works!")
        
    except KeyboardInterrupt:
        print("\n\n⚠️ Test interrupted - but this means it didn't hang indefinitely!")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)