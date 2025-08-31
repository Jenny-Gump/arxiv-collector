#!/usr/bin/env python3
"""
Full collection script for ALL arXiv papers in specified categories
Collects everything available from arXiv
"""

import os
import sys
import time
import logging
from datetime import datetime, timedelta
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

# Import main collector
from main import ArxivCollector

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('full_collection.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Categories to collect
CATEGORIES = [
    'cs.LG',     # Machine Learning
    'stat.ML',   # Statistical Machine Learning  
    'cs.AI',     # Artificial Intelligence
    'cs.DB',     # Databases
    'cs.DC',     # Distributed Computing
    'cs.DS',     # Data Structures
    'cs.IR',     # Information Retrieval
]

def collect_all_papers():
    """Collect ALL available papers from specified categories"""
    
    logger.info("=" * 80)
    logger.info("STARTING FULL ARXIV COLLECTION")
    logger.info(f"Categories: {', '.join(CATEGORIES)}")
    logger.info(f"Start time: {datetime.now()}")
    logger.info("=" * 80)
    
    # Initialize collector
    try:
        collector = ArxivCollector()
    except Exception as e:
        logger.error(f"Failed to initialize collector: {e}")
        return 1
    
    total_results = {
        'total_papers': 0,
        'new_papers': 0,
        'failed_papers': 0,
        'categories_processed': []
    }
    
    try:
        # Process each category
        for category in CATEGORIES:
            logger.info(f"\n{'='*60}")
            logger.info(f"Processing category: {category}")
            logger.info(f"{'='*60}")
            
            # Collect papers for this category (no limit)
            results = collector.collect_papers(
                categories=[category],
                resume=True  # Resume from checkpoint if available
            )
            
            # Update totals
            total_results['total_papers'] += results.get('processed', 0)
            total_results['new_papers'] += results.get('new_papers', 0)
            total_results['failed_papers'] += results.get('failed_papers', 0)
            total_results['categories_processed'].append(category)
            
            logger.info(f"Category {category} complete:")
            logger.info(f"  - Processed: {results.get('processed', 0)}")
            logger.info(f"  - New: {results.get('new_papers', 0)}")
            logger.info(f"  - Failed: {results.get('failed_papers', 0)}")
            
            # Small delay between categories
            if category != CATEGORIES[-1]:
                logger.info("Pausing 5 seconds before next category...")
                time.sleep(5)
        
        # Final summary
        logger.info("\n" + "=" * 80)
        logger.info("COLLECTION COMPLETE - FINAL SUMMARY")
        logger.info("=" * 80)
        logger.info(f"Total papers processed: {total_results['total_papers']}")
        logger.info(f"New papers added: {total_results['new_papers']}")
        logger.info(f"Failed papers: {total_results['failed_papers']}")
        logger.info(f"Categories processed: {', '.join(total_results['categories_processed'])}")
        
        # Get collection stats
        stats = collector.get_stats()
        logger.info(f"\nQdrant collection stats:")
        logger.info(f"  - Total papers in database: {stats.get('points_count', 0)}")
        logger.info(f"  - Vector dimension: {stats.get('vectors_count', 0)}")
        
        logger.info(f"\nEnd time: {datetime.now()}")
        
    except KeyboardInterrupt:
        logger.info("\n⏹️ Collection interrupted by user")
        logger.info(f"Partial results: {total_results['total_papers']} papers processed")
        
    except Exception as e:
        logger.error(f"Collection error: {e}")
        return 1
        
    finally:
        collector.cleanup()
    
    return 0

if __name__ == "__main__":
    exit(collect_all_papers())