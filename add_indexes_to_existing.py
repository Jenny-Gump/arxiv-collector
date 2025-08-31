#!/usr/bin/env python3
"""
Script to add payload indexes to existing Qdrant collections
This improves search and filtering performance significantly
"""

import logging
from qdrant_manager import QdrantManager
import json

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def add_indexes_to_collection(collection_name: str):
    """
    Add payload indexes to an existing collection
    
    Args:
        collection_name: Name of the collection to add indexes to
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Adding indexes to collection: {collection_name}")
    logger.info(f"{'='*60}")
    
    try:
        # Initialize manager with the collection
        manager = QdrantManager(collection_name=collection_name)
        
        # Get current statistics
        logger.info("\nCurrent collection statistics:")
        stats = manager.get_statistics()
        logger.info(f"Total points: {stats.get('total_points', 'unknown')}")
        logger.info(f"Status: {stats.get('status', 'unknown')}")
        
        # List current indexes (if any)
        logger.info("\nChecking existing indexes...")
        indexes_info = manager.list_indexes()
        logger.info(f"Current indexes: {json.dumps(indexes_info, indent=2)}")
        
        # Add/ensure indexes
        logger.info("\nAdding payload indexes...")
        result = manager.ensure_indexes()
        
        if result:
            logger.info("✅ Indexes added successfully!")
            
            # List indexes again to confirm
            logger.info("\nVerifying indexes...")
            indexes_info = manager.list_indexes()
            logger.info(f"Updated indexes: {json.dumps(indexes_info, indent=2)}")
            
            # Test a simple search with filters
            logger.info("\nTesting search with filters...")
            import numpy as np
            test_vector = np.random.randn(384).tolist()  # Assuming 384-dim vectors
            
            # Try a simple category filter
            results = manager.search_similar(
                dense_vector=test_vector,
                filter_conditions={'categories': ['cs.AI']},
                limit=5
            )
            logger.info(f"Search with category filter returned {len(results)} results")
            
            return True
        else:
            logger.warning("⚠️ Some indexes might not have been created")
            return False
            
    except Exception as e:
        logger.error(f"❌ Error adding indexes: {e}")
        return False

def main():
    """Main execution"""
    collections_to_index = [
        'arxiv_papers',       # Main collection
        'arxiv_papers_full'   # Full text collection (if it exists)
    ]
    
    logger.info("="*80)
    logger.info("QDRANT PAYLOAD INDEX ADDITION SCRIPT")
    logger.info("="*80)
    
    successful = []
    failed = []
    
    for collection_name in collections_to_index:
        logger.info(f"\nProcessing collection: {collection_name}")
        
        try:
            if add_indexes_to_collection(collection_name):
                successful.append(collection_name)
            else:
                failed.append(collection_name)
        except Exception as e:
            logger.error(f"Failed to process {collection_name}: {e}")
            failed.append(collection_name)
    
    # Summary
    logger.info("\n" + "="*80)
    logger.info("SUMMARY")
    logger.info("="*80)
    
    if successful:
        logger.info(f"✅ Successfully indexed collections: {', '.join(successful)}")
    
    if failed:
        logger.info(f"❌ Failed collections: {', '.join(failed)}")
    
    logger.info("\nIndexes created:")
    logger.info("- title (text): Full-text search in paper titles")
    logger.info("- abstract (text): Full-text search in abstracts")
    logger.info("- chunk_text (text): Full-text search in PDF chunks")
    logger.info("- categories (keyword): Exact match for ArXiv categories")
    logger.info("- topics (keyword): Exact match for extracted topics")
    logger.info("- authors (keyword): Exact match for author names")
    logger.info("- arxiv_id (keyword): Exact match for paper IDs")
    logger.info("- published_date (datetime): Date range queries")
    logger.info("- is_chunked (bool): Filter chunked vs non-chunked papers")
    
    logger.info("\nThese indexes will significantly improve:")
    logger.info("1. Text-based search performance")
    logger.info("2. Filtering by categories, topics, and authors")
    logger.info("3. Date range queries")
    logger.info("4. Combined vector + filter searches")

if __name__ == "__main__":
    main()