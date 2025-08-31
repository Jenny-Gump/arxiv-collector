#!/usr/bin/env python3
"""
Validation script for Image Search System (v4.1.0)
Tests that images are properly saved and linked to chunks during search
"""

import sys
import os
from pathlib import Path
import logging
from typing import List, Dict, Any
from dotenv import load_dotenv

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from image_search_system import ImageSearchSystem
from postgres_manager import PostgresManager
from qdrant_manager import QdrantManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ImageSearchValidator:
    """Validates image search system functionality"""
    
    def __init__(self):
        """Initialize validation tools"""
        load_dotenv()
        self.search = ImageSearchSystem()
        self.postgres = PostgresManager()
        self.qdrant = QdrantManager()
        
        self.results = {
            'passed': [],
            'failed': [],
            'warnings': []
        }
    
    def validate_yandex_storage(self) -> bool:
        """Check that images are saved to Yandex.Disk with correct structure"""
        logger.info("\n=== Validating Yandex.Disk Storage ===")
        
        try:
            with self.postgres.get_connection() as conn:
                with conn.cursor() as cur:
                    # Check recent images
                    cur.execute("""
                        SELECT 
                            COUNT(*) as total,
                            COUNT(yandex_disk_url) as with_url,
                            COUNT(yandex_disk_path) as with_path,
                            COUNT(CASE WHEN yandex_disk_path LIKE '/Приложения/arxiv/by_paper/%' THEN 1 END) as new_structure
                        FROM raw_images
                        WHERE created_at > NOW() - INTERVAL '7 days'
                    """)
                    
                    row = cur.fetchone()
                    total, with_url, with_path, new_structure = row
                    
                    logger.info(f"Recent images (last 7 days):")
                    logger.info(f"  Total: {total}")
                    logger.info(f"  With Yandex URL: {with_url}")
                    logger.info(f"  With full path: {with_path}")
                    logger.info(f"  Using new structure: {new_structure}")
                    
                    # Check criteria
                    if total > 0:
                        url_rate = (with_url / total) * 100
                        path_rate = (with_path / total) * 100
                        structure_rate = (new_structure / total) * 100
                        
                        if path_rate == 100:
                            self.results['passed'].append("✅ All new images have yandex_disk_path")
                        else:
                            self.results['failed'].append(f"❌ Only {path_rate:.1f}% have yandex_disk_path")
                        
                        if structure_rate == 100:
                            self.results['passed'].append("✅ All use new /by_paper/ structure")
                        elif structure_rate > 0:
                            self.results['warnings'].append(f"⚠️ Only {structure_rate:.1f}% use new structure")
                        else:
                            self.results['failed'].append("❌ No images use new structure")
                    else:
                        self.results['warnings'].append("⚠️ No recent images to validate")
                    
                    return len(self.results['failed']) == 0
                    
        except Exception as e:
            logger.error(f"Failed to validate Yandex storage: {e}")
            self.results['failed'].append(f"❌ Exception during validation: {e}")
            return False
    
    def validate_search_integration(self) -> bool:
        """Check that search returns correct images for chunks"""
        logger.info("\n=== Validating Search Integration ===")
        
        try:
            # Test search
            test_queries = [
                "deep learning transformer",
                "neural network architecture",
                "attention mechanism"
            ]
            
            for query in test_queries:
                logger.info(f"\nTesting query: '{query}'")
                results = self.search.search_with_images(query, limit=3)
                
                if not results:
                    logger.warning(f"  No results for '{query}'")
                    continue
                
                for i, result in enumerate(results, 1):
                    logger.info(f"  Result {i}: {result.arxiv_id}")
                    logger.info(f"    Score: {result.score:.3f}")
                    logger.info(f"    Images: {len(result.images)}")
                    
                    # Validate images match database
                    if result.chunk_id:
                        with self.postgres.get_connection() as conn:
                            with conn.cursor() as cur:
                                cur.execute("""
                                    SELECT COUNT(*) FROM raw_images 
                                    WHERE chunk_id = %s
                                """, (result.chunk_id,))
                                db_count = cur.fetchone()[0]
                                
                                if db_count == len(result.images):
                                    logger.info(f"    ✅ Image count matches DB ({db_count})")
                                else:
                                    logger.error(f"    ❌ Mismatch: DB has {db_count}, returned {len(result.images)}")
                                    self.results['failed'].append(f"Image count mismatch for chunk {result.chunk_id}")
            
            self.results['passed'].append("✅ Search integration working")
            return True
            
        except Exception as e:
            logger.error(f"Failed to validate search: {e}")
            self.results['failed'].append(f"❌ Search validation failed: {e}")
            return False
    
    def validate_qdrant_payloads(self) -> bool:
        """Check that image_positions are stored in Qdrant"""
        logger.info("\n=== Validating Qdrant Payloads ===")
        
        try:
            # Get sample points from Qdrant
            points, _ = self.qdrant.client.scroll(
                collection_name=self.qdrant.collection_name,
                limit=20,
                with_payload=True
            )
            
            chunks_with_images = 0
            chunks_with_positions = 0
            mismatches = []
            
            for point in points:
                chunk_id = point.payload.get('chunk_id')
                image_positions = point.payload.get('image_positions', [])
                
                if chunk_id:
                    # Check database for images
                    with self.postgres.get_connection() as conn:
                        with conn.cursor() as cur:
                            cur.execute("""
                                SELECT COUNT(*) FROM raw_images 
                                WHERE chunk_id = %s
                            """, (chunk_id,))
                            db_images = cur.fetchone()[0]
                            
                            if db_images > 0:
                                chunks_with_images += 1
                                if len(image_positions) > 0:
                                    chunks_with_positions += 1
                                else:
                                    mismatches.append(chunk_id)
            
            logger.info(f"Chunks with images in DB: {chunks_with_images}")
            logger.info(f"Chunks with image_positions in Qdrant: {chunks_with_positions}")
            
            if chunks_with_images > 0:
                sync_rate = (chunks_with_positions / chunks_with_images) * 100
                if sync_rate >= 90:
                    self.results['passed'].append(f"✅ {sync_rate:.1f}% chunks have image_positions")
                elif sync_rate >= 70:
                    self.results['warnings'].append(f"⚠️ Only {sync_rate:.1f}% have image_positions")
                else:
                    self.results['failed'].append(f"❌ Low sync rate: {sync_rate:.1f}%")
                    
                if mismatches:
                    logger.warning(f"Chunks missing positions: {mismatches[:5]}...")
            else:
                self.results['warnings'].append("⚠️ No chunks with images found in sample")
            
            return len(mismatches) == 0
            
        except Exception as e:
            logger.error(f"Failed to validate Qdrant: {e}")
            self.results['failed'].append(f"❌ Qdrant validation failed: {e}")
            return False
    
    def run_full_validation(self):
        """Run all validation tests"""
        logger.info("=" * 60)
        logger.info("🔍 IMAGE SEARCH SYSTEM VALIDATION v4.1.0")
        logger.info("=" * 60)
        
        # Run tests
        storage_ok = self.validate_yandex_storage()
        search_ok = self.validate_search_integration()
        qdrant_ok = self.validate_qdrant_payloads()
        
        # Print results
        logger.info("\n" + "=" * 60)
        logger.info("📊 VALIDATION RESULTS")
        logger.info("=" * 60)
        
        if self.results['passed']:
            logger.info("\n✅ PASSED:")
            for msg in self.results['passed']:
                logger.info(f"  {msg}")
        
        if self.results['warnings']:
            logger.info("\n⚠️ WARNINGS:")
            for msg in self.results['warnings']:
                logger.info(f"  {msg}")
        
        if self.results['failed']:
            logger.info("\n❌ FAILED:")
            for msg in self.results['failed']:
                logger.info(f"  {msg}")
        
        # Overall status
        logger.info("\n" + "=" * 60)
        if not self.results['failed']:
            logger.info("🎉 VALIDATION PASSED - System is ready!")
        elif len(self.results['failed']) <= 2:
            logger.info("⚠️ PARTIAL PASS - Minor issues found")
        else:
            logger.info("❌ VALIDATION FAILED - Critical issues detected")
        logger.info("=" * 60)
        
        return len(self.results['failed']) == 0


def main():
    """Main entry point"""
    validator = ImageSearchValidator()
    success = validator.run_full_validation()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()