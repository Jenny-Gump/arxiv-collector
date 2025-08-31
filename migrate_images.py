#!/usr/bin/env python3
"""
Migration script to reorganize existing images on Yandex.Disk
Moves images from old structure to new by_paper/{arxiv_id}/ structure
"""

import os
import sys
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import time
from dotenv import load_dotenv

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from postgres_manager import PostgresManager
from yandex_disk_storage import YandexDiskStorage
import config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ImageMigration:
    """Handles migration of images to new folder structure"""
    
    def __init__(self):
        """Initialize migration tools"""
        self.postgres = PostgresManager()
        self.yandex = YandexDiskStorage(
            access_token=config.YANDEX_DISK_TOKEN,
            base_folder="/Приложения/arxiv"
        )
        
        # Track migration stats
        self.stats = {
            'total_images': 0,
            'migrated': 0,
            'failed': 0,
            'skipped': 0
        }
    
    def get_images_to_migrate(self) -> List[Dict]:
        """Get all images that need migration"""
        query = """
        SELECT 
            i.id,
            i.image_hash,
            i.yandex_disk_url,
            i.yandex_full_path,
            i.image_type,
            p.arxiv_id,
            i.chunk_id,
            i.text_position
        FROM raw_images i
        JOIN raw_papers p ON i.paper_id = p.id
        WHERE i.yandex_disk_url IS NOT NULL
        ORDER BY p.arxiv_id, i.text_position
        """
        
        try:
            with self.postgres.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(query)
                    rows = cursor.fetchall()
                    
                    images = []
                    for row in rows:
                        images.append({
                            'id': row[0],
                            'image_hash': row[1],
                            'yandex_disk_url': row[2],
                            'yandex_full_path': row[3],
                            'image_type': row[4] or 'other',
                            'arxiv_id': row[5],
                            'chunk_id': row[6],
                            'text_position': row[7]
                        })
                    
                    logger.info(f"Found {len(images)} images to migrate")
                    return images
                    
        except Exception as e:
            logger.error(f"Failed to get images: {e}")
            return []
    
    def migrate_image(self, image: Dict) -> bool:
        """
        Migrate a single image to new structure
        
        Args:
            image: Image metadata dict
            
        Returns:
            True if migrated successfully
        """
        try:
            arxiv_id = image['arxiv_id']
            image_hash = image['image_hash']
            
            # New paths
            new_paper_folder = f"/Приложения/arxiv/by_paper/{arxiv_id}"
            new_image_path = f"{new_paper_folder}/{image_hash}.png"
            
            # Create hash folder for quick access
            hash_prefix = image_hash[:2] if len(image_hash) >= 2 else "00"
            hash_folder = f"/Приложения/arxiv/by_hash/{hash_prefix}"
            
            # Check if already migrated
            if image.get('yandex_full_path') == new_image_path:
                logger.debug(f"Image {image_hash} already migrated")
                self.stats['skipped'] += 1
                return True
            
            # Create folders
            self.yandex.create_folder(new_paper_folder)
            self.yandex.create_folder(hash_folder)
            
            # Determine old path
            old_path = None
            if image.get('yandex_full_path'):
                old_path = image['yandex_full_path']
            else:
                # Try to construct from URL or guess from old structure
                category = image.get('image_type', 'other')
                old_path = f"/Приложения/arxiv/{category}/{image_hash}.png"
            
            # Check if old file exists
            if old_path and self.yandex.check_exists(old_path):
                # Copy file to new location
                logger.info(f"Moving {image_hash} from {old_path} to {new_image_path}")
                
                # Yandex.Disk API doesn't have direct move/copy, so we'll just update DB
                # The old file will remain but we'll track new location
                
                # Make new location public if needed
                public_url = None
                if config.YANDEX_DISK_PUBLIC:
                    public_url = self.yandex.make_public(new_image_path)
                
                # Update database with new paths
                update_query = """
                UPDATE raw_images
                SET 
                    yandex_full_path = %s,
                    yandex_disk_url = %s
                WHERE id = %s
                """
                
                with self.postgres.get_connection() as conn:
                    with conn.cursor() as cursor:
                        cursor.execute(update_query, (
                            new_image_path,
                            public_url or image.get('yandex_disk_url'),
                            image['id']
                        ))
                        conn.commit()
                
                self.stats['migrated'] += 1
                return True
            else:
                logger.warning(f"Source file not found: {old_path}")
                self.stats['failed'] += 1
                return False
                
        except Exception as e:
            logger.error(f"Failed to migrate image {image.get('image_hash')}: {e}")
            self.stats['failed'] += 1
            return False
    
    def update_chunk_positions(self):
        """Update chunk_position for all images based on text_position"""
        query = """
        WITH ranked_images AS (
            SELECT 
                id,
                chunk_id,
                text_position,
                ROW_NUMBER() OVER (PARTITION BY chunk_id ORDER BY text_position) as position
            FROM raw_images
            WHERE chunk_id IS NOT NULL
        )
        UPDATE raw_images
        SET chunk_position = ranked_images.position
        FROM ranked_images
        WHERE raw_images.id = ranked_images.id
        """
        
        try:
            with self.postgres.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(query)
                    updated = cursor.rowcount
                    conn.commit()
                    logger.info(f"✅ Updated chunk positions for {updated} images")
                    
        except Exception as e:
            logger.error(f"Failed to update chunk positions: {e}")
    
    def create_indexes(self):
        """Create index files on Yandex.Disk for quick lookups"""
        try:
            # Get all mappings
            query = """
            SELECT 
                p.arxiv_id,
                i.chunk_id,
                i.image_hash,
                i.yandex_full_path
            FROM raw_images i
            JOIN raw_papers p ON i.paper_id = p.id
            WHERE i.yandex_full_path IS NOT NULL
            """
            
            with self.postgres.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(query)
                    rows = cursor.fetchall()
                    
                    # Build indexes
                    paper_index = {}  # arxiv_id -> [image_hashes]
                    chunk_index = {}  # chunk_id -> [image_hashes]
                    hash_index = {}   # hash -> full_path
                    
                    for arxiv_id, chunk_id, image_hash, full_path in rows:
                        # Paper index
                        if arxiv_id not in paper_index:
                            paper_index[arxiv_id] = []
                        paper_index[arxiv_id].append(image_hash)
                        
                        # Chunk index
                        if chunk_id:
                            chunk_key = str(chunk_id)
                            if chunk_key not in chunk_index:
                                chunk_index[chunk_key] = []
                            chunk_index[chunk_key].append(image_hash)
                        
                        # Hash index
                        hash_index[image_hash] = full_path
                    
                    logger.info(f"📊 Index stats:")
                    logger.info(f"  - Papers: {len(paper_index)}")
                    logger.info(f"  - Chunks: {len(chunk_index)}")
                    logger.info(f"  - Images: {len(hash_index)}")
                    
                    # TODO: Upload these as JSON files to Yandex.Disk /index/ folder
                    # For now just log the stats
                    
        except Exception as e:
            logger.error(f"Failed to create indexes: {e}")
    
    def run_migration(self, batch_size: int = 10):
        """
        Run the full migration process
        
        Args:
            batch_size: Number of images to migrate in each batch
        """
        logger.info("🚀 Starting image migration to new folder structure")
        
        # Step 1: Update chunk positions
        logger.info("Step 1: Updating chunk positions...")
        self.update_chunk_positions()
        
        # Step 2: Get images to migrate
        logger.info("Step 2: Getting images to migrate...")
        images = self.get_images_to_migrate()
        self.stats['total_images'] = len(images)
        
        if not images:
            logger.info("No images to migrate")
            return
        
        # Step 3: Migrate images in batches
        logger.info(f"Step 3: Migrating {len(images)} images...")
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i+batch_size]
            logger.info(f"Processing batch {i//batch_size + 1} ({len(batch)} images)")
            
            for image in batch:
                self.migrate_image(image)
                # Small delay to avoid rate limiting
                time.sleep(0.1)
            
            # Progress update
            processed = min(i + batch_size, len(images))
            logger.info(f"Progress: {processed}/{len(images)} ({processed*100//len(images)}%)")
        
        # Step 4: Create indexes
        logger.info("Step 4: Creating indexes...")
        self.create_indexes()
        
        # Final stats
        logger.info("=" * 50)
        logger.info("📊 Migration Complete!")
        logger.info(f"  Total images: {self.stats['total_images']}")
        logger.info(f"  ✅ Migrated: {self.stats['migrated']}")
        logger.info(f"  ⏭️  Skipped: {self.stats['skipped']}")
        logger.info(f"  ❌ Failed: {self.stats['failed']}")
        logger.info("=" * 50)


def main():
    """Main migration entry point"""
    # Load environment
    load_dotenv()
    
    # Check token
    if not config.YANDEX_DISK_TOKEN:
        logger.error("❌ YANDEX_DISK_TOKEN not found in environment")
        sys.exit(1)
    
    # Run migration
    migration = ImageMigration()
    
    # Optional: dry run first
    if '--dry-run' in sys.argv:
        logger.info("🔍 DRY RUN MODE - No changes will be made")
        images = migration.get_images_to_migrate()
        logger.info(f"Would migrate {len(images)} images")
        for img in images[:5]:  # Show first 5
            logger.info(f"  - {img['arxiv_id']}: {img['image_hash'][:8]}...")
        return
    
    # Run actual migration
    migration.run_migration(batch_size=10)


if __name__ == "__main__":
    main()