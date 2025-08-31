#!/usr/bin/env python3
"""
Migration script to transfer existing data to PostgreSQL
Migrates from:
1. SQLite images.db
2. Qdrant vector database
3. Local image files
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any
import hashlib
from datetime import datetime
import sqlite3

from postgres_manager import PostgresManager
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, MatchValue
import config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DataMigrator:
    """Migrates existing data to PostgreSQL"""
    
    def __init__(self):
        self.postgres = PostgresManager()
        self.qdrant = QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)
        self.collection_name = config.QDRANT_COLLECTION_NAME
        
    def migrate_from_qdrant(self):
        """Migrate papers from Qdrant to PostgreSQL"""
        logger.info("Starting Qdrant migration...")
        
        try:
            # Get collection info
            collection = self.qdrant.get_collection(self.collection_name)
            total_points = collection.points_count
            logger.info(f"Found {total_points} points in Qdrant collection")
            
            # Get unique papers
            unique_papers = set()
            offset = None
            batch_size = 100
            
            while True:
                # Scroll through all points
                records, offset = self.qdrant.scroll(
                    collection_name=self.collection_name,
                    limit=batch_size,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False
                )
                
                if not records:
                    break
                
                for record in records:
                    if record.payload and 'arxiv_id' in record.payload:
                        unique_papers.add(record.payload['arxiv_id'])
                
                if offset is None:
                    break
            
            logger.info(f"Found {len(unique_papers)} unique papers in Qdrant")
            
            # Migrate each paper
            migrated = 0
            for arxiv_id in unique_papers:
                try:
                    # Get all chunks for this paper
                    chunks = self._get_paper_chunks_from_qdrant(arxiv_id)
                    if not chunks:
                        continue
                    
                    # Reconstruct paper data from chunks
                    paper_data = self._reconstruct_paper_from_chunks(arxiv_id, chunks)
                    
                    # Store in PostgreSQL
                    paper_id = self.postgres.store_raw_paper(paper_data)
                    
                    # Store chunks with references to Qdrant points
                    chunk_data = []
                    for i, chunk in enumerate(chunks):
                        chunk_data.append({
                            'chunk_index': i,
                            'total_chunks': len(chunks),
                            'chunk_text': chunk['payload'].get('text', ''),
                            'enriched_text': chunk['payload'].get('enriched_text', ''),
                            'section_title': chunk['payload'].get('section', ''),
                            'qdrant_point_id': str(chunk['id']),
                            'has_images': chunk['payload'].get('has_images', False),
                            'image_refs': chunk['payload'].get('image_refs', [])
                        })
                    
                    if chunk_data:
                        self.postgres.store_paper_chunks(paper_id, chunk_data)
                    
                    # Update sync status
                    self.postgres.update_sync_status(
                        paper_id, 'synced', 
                        chunks_synced=len(chunks),
                        embeddings_synced=len(chunks)
                    )
                    
                    migrated += 1
                    logger.info(f"Migrated paper {arxiv_id} ({migrated}/{len(unique_papers)})")
                    
                except Exception as e:
                    logger.error(f"Failed to migrate paper {arxiv_id}: {e}")
                    continue
            
            logger.info(f"✅ Migrated {migrated} papers from Qdrant")
            
        except Exception as e:
            logger.error(f"Qdrant migration failed: {e}")
    
    def _get_paper_chunks_from_qdrant(self, arxiv_id: str) -> List[Dict]:
        """Get all chunks for a paper from Qdrant"""
        chunks = []
        offset = None
        
        while True:
            records, offset = self.qdrant.scroll(
                collection_name=self.collection_name,
                scroll_filter={
                    "must": [
                        FieldCondition(
                            key="arxiv_id",
                            match=MatchValue(value=arxiv_id)
                        )
                    ]
                },
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
            
            if not records:
                break
            
            for record in records:
                chunks.append({
                    'id': record.id,
                    'payload': record.payload
                })
            
            if offset is None:
                break
        
        # Sort by chunk index if available
        chunks.sort(key=lambda x: x['payload'].get('chunk_index', 0))
        
        return chunks
    
    def _reconstruct_paper_from_chunks(self, arxiv_id: str, chunks: List[Dict]) -> Dict:
        """Reconstruct paper data from Qdrant chunks"""
        # Get metadata from first chunk
        first_chunk = chunks[0]['payload'] if chunks else {}
        
        # Combine all chunk texts
        full_text = '\n\n'.join([
            chunk['payload'].get('text', '') 
            for chunk in chunks
        ])
        
        paper_data = {
            'arxiv_id': arxiv_id,
            'title': first_chunk.get('title', f'Paper {arxiv_id}'),
            'abstract': first_chunk.get('abstract', ''),
            'authors': first_chunk.get('authors', []),
            'categories': first_chunk.get('categories', []),
            'full_text': full_text,
            'source_type': first_chunk.get('source_type', 'qdrant_migration'),
            'pdf_url': first_chunk.get('pdf_url', f'https://arxiv.org/pdf/{arxiv_id}.pdf'),
            'processing_status': 'migrated',
            'qdrant_collection': self.collection_name,
            'qdrant_points_count': len(chunks)
        }
        
        # Add dates if available
        if 'published_date' in first_chunk:
            paper_data['published_date'] = first_chunk['published_date']
        if 'updated_date' in first_chunk:
            paper_data['updated_date'] = first_chunk['updated_date']
        
        return paper_data
    
    def migrate_from_sqlite(self):
        """Migrate images from SQLite to PostgreSQL"""
        sqlite_path = Path('images.db')
        
        if not sqlite_path.exists():
            logger.info("No SQLite database found, skipping SQLite migration")
            return
        
        logger.info("Starting SQLite migration...")
        
        try:
            self.postgres.migrate_from_sqlite(str(sqlite_path))
            logger.info("✅ SQLite migration complete")
        except Exception as e:
            logger.error(f"SQLite migration failed: {e}")
    
    def migrate_local_images(self):
        """Migrate local image files to PostgreSQL"""
        images_dir = Path('images')
        
        if not images_dir.exists():
            logger.info("No images directory found, skipping image migration")
            return
        
        logger.info("Starting local images migration...")
        
        try:
            image_files = list(images_dir.glob('**/*'))
            image_files = [f for f in image_files if f.is_file()]
            
            logger.info(f"Found {len(image_files)} image files")
            
            migrated = 0
            for img_path in image_files:
                try:
                    # Extract arxiv_id from path structure
                    # Expected: images/arxiv_id/image_name.ext
                    parts = img_path.relative_to(images_dir).parts
                    if len(parts) < 2:
                        continue
                    
                    arxiv_id = parts[0]
                    
                    # Ensure paper exists
                    paper = self.postgres.get_paper_by_arxiv_id(arxiv_id)
                    if not paper:
                        # Create minimal paper record
                        paper_data = {
                            'arxiv_id': arxiv_id,
                            'title': f'Paper {arxiv_id}',
                            'processing_status': 'image_migration'
                        }
                        paper_id = self.postgres.store_raw_paper(paper_data)
                    else:
                        paper_id = paper['id']
                    
                    # Read image data
                    with open(img_path, 'rb') as f:
                        image_data = f.read()
                    
                    # Create image record
                    image_hash = hashlib.sha256(image_data).hexdigest()
                    
                    image_record = {
                        'image_hash': image_hash,
                        'local_path': str(img_path),
                        'image_data': image_data,
                        'image_size': len(image_data),
                        'mime_type': self._get_mime_type(img_path.suffix)
                    }
                    
                    # Store in PostgreSQL
                    with self.postgres.get_connection() as conn:
                        with conn.cursor() as cur:
                            cur.execute("""
                                INSERT INTO raw_images (
                                    paper_id, image_hash, local_path,
                                    image_data, image_size, mime_type
                                ) VALUES (%s, %s, %s, %s, %s, %s)
                                ON CONFLICT (image_hash) DO NOTHING
                            """, (
                                paper_id, image_hash, str(img_path),
                                image_data, len(image_data),
                                image_record['mime_type']
                            ))
                    
                    migrated += 1
                    if migrated % 10 == 0:
                        logger.info(f"Migrated {migrated}/{len(image_files)} images")
                    
                except Exception as e:
                    logger.error(f"Failed to migrate image {img_path}: {e}")
                    continue
            
            logger.info(f"✅ Migrated {migrated} local images")
            
        except Exception as e:
            logger.error(f"Local images migration failed: {e}")
    
    def _get_mime_type(self, suffix: str) -> str:
        """Get MIME type from file extension"""
        mime_map = {
            '.png': 'image/png',
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.gif': 'image/gif',
            '.svg': 'image/svg+xml',
            '.webp': 'image/webp',
            '.pdf': 'application/pdf'
        }
        return mime_map.get(suffix.lower(), 'application/octet-stream')
    
    def verify_migration(self):
        """Verify migration results"""
        logger.info("\n📊 Verifying migration...")
        
        stats = self.postgres.get_statistics()
        
        print("\n" + "="*60)
        print("MIGRATION VERIFICATION REPORT")
        print("="*60)
        print(f"✅ Total papers in PostgreSQL: {stats['total_papers']}")
        print(f"✅ Total images in PostgreSQL: {stats['total_images']}")
        print(f"✅ Database size: {stats['database_size_bytes'] / 1024 / 1024:.2f} MB")
        
        if stats.get('by_source'):
            print("\nPapers by source:")
            for source, count in stats['by_source'].items():
                print(f"  - {source}: {count}")
        
        if stats.get('sync_status'):
            print("\nSync status:")
            for status, count in stats['sync_status'].items():
                print(f"  - {status}: {count}")
        
        if stats.get('processing_status'):
            print("\nProcessing status:")
            for status, count in stats['processing_status'].items():
                print(f"  - {status}: {count}")
        
        print("\n" + "="*60)
        
        # Compare with Qdrant
        try:
            collection = self.qdrant.get_collection(self.collection_name)
            print(f"\n📊 Qdrant collection '{self.collection_name}':")
            print(f"  - Total points: {collection.points_count}")
            print(f"  - Vectors count: {collection.vectors_count}")
        except Exception as e:
            logger.warning(f"Could not get Qdrant stats: {e}")
    
    def run_full_migration(self):
        """Run complete migration"""
        logger.info("🚀 Starting full data migration to PostgreSQL")
        logger.info("="*60)
        
        # 1. Migrate from Qdrant
        logger.info("\n1️⃣ Migrating from Qdrant...")
        self.migrate_from_qdrant()
        
        # 2. Migrate from SQLite
        logger.info("\n2️⃣ Migrating from SQLite...")
        self.migrate_from_sqlite()
        
        # 3. Migrate local images
        logger.info("\n3️⃣ Migrating local images...")
        self.migrate_local_images()
        
        # 4. Verify migration
        self.verify_migration()
        
        logger.info("\n✅ Migration complete!")
        
    def close(self):
        """Close connections"""
        self.postgres.close()
        self.qdrant.close()


def main():
    """Run migration"""
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description='Migrate data to PostgreSQL')
    parser.add_argument('--qdrant', action='store_true', help='Migrate from Qdrant only')
    parser.add_argument('--sqlite', action='store_true', help='Migrate from SQLite only')
    parser.add_argument('--images', action='store_true', help='Migrate local images only')
    parser.add_argument('--verify', action='store_true', help='Verify migration only')
    
    args = parser.parse_args()
    
    migrator = DataMigrator()
    
    try:
        if args.verify:
            migrator.verify_migration()
        elif args.qdrant:
            migrator.migrate_from_qdrant()
            migrator.verify_migration()
        elif args.sqlite:
            migrator.migrate_from_sqlite()
            migrator.verify_migration()
        elif args.images:
            migrator.migrate_local_images()
            migrator.verify_migration()
        else:
            # Run full migration
            migrator.run_full_migration()
        
    except KeyboardInterrupt:
        logger.info("\n⚠️ Migration interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Migration failed: {e}")
        sys.exit(1)
    finally:
        migrator.close()


if __name__ == "__main__":
    main()