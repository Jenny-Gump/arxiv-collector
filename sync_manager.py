#!/usr/bin/env python3
"""
Synchronization Manager for PostgreSQL and Qdrant
Ensures data consistency between raw storage and vector search
"""

import logging
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
import hashlib
import json

from postgres_manager import PostgresManager
from qdrant_client import QdrantClient
from qdrant_client.models import (
    PointStruct, VectorParams, Distance,
    FieldCondition, MatchValue, Filter
)
import numpy as np

logger = logging.getLogger(__name__)


class SyncManager:
    """Manages synchronization between PostgreSQL and Qdrant"""
    
    def __init__(self, postgres_manager: PostgresManager, qdrant_client: QdrantClient, 
                 collection_name: str):
        """
        Initialize sync manager
        
        Args:
            postgres_manager: PostgreSQL manager instance
            qdrant_client: Qdrant client instance
            collection_name: Qdrant collection name
        """
        self.postgres = postgres_manager
        self.qdrant = qdrant_client
        self.collection_name = collection_name
        
    def sync_paper_to_qdrant(self, paper_id: str, embeddings_func=None) -> bool:
        """
        Sync a paper from PostgreSQL to Qdrant
        
        Args:
            paper_id: PostgreSQL paper UUID
            embeddings_func: Function to generate embeddings from text
            
        Returns:
            Success status
        """
        try:
            # Get paper from PostgreSQL
            with self.postgres.get_connection() as conn:
                from psycopg2.extras import RealDictCursor
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute("""
                        SELECT * FROM raw_papers WHERE id = %s
                    """, (paper_id,))
                    paper = cur.fetchone()
                    
                    if not paper:
                        logger.error(f"Paper {paper_id} not found in PostgreSQL")
                        return False
                    
                    # Get chunks
                    cur.execute("""
                        SELECT * FROM paper_chunks 
                        WHERE paper_id = %s
                        ORDER BY chunk_index
                    """, (paper_id,))
                    chunks = cur.fetchall()
            
            if not chunks:
                logger.warning(f"No chunks found for paper {paper_id}")
                return False
            
            # Prepare points for Qdrant
            points = []
            for chunk in chunks:
                # Generate embedding if function provided
                if embeddings_func:
                    text = chunk['enriched_text'] or chunk['chunk_text']
                    embedding = embeddings_func(text)
                else:
                    # Use random embedding for testing
                    embedding = np.random.randn(1024).tolist()
                
                # Create point ID - use hash of arxiv_id and chunk_index for unique numeric ID
                point_id_str = f"{paper['arxiv_id']}_{chunk['chunk_index']}"
                point_id = int(hashlib.md5(point_id_str.encode()).hexdigest()[:16], 16)
                
                # Prepare payload
                payload = {
                    'paper_id': str(paper_id),
                    'arxiv_id': paper['arxiv_id'],
                    'chunk_index': chunk['chunk_index'],
                    'total_chunks': chunk['total_chunks'],
                    'text': chunk['chunk_text'],
                    'enriched_text': chunk['enriched_text'],
                    'section_title': chunk['section_title'],
                    'has_images': chunk['has_images'],
                    'image_refs': chunk['image_refs'] or [],
                    'title': paper['title'],
                    'authors': paper['authors'],
                    'categories': paper['categories'],
                    'source_type': paper['source_type'],
                    'published_date': paper['published_date'].isoformat() if paper['published_date'] else None
                }
                
                points.append(
                    PointStruct(
                        id=point_id,
                        vector={'dense': embedding},  # Named vector for BGE-M3
                        payload=payload
                    )
                )
            
            # Upsert points to Qdrant
            self.qdrant.upsert(
                collection_name=self.collection_name,
                points=points
            )
            
            # Update sync status in PostgreSQL
            self.postgres.update_sync_status(
                paper_id=paper_id,
                status='synced',
                chunks_synced=len(chunks),
                embeddings_synced=len(points)
            )
            
            # Update paper with Qdrant points count
            with self.postgres.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        UPDATE raw_papers 
                        SET qdrant_points_count = %s,
                            processing_status = 'synced'
                        WHERE id = %s
                    """, (len(points), paper_id))
            
            logger.info(f"Synced paper {paper['arxiv_id']} with {len(points)} points to Qdrant")
            return True
            
        except Exception as e:
            logger.error(f"Failed to sync paper {paper_id}: {e}")
            self.postgres.update_sync_status(
                paper_id=paper_id,
                status='error',
                error=str(e)
            )
            return False
    
    def sync_batch(self, limit: int = 10, embeddings_func=None) -> Tuple[int, int]:
        """
        Sync a batch of papers from PostgreSQL to Qdrant
        
        Args:
            limit: Number of papers to sync
            embeddings_func: Function to generate embeddings
            
        Returns:
            Tuple of (successful, failed) sync counts
        """
        papers = self.postgres.get_papers_for_sync(limit=limit)
        
        if not papers:
            logger.info("No papers need syncing")
            return 0, 0
        
        logger.info(f"Found {len(papers)} papers to sync")
        
        successful = 0
        failed = 0
        
        for paper in papers:
            if self.sync_paper_to_qdrant(paper['id'], embeddings_func):
                successful += 1
            else:
                failed += 1
        
        logger.info(f"Sync batch complete: {successful} successful, {failed} failed")
        return successful, failed
    
    def verify_consistency(self, arxiv_id: str) -> Dict[str, Any]:
        """
        Verify data consistency between PostgreSQL and Qdrant
        
        Args:
            arxiv_id: ArXiv ID to check
            
        Returns:
            Consistency report
        """
        report = {
            'arxiv_id': arxiv_id,
            'consistent': True,
            'issues': []
        }
        
        try:
            # Get paper from PostgreSQL
            paper = self.postgres.get_paper_by_arxiv_id(arxiv_id)
            if not paper:
                report['consistent'] = False
                report['issues'].append('Paper not found in PostgreSQL')
                return report
            
            report['postgres_paper_id'] = paper['id']
            report['postgres_chunks'] = len(paper.get('chunks', []))
            report['postgres_images'] = len(paper.get('images', []))
            
            # Get points from Qdrant
            qdrant_points = []
            offset = None
            
            while True:
                records, offset = self.qdrant.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=Filter(
                        must=[
                            FieldCondition(
                                key="arxiv_id",
                                match=MatchValue(value=arxiv_id)
                            )
                        ]
                    ),
                    limit=100,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False
                )
                
                if not records:
                    break
                
                qdrant_points.extend(records)
                
                if offset is None:
                    break
            
            report['qdrant_points'] = len(qdrant_points)
            
            # Check consistency
            if report['postgres_chunks'] != report['qdrant_points']:
                report['consistent'] = False
                report['issues'].append(
                    f"Chunk count mismatch: PostgreSQL has {report['postgres_chunks']}, "
                    f"Qdrant has {report['qdrant_points']}"
                )
            
            # Check chunk indices
            postgres_indices = set(chunk['chunk_index'] for chunk in paper.get('chunks', []))
            qdrant_indices = set(
                point.payload.get('chunk_index') 
                for point in qdrant_points
                if point.payload
            )
            
            missing_in_qdrant = postgres_indices - qdrant_indices
            extra_in_qdrant = qdrant_indices - postgres_indices
            
            if missing_in_qdrant:
                report['consistent'] = False
                report['issues'].append(f"Chunks missing in Qdrant: {missing_in_qdrant}")
            
            if extra_in_qdrant:
                report['consistent'] = False
                report['issues'].append(f"Extra chunks in Qdrant: {extra_in_qdrant}")
            
            # Check sync status
            with self.postgres.get_connection() as conn:
                from psycopg2.extras import RealDictCursor
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute("""
                        SELECT * FROM qdrant_sync WHERE paper_id = %s
                    """, (paper['id'],))
                    sync_record = cur.fetchone()
            
            if sync_record:
                report['sync_status'] = sync_record['sync_status']
                report['last_sync'] = sync_record['last_sync_at'].isoformat() if sync_record['last_sync_at'] else None
                
                if sync_record['sync_status'] != 'synced':
                    report['consistent'] = False
                    report['issues'].append(f"Sync status is '{sync_record['sync_status']}', not 'synced'")
            else:
                report['consistent'] = False
                report['issues'].append('No sync record found')
            
        except Exception as e:
            report['consistent'] = False
            report['issues'].append(f"Error during verification: {str(e)}")
        
        return report
    
    def repair_inconsistencies(self, arxiv_id: str, embeddings_func=None) -> bool:
        """
        Repair inconsistencies for a paper
        
        Args:
            arxiv_id: ArXiv ID to repair
            embeddings_func: Function to generate embeddings
            
        Returns:
            Success status
        """
        try:
            # Get paper
            paper = self.postgres.get_paper_by_arxiv_id(arxiv_id)
            if not paper:
                logger.error(f"Paper {arxiv_id} not found")
                return False
            
            # Delete existing Qdrant points
            self.qdrant.delete(
                collection_name=self.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="arxiv_id",
                            match=MatchValue(value=arxiv_id)
                        )
                    ]
                )
            )
            
            logger.info(f"Deleted existing Qdrant points for {arxiv_id}")
            
            # Re-sync
            return self.sync_paper_to_qdrant(paper['id'], embeddings_func)
            
        except Exception as e:
            logger.error(f"Failed to repair {arxiv_id}: {e}")
            return False
    
    def get_sync_statistics(self) -> Dict[str, Any]:
        """Get synchronization statistics"""
        stats = {}
        
        try:
            with self.postgres.get_connection() as conn:
                with conn.cursor() as cur:
                    # Total papers
                    cur.execute("SELECT COUNT(*) FROM raw_papers")
                    stats['total_papers'] = cur.fetchone()[0]
                    
                    # Sync status counts
                    cur.execute("""
                        SELECT sync_status, COUNT(*) 
                        FROM qdrant_sync 
                        GROUP BY sync_status
                    """)
                    stats['sync_status'] = dict(cur.fetchall())
                    
                    # Papers needing sync
                    cur.execute("""
                        SELECT COUNT(*) FROM raw_papers p
                        LEFT JOIN qdrant_sync s ON p.id = s.paper_id
                        WHERE s.sync_status IN ('pending', 'out_of_sync', 'error')
                           OR s.sync_status IS NULL
                    """)
                    stats['needs_sync'] = cur.fetchone()[0]
                    
                    # Recent syncs
                    cur.execute("""
                        SELECT COUNT(*) FROM qdrant_sync
                        WHERE last_sync_at > NOW() - INTERVAL '1 hour'
                    """)
                    stats['synced_last_hour'] = cur.fetchone()[0]
                    
                    # Error count
                    cur.execute("""
                        SELECT COUNT(*) FROM qdrant_sync
                        WHERE sync_status = 'error'
                    """)
                    stats['errors'] = cur.fetchone()[0]
            
            # Qdrant stats
            try:
                collection = self.qdrant.get_collection(self.collection_name)
                stats['qdrant_points'] = collection.points_count
            except:
                stats['qdrant_points'] = 0
            
        except Exception as e:
            logger.error(f"Failed to get sync statistics: {e}")
        
        return stats


def main():
    """Test sync manager"""
    import sys
    import config
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Initialize components
    postgres = PostgresManager()
    qdrant = QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)
    sync_manager = SyncManager(postgres, qdrant, config.QDRANT_COLLECTION_NAME)
    
    try:
        # Get sync statistics
        stats = sync_manager.get_sync_statistics()
        print("\n📊 Sync Statistics:")
        print(f"Total papers: {stats.get('total_papers', 0)}")
        print(f"Needs sync: {stats.get('needs_sync', 0)}")
        print(f"Synced last hour: {stats.get('synced_last_hour', 0)}")
        print(f"Errors: {stats.get('errors', 0)}")
        print(f"Qdrant points: {stats.get('qdrant_points', 0)}")
        
        if stats.get('sync_status'):
            print("\nSync status breakdown:")
            for status, count in stats['sync_status'].items():
                print(f"  {status}: {count}")
        
        # Test sync for test paper
        test_arxiv_id = '2401.00001'
        paper = postgres.get_paper_by_arxiv_id(test_arxiv_id)
        
        if paper:
            print(f"\n🔄 Testing sync for {test_arxiv_id}...")
            
            # Create test chunks if not exist
            if not paper.get('chunks'):
                chunks = [
                    {
                        'chunk_index': 0,
                        'total_chunks': 2,
                        'chunk_text': 'This is chunk 1',
                        'enriched_text': 'This is enriched chunk 1'
                    },
                    {
                        'chunk_index': 1,
                        'total_chunks': 2,
                        'chunk_text': 'This is chunk 2',
                        'enriched_text': 'This is enriched chunk 2'
                    }
                ]
                postgres.store_paper_chunks(paper['id'], chunks)
                print("✅ Created test chunks")
            
            # Sync to Qdrant
            success = sync_manager.sync_paper_to_qdrant(paper['id'])
            if success:
                print("✅ Sync successful")
            else:
                print("❌ Sync failed")
            
            # Verify consistency
            report = sync_manager.verify_consistency(test_arxiv_id)
            print(f"\n🔍 Consistency report for {test_arxiv_id}:")
            print(f"Consistent: {report['consistent']}")
            if report.get('issues'):
                print("Issues:")
                for issue in report['issues']:
                    print(f"  - {issue}")
            else:
                print("No issues found")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
    finally:
        postgres.close()
        qdrant.close()


if __name__ == "__main__":
    main()