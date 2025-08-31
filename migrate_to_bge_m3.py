#!/usr/bin/env python3
"""
Migrate data from arxiv_papers_full to new BGE-M3 collection
Re-encodes all papers with BGE-M3 embeddings
"""
import logging
import json
from tqdm import tqdm
from datetime import datetime
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, SparseVector
import config
from bge_m3_embedder import BGEM3Embedder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BGEMigration:
    def __init__(self):
        self.client = QdrantClient(
            url=config.QDRANT_URL,
            api_key=config.QDRANT_API_KEY
        )
        self.embedder = BGEM3Embedder(use_fp16=True, batch_size=16)
        self.source_collection = "arxiv_papers_full"
        self.target_collection = "arxiv_bge_m3"
        
    def migrate(self, batch_size: int = 10):
        """Migrate papers from old collection to new with BGE-M3 encoding"""
        
        # Verify collections exist
        collections = self.client.get_collections()
        existing_names = [c.name for c in collections.collections]
        
        if self.source_collection not in existing_names:
            logger.error(f"Source collection {self.source_collection} not found")
            return False
            
        if self.target_collection not in existing_names:
            logger.error(f"Target collection {self.target_collection} not found")
            logger.info("Run create_production_bge_collection.py first")
            return False
        
        # Get total count
        source_info = self.client.get_collection(self.source_collection)
        total_points = source_info.points_count
        logger.info(f"Migrating {total_points} papers from {self.source_collection} to {self.target_collection}")
        
        # Migrate in batches
        migrated = 0
        offset = None
        
        with tqdm(total=total_points, desc="Migrating papers") as pbar:
            while migrated < total_points:
                # Fetch batch from source
                results = self.client.scroll(
                    collection_name=self.source_collection,
                    limit=batch_size,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False  # Don't need old vectors
                )
                
                points, offset = results
                if not points:
                    break
                
                # Process batch
                new_points = []
                texts_to_encode = []
                
                for point in points:
                    # Extract text for encoding
                    payload = point.payload
                    text_parts = []
                    
                    # Combine title and abstract for encoding
                    if payload.get('title'):
                        text_parts.append(f"Title: {payload['title']}")
                    if payload.get('abstract'):
                        text_parts.append(f"Abstract: {payload['abstract']}")
                    if payload.get('summary'):
                        text_parts.append(f"Summary: {payload['summary']}")
                    
                    text = " ".join(text_parts)
                    texts_to_encode.append(text)
                
                # Encode with BGE-M3
                if texts_to_encode:
                    logger.info(f"Encoding batch of {len(texts_to_encode)} papers...")
                    embeddings = self.embedder.encode_batch(
                        texts_to_encode,
                        return_dense=True,
                        return_sparse=True,
                        return_colbert=False
                    )
                    
                    # Create new points with BGE-M3 embeddings
                    for i, point in enumerate(points):
                        # Add migration metadata
                        new_payload = point.payload.copy() if point.payload else {}
                        new_payload['migrated_at'] = datetime.now().isoformat()
                        new_payload['migration_source'] = self.source_collection
                        
                        # Create point with new embeddings
                        new_point = PointStruct(
                            id=point.id,
                            vector={
                                "dense": embeddings['dense'][i].tolist()
                            },
                            payload=new_payload
                        )
                        
                        # Add sparse vector if available
                        if 'sparse' in embeddings and embeddings['sparse'][i]:
                            sparse_data = embeddings['sparse'][i]
                            new_point.vector["sparse"] = SparseVector(
                                indices=sparse_data['indices'],
                                values=sparse_data['values']
                            )
                        
                        new_points.append(new_point)
                    
                    # Upsert to target collection
                    self.client.upsert(
                        collection_name=self.target_collection,
                        points=new_points
                    )
                    
                    migrated += len(new_points)
                    pbar.update(len(new_points))
                    logger.info(f"Migrated {migrated}/{total_points} papers")
        
        # Verify migration
        target_info = self.client.get_collection(self.target_collection)
        logger.info(f"✅ Migration complete: {target_info.points_count} papers in {self.target_collection}")
        
        # Save migration report
        report = {
            'timestamp': datetime.now().isoformat(),
            'source_collection': self.source_collection,
            'target_collection': self.target_collection,
            'source_count': total_points,
            'target_count': target_info.points_count,
            'success': target_info.points_count == total_points
        }
        
        with open('migration_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Migration report saved to migration_report.json")
        return True

if __name__ == "__main__":
    migration = BGEMigration()
    success = migration.migrate(batch_size=10)
    
    if success:
        print("\n✅ Migration successful!")
        print("Next step: Update config.py to use 'arxiv_bge_m3' collection")
    else:
        print("\n❌ Migration failed. Check logs for details")