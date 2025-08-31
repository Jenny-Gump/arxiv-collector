#!/usr/bin/env python3
"""
Create production BGE-M3 collection in Qdrant
This creates a proper production collection without the _test suffix
"""
import logging
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, SparseVectorParams,
    SparseIndexParams, CollectionParams
)
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_production_collection():
    """Create arxiv_bge_m3 production collection with proper configuration"""
    
    client = QdrantClient(
        url=config.QDRANT_URL,
        api_key=config.QDRANT_API_KEY
    )
    
    collection_name = "arxiv_bge_m3"
    
    # Check if collection already exists
    collections = client.get_collections()
    existing_names = [c.name for c in collections.collections]
    
    if collection_name in existing_names:
        logger.warning(f"Collection {collection_name} already exists")
        response = input("Do you want to recreate it? (y/n): ")
        if response.lower() == 'y':
            client.delete_collection(collection_name)
            logger.info(f"Deleted existing collection {collection_name}")
        else:
            logger.info("Keeping existing collection")
            return
    
    # Create collection with BGE-M3 configuration
    logger.info(f"Creating production collection {collection_name}...")
    
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": VectorParams(
                size=1024,  # BGE-M3 dense vector size
                distance=Distance.COSINE
            )
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams(
                index=SparseIndexParams(
                    on_disk=False
                )
            )
        }
    )
    
    logger.info(f"✅ Created production collection {collection_name}")
    
    # Verify collection
    info = client.get_collection(collection_name)
    logger.info(f"Collection info: {info.points_count} points")
    logger.info(f"Vector config: {info.config.params.vectors}")
    logger.info(f"Sparse config: {info.config.params.sparse_vectors}")
    
    return collection_name

if __name__ == "__main__":
    collection_name = create_production_collection()
    print(f"\n✅ Production collection '{collection_name}' is ready for use")
    print("Next step: Run migration script to transfer data from arxiv_papers_full")