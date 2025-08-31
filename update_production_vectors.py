#!/usr/bin/env python3
"""
Script to update production collection with missing sparse vectors
"""

import os
import sys
from dotenv import load_dotenv
from qdrant_client import QdrantClient
import logging
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from bge_m3_embedder import BGEM3Embedder
from qdrant_manager import QdrantManager
from postgres_manager import PostgresManager

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def update_vectors_for_existing_points():
    """Update existing points with missing sparse vectors"""
    
    load_dotenv()
    
    # Initialize components
    client = QdrantClient(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY')
    )
    
    embedder = BGEM3Embedder(use_fp16=True, batch_size=8)
    qdrant_manager = QdrantManager(collection_name="arxiv_bge_m3")
    postgres_manager = PostgresManager()
    
    # Get all points that need updating
    logger.info("Fetching points from Qdrant...")
    
    offset = None
    total_updated = 0
    total_failed = 0
    
    while True:
        # Scroll through points
        points, next_offset = client.scroll(
            collection_name="arxiv_bge_m3",
            limit=100,
            offset=offset,
            with_vectors=False,  # Don't fetch vectors to save bandwidth
            with_payload=True
        )
        
        if not points:
            break
            
        logger.info(f"Processing batch of {len(points)} points...")
        
        for point in tqdm(points, desc="Updating vectors"):
            try:
                # Get the chunk text from payload
                payload = point.payload
                arxiv_id = payload.get('arxiv_id')
                chunk_text = payload.get('chunk_text')
                chunk_index = payload.get('chunk_index')
                
                if not chunk_text:
                    # Try to get from postgres
                    if chunk_index is not None:
                        # This is a chunk - get from paper_chunks
                        chunk_data = postgres_manager.get_chunk_by_index(arxiv_id, chunk_index)
                        if chunk_data:
                            chunk_text = chunk_data['content']
                    else:
                        # Full paper - get abstract as fallback
                        chunk_text = payload.get('abstract', '')
                
                if not chunk_text:
                    logger.warning(f"No text found for point {point.id}")
                    total_failed += 1
                    continue
                
                # Generate both vector types
                result = embedder.encode_batch(
                    [chunk_text],
                    return_dense=True,
                    return_sparse=True
                )
                
                # Update point with new vectors
                
                dense_vector = result['dense'][0]
                sparse_vector = result['sparse'][0]
                
                # Update using the corrected method
                success = qdrant_manager.upsert_paper(
                    arxiv_id=arxiv_id,
                    title=payload.get('title', ''),
                    abstract=payload.get('abstract', ''),
                    authors=payload.get('authors', []),
                    categories=payload.get('categories', []),
                    pdf_url=payload.get('pdf_url', ''),
                    abs_url=payload.get('abs_url', ''),
                    published_date=payload.get('published_date', ''),
                    dense_vector=dense_vector.tolist() if hasattr(dense_vector, 'tolist') else dense_vector,
                    sparse_vector=sparse_vector,
                    chunk_text=chunk_text,
                    chunk_index=chunk_index
                )
                
                if success:
                    total_updated += 1
                else:
                    total_failed += 1
                    
            except Exception as e:
                logger.error(f"Error updating point {point.id}: {e}")
                total_failed += 1
        
        # Move to next batch
        offset = next_offset
        if offset is None:
            break
    
    logger.info(f"✅ Update complete!")
    logger.info(f"   Updated: {total_updated} points")
    logger.info(f"   Failed: {total_failed} points")
    
    # Check final coverage
    check_coverage()

def check_coverage():
    """Check vector coverage after update"""
    
    client = QdrantClient(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY')
    )
    
    # Sample points for analysis
    points = client.scroll(
        collection_name="arxiv_bge_m3",
        limit=100,
        with_vectors=True,
        with_payload=False
    )[0]
    
    if points:
        total = len(points)
        has_dense = 0
        has_sparse = 0
        
        for point in points:
            if hasattr(point, 'vector') and isinstance(point.vector, dict):
                if 'dense' in point.vector:
                    has_dense += 1
                if 'sparse' in point.vector:
                    has_sparse += 1
        
        print("\n📊 VECTOR COVERAGE AFTER UPDATE:")
        print(f"  Dense vectors: {has_dense}/{total} ({has_dense/total*100:.1f}%)")
        print(f"  Sparse vectors: {has_sparse}/{total} ({has_sparse/total*100:.1f}%)")
        
        if has_sparse == total:
            print("\n✅ SUCCESS: 100% sparse vector coverage achieved!")
        else:
            print(f"\n⚠️ Still only {has_sparse/total*100:.1f}% sparse coverage")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Update production vectors")
    parser.add_argument('--check-only', action='store_true', help='Only check coverage without updating')
    args = parser.parse_args()
    
    if args.check_only:
        check_coverage()
    else:
        update_vectors_for_existing_points()