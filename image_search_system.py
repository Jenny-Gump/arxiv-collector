"""
Image Search System for ArXiv Collector
Provides unified interface for searching and retrieving images with their associated chunks
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from postgres_manager import PostgresManager
from qdrant_manager import QdrantManager
import json

logger = logging.getLogger(__name__)


@dataclass
class ImageInfo:
    """Information about an image"""
    image_hash: str
    yandex_disk_url: str
    yandex_disk_path: str
    caption: str
    position: int
    chunk_id: str
    chunk_position: int
    image_type: str
    width: int = None
    height: int = None
    

@dataclass
class SearchResult:
    """Search result with chunk and associated images"""
    arxiv_id: str
    chunk_text: str
    chunk_index: int
    score: float
    images: List[ImageInfo]
    

class ImageSearchSystem:
    """System for searching and retrieving images with their chunks"""
    
    def __init__(self, postgres_manager: PostgresManager = None, 
                 qdrant_manager: QdrantManager = None):
        """
        Initialize the search system
        
        Args:
            postgres_manager: PostgreSQL manager instance
            qdrant_manager: Qdrant vector database manager
        """
        self.postgres = postgres_manager or PostgresManager()
        self.qdrant = qdrant_manager or QdrantManager()
        
    def get_images_for_chunk(self, chunk_id: str) -> List[ImageInfo]:
        """
        Get all images associated with a specific chunk
        
        Args:
            chunk_id: UUID of the chunk
            
        Returns:
            List of ImageInfo objects sorted by position
        """
        query = """
        SELECT 
            i.image_hash,
            i.yandex_disk_url,
            i.yandex_disk_path,
            i.caption,
            i.text_position as position,
            i.chunk_id,
            i.chunk_position,
            i.image_type,
            i.width,
            i.height
        FROM raw_images i
        WHERE i.chunk_id = %s
        ORDER BY COALESCE(i.chunk_position, i.text_position)
        """
        
        try:
            with self.postgres.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(query, (chunk_id,))
                    rows = cursor.fetchall()
                    
                    images = []
                    for row in rows:
                        images.append(ImageInfo(
                            image_hash=row[0],
                            yandex_disk_url=row[1] or '',
                            yandex_disk_path=row[2] or '',
                            caption=row[3] or '',
                            position=row[4] or 0,
                            chunk_id=row[5],
                            chunk_position=row[6] or 0,
                            image_type=row[7] or 'figure',
                            width=row[8],
                            height=row[9]
                        ))
                    
                    logger.info(f"Found {len(images)} images for chunk {chunk_id}")
                    return images
                    
        except Exception as e:
            logger.error(f"Failed to get images for chunk: {e}")
            return []
    
    def get_images_for_paper(self, arxiv_id: str) -> Dict[str, List[ImageInfo]]:
        """
        Get all images for a paper grouped by chunks
        
        Args:
            arxiv_id: ArXiv ID of the paper
            
        Returns:
            Dict mapping chunk_id to list of images
        """
        query = """
        SELECT 
            i.image_hash,
            i.yandex_disk_url,
            i.yandex_disk_path,
            i.caption,
            i.text_position as position,
            i.chunk_id,
            i.chunk_position,
            i.image_type,
            i.width,
            i.height,
            c.chunk_index
        FROM raw_images i
        JOIN raw_papers p ON i.paper_id = p.id
        LEFT JOIN paper_chunks c ON i.chunk_id = c.id
        WHERE p.arxiv_id = %s
        ORDER BY c.chunk_index, COALESCE(i.chunk_position, i.text_position)
        """
        
        try:
            with self.postgres.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(query, (arxiv_id,))
                    rows = cursor.fetchall()
                    
                    images_by_chunk = {}
                    for row in rows:
                        chunk_id = str(row[5]) if row[5] else 'no_chunk'
                        
                        if chunk_id not in images_by_chunk:
                            images_by_chunk[chunk_id] = []
                            
                        images_by_chunk[chunk_id].append(ImageInfo(
                            image_hash=row[0],
                            yandex_disk_url=row[1] or '',
                            yandex_full_path=row[2] or '',
                            caption=row[3] or '',
                            position=row[4] or 0,
                            chunk_id=row[5],
                            chunk_position=row[6] or 0,
                            image_type=row[7] or 'figure',
                            width=row[8],
                            height=row[9]
                        ))
                    
                    total_images = sum(len(imgs) for imgs in images_by_chunk.values())
                    logger.info(f"Found {total_images} images across {len(images_by_chunk)} chunks for paper {arxiv_id}")
                    return images_by_chunk
                    
        except Exception as e:
            logger.error(f"Failed to get images for paper: {e}")
            return {}
    
    def search_with_images(self, query: str, limit: int = 10) -> List[SearchResult]:
        """
        Search for relevant chunks and automatically include associated images
        
        Args:
            query: Search query text
            limit: Maximum number of results
            
        Returns:
            List of SearchResult objects with chunks and their images
        """
        try:
            # Generate embeddings for the query
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer('BAAI/bge-m3')
            embeddings = model.encode(query, convert_to_tensor=False)
            
            # Convert to list if numpy array
            import numpy as np
            if isinstance(embeddings, np.ndarray):
                query_vector = embeddings.tolist()
            else:
                query_vector = embeddings
            
            # Use search_similar with vector
            search_results = self.qdrant.search_similar(
                query_vector=query_vector,
                limit=limit
            )
            
            results = []
            for result in search_results:
                # Extract chunk information from payload
                # Check if result is a dict or object
                if isinstance(result, dict):
                    # Result IS the payload data (from QdrantManager)
                    payload = result
                    score = result.get('score', 0.0)
                else:
                    payload = result.payload if hasattr(result, 'payload') else {}
                    score = result.score if hasattr(result, 'score') else 0.0
                
                # Support both chunk_id and postgres_chunk_id for compatibility
                chunk_id = payload.get('postgres_chunk_id') or payload.get('chunk_id')
                
                # Get images for this chunk if chunk_id exists
                images = []
                if chunk_id:
                    images = self.get_images_for_chunk(chunk_id)
                else:
                    # Try to get from image_positions in payload
                    image_positions = payload.get('image_positions', [])
                    for img_pos in image_positions:
                        # Create ImageInfo from payload data
                        images.append(ImageInfo(
                            image_hash=img_pos.get('hash', ''),
                            yandex_disk_url=img_pos.get('url', ''),
                            yandex_disk_path='',  # Not stored in payload
                            caption=img_pos.get('caption', ''),
                            position=img_pos.get('position', 0),
                            chunk_id=chunk_id or '',
                            chunk_position=0,
                            image_type='figure',
                            width=None,
                            height=None
                        ))
                
                results.append(SearchResult(
                    arxiv_id=payload.get('arxiv_id', ''),
                    chunk_text=payload.get('chunk_text', ''),
                    chunk_index=payload.get('chunk_index', 0),
                    score=score,
                    images=images
                ))
            
            # Log summary
            total_images = sum(len(r.images) for r in results)
            logger.info(f"Search returned {len(results)} chunks with {total_images} total images")
            
            return results
            
        except Exception as e:
            logger.error(f"Failed to search with images: {e}")
            return []
    
    def update_chunk_positions(self):
        """
        Update chunk_position for all images based on their text_position
        This helps with sorting images within chunks
        """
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
                    logger.info(f"Updated chunk positions for {updated} images")
                    
        except Exception as e:
            logger.error(f"Failed to update chunk positions: {e}")
    
    def create_yandex_index(self, output_path: str = '/Приложения/arxiv/index'):
        """
        Create index files on Yandex.Disk for quick lookups
        
        Args:
            output_path: Path on Yandex.Disk for index files
        """
        try:
            # Get all image mappings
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
                    chunk_images = {}  # chunk_id -> [image_hashes]
                    paper_images = {}  # paper_id -> [image_hashes]
                    hash_locations = {}  # hash -> full_path
                    
                    for arxiv_id, chunk_id, image_hash, full_path in rows:
                        # Update chunk index
                        if chunk_id:
                            chunk_key = str(chunk_id)
                            if chunk_key not in chunk_images:
                                chunk_images[chunk_key] = []
                            chunk_images[chunk_key].append(image_hash)
                        
                        # Update paper index
                        if arxiv_id not in paper_images:
                            paper_images[arxiv_id] = []
                        paper_images[arxiv_id].append(image_hash)
                        
                        # Update hash index
                        hash_locations[image_hash] = full_path
                    
                    logger.info(f"Built indexes: {len(chunk_images)} chunks, {len(paper_images)} papers, {len(hash_locations)} images")
                    
                    # Here you would upload these as JSON files to Yandex.Disk
                    # For now, just return the indexes
                    return {
                        'chunk_images': chunk_images,
                        'paper_images': paper_images,
                        'hash_locations': hash_locations
                    }
                    
        except Exception as e:
            logger.error(f"Failed to create Yandex index: {e}")
            return None


# Example usage
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    search_system = ImageSearchSystem()
    
    # Example: Get images for a specific chunk
    chunk_id = "5801ff66-6cf1-4c54-8210-5b02065fbac7"
    images = search_system.get_images_for_chunk(chunk_id)
    print(f"Found {len(images)} images for chunk {chunk_id}")
    
    # Example: Search with images
    results = search_system.search_with_images("machine learning", limit=5)
    for result in results:
        print(f"Paper: {result.arxiv_id}, Score: {result.score:.3f}, Images: {len(result.images)}")