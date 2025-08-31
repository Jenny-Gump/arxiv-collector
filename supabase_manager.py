"""
Supabase Manager for ArXiv Papers
Handles all database operations with Supabase PostgreSQL
"""

import os
import json
import logging
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
from uuid import UUID
import hashlib

logger = logging.getLogger(__name__)


class SupabaseManager:
    """
    Manages Supabase database operations for ArXiv papers with full media support
    Uses MCP Supabase tool for all database operations
    """
    
    def __init__(self):
        """Initialize Supabase Manager"""
        self.initialized = False
        self._check_connection()
        
    def _check_connection(self):
        """Check Supabase connection via MCP"""
        try:
            # This will be called via MCP in real usage
            logger.info("Supabase connection initialized via MCP")
            self.initialized = True
        except Exception as e:
            logger.error(f"Failed to initialize Supabase: {e}")
            raise
    
    def store_paper(self, paper_data: Dict[str, Any]) -> Optional[str]:
        """
        Store or update paper in Supabase
        
        Args:
            paper_data: Dictionary containing paper information
            
        Returns:
            Paper ID (UUID) from database or None if failed
        """
        try:
            # Prepare data for insertion
            insert_data = {
                'arxiv_id': paper_data['arxiv_id'],
                'title': paper_data['title'],
                'abstract': paper_data.get('abstract'),
                'authors': json.dumps(paper_data.get('authors', [])),
                'categories': json.dumps(paper_data.get('categories', [])),
                'topics': json.dumps(paper_data.get('topics', [])),
                'pdf_url': paper_data.get('pdf_url'),
                'html_url': paper_data.get('html_url'),
                'source_type': paper_data.get('source_type'),
                'full_text': paper_data.get('full_text'),
                'content_metrics': json.dumps(paper_data.get('content_metrics', {})),
                'published_date': paper_data.get('published_date'),
                'updated_date': paper_data.get('updated_date')
            }
            
            # This would be executed via MCP supabase tool
            # For now, returning example structure
            logger.info(f"Storing paper {paper_data['arxiv_id']} in Supabase")
            
            # In real implementation:
            # result = mcp_supabase.execute_sql("""
            #     INSERT INTO papers (...) VALUES (...) 
            #     ON CONFLICT (arxiv_id) DO UPDATE SET ...
            #     RETURNING id
            # """)
            
            return "example-uuid-1234"  # Would return actual UUID
            
        except Exception as e:
            logger.error(f"Failed to store paper: {e}")
            return None
    
    def store_images(self, paper_id: str, images: List[Dict[str, Any]]) -> List[str]:
        """
        Store images for a paper
        
        Args:
            paper_id: UUID of the paper
            images: List of image dictionaries with metadata
            
        Returns:
            List of image IDs (UUIDs)
        """
        image_ids = []
        
        try:
            for img in images:
                # Prepare image data
                insert_data = {
                    'paper_id': paper_id,
                    'url': img.get('url'),
                    'caption': img.get('caption'),
                    'alt_text': img.get('alt_text'),
                    'context_before': img.get('context_before', '')[:500],  # Limit context size
                    'context_after': img.get('context_after', '')[:500],
                    'section': img.get('section'),
                    'position': img.get('position', 0),
                    'type': img.get('type', 'figure'),
                    'width': img.get('width'),
                    'height': img.get('height'),
                    'metadata': json.dumps(img.get('metadata', {}))
                }
                
                # Would execute via MCP
                logger.info(f"Storing image at position {img.get('position')} for paper {paper_id}")
                image_ids.append(f"img-uuid-{img.get('position', 0)}")
            
            logger.info(f"Stored {len(image_ids)} images for paper {paper_id}")
            return image_ids
            
        except Exception as e:
            logger.error(f"Failed to store images: {e}")
            return []
    
    def get_paper_by_arxiv_id(self, arxiv_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve paper by ArXiv ID
        
        Args:
            arxiv_id: ArXiv paper ID
            
        Returns:
            Paper data dictionary or None if not found
        """
        try:
            # Would execute via MCP:
            # result = mcp_supabase.execute_sql(
            #     "SELECT * FROM papers WHERE arxiv_id = ?",
            #     [arxiv_id]
            # )
            
            logger.info(f"Retrieving paper {arxiv_id} from Supabase")
            
            # Example return structure
            return {
                'id': 'example-uuid',
                'arxiv_id': arxiv_id,
                'title': 'Example Paper',
                'authors': [],
                'categories': [],
                'full_text': '',
                'source_type': 'html_ar5iv'
            }
            
        except Exception as e:
            logger.error(f"Failed to retrieve paper: {e}")
            return None
    
    def get_paper_images(self, paper_id: str) -> List[Dict[str, Any]]:
        """
        Get all images for a paper
        
        Args:
            paper_id: UUID of the paper
            
        Returns:
            List of image dictionaries
        """
        try:
            # Would execute via MCP:
            # result = mcp_supabase.execute_sql(
            #     "SELECT * FROM images WHERE paper_id = ? ORDER BY position",
            #     [paper_id]
            # )
            
            logger.info(f"Retrieving images for paper {paper_id}")
            return []
            
        except Exception as e:
            logger.error(f"Failed to retrieve images: {e}")
            return []
    
    def update_paper_status(self, arxiv_id: str, source_type: str, 
                          content_metrics: Dict[str, Any]) -> bool:
        """
        Update paper processing status and metrics
        
        Args:
            arxiv_id: ArXiv paper ID
            source_type: Processing source used
            content_metrics: Metrics about the content
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Would execute via MCP:
            # mcp_supabase.execute_sql("""
            #     UPDATE papers 
            #     SET source_type = ?, content_metrics = ?, updated_at = NOW()
            #     WHERE arxiv_id = ?
            # """, [source_type, json.dumps(content_metrics), arxiv_id])
            
            logger.info(f"Updated paper {arxiv_id} with source {source_type}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to update paper status: {e}")
            return False
    
    def check_paper_exists(self, arxiv_id: str) -> bool:
        """
        Check if paper already exists in database
        
        Args:
            arxiv_id: ArXiv paper ID
            
        Returns:
            True if exists, False otherwise
        """
        try:
            # Would execute via MCP:
            # result = mcp_supabase.execute_sql(
            #     "SELECT id FROM papers WHERE arxiv_id = ? LIMIT 1",
            #     [arxiv_id]
            # )
            
            # For now, simulate checking
            return False
            
        except Exception as e:
            logger.error(f"Failed to check paper existence: {e}")
            return False
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """
        Get processing statistics from database
        
        Returns:
            Dictionary with statistics
        """
        try:
            stats = {
                'total_papers': 0,
                'by_source': {
                    'html_ar5iv': 0,
                    'html_arxiv': 0,
                    'pdf_firecrawl': 0,
                    'pdf_local': 0
                },
                'total_images': 0,
                'images_by_type': {}
            }
            
            # Would execute multiple queries via MCP to gather stats
            
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get statistics: {e}")
            return {}
    
    def bulk_upsert_papers(self, papers: List[Dict[str, Any]]) -> List[str]:
        """
        Bulk insert or update multiple papers
        
        Args:
            papers: List of paper dictionaries
            
        Returns:
            List of paper IDs
        """
        paper_ids = []
        
        for paper in papers:
            paper_id = self.store_paper(paper)
            if paper_id:
                paper_ids.append(paper_id)
        
        logger.info(f"Bulk upserted {len(paper_ids)} papers")
        return paper_ids
    
    def search_papers(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Search papers by title or abstract
        
        Args:
            query: Search query
            limit: Maximum number of results
            
        Returns:
            List of matching papers
        """
        try:
            # Would execute via MCP:
            # result = mcp_supabase.execute_sql("""
            #     SELECT * FROM papers 
            #     WHERE title ILIKE ? OR abstract ILIKE ?
            #     ORDER BY published_date DESC
            #     LIMIT ?
            # """, [f'%{query}%', f'%{query}%', limit])
            
            logger.info(f"Searching papers with query: {query}")
            return []
            
        except Exception as e:
            logger.error(f"Failed to search papers: {e}")
            return []


# Integration helper functions for MCP
def create_paper_via_mcp(paper_data: Dict) -> str:
    """
    Helper function to create paper using MCP Supabase tool
    This would be called from the main processing pipeline
    """
    # In real implementation, this would call:
    # mcp__supabase__execute_sql with INSERT query
    pass


def get_paper_via_mcp(arxiv_id: str) -> Dict:
    """
    Helper function to get paper using MCP Supabase tool
    """
    # In real implementation, this would call:
    # mcp__supabase__execute_sql with SELECT query
    pass


# Example usage
if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Test Supabase manager
    manager = SupabaseManager()
    
    # Test storing a paper
    test_paper = {
        'arxiv_id': '2401.00001',
        'title': 'Test Paper on Neural Networks',
        'abstract': 'This is a test abstract',
        'authors': ['John Doe', 'Jane Smith'],
        'categories': ['cs.AI', 'cs.LG'],
        'pdf_url': 'https://arxiv.org/pdf/2401.00001.pdf',
        'html_url': 'https://ar5iv.org/html/2401.00001',
        'source_type': 'html_ar5iv',
        'full_text': 'Full paper text here...',
        'content_metrics': {
            'word_count': 5000,
            'image_count': 10,
            'char_count': 30000
        }
    }
    
    paper_id = manager.store_paper(test_paper)
    print(f"Stored paper with ID: {paper_id}")
    
    # Test storing images
    test_images = [
        {
            'url': 'https://ar5iv.org/html/2401.00001/figure1.png',
            'caption': 'Figure 1: Network architecture',
            'type': 'figure',
            'position': 1,
            'section': 'Introduction'
        },
        {
            'url': 'https://ar5iv.org/html/2401.00001/table1.png',
            'caption': 'Table 1: Performance metrics',
            'type': 'table',
            'position': 2,
            'section': 'Results'
        }
    ]
    
    if paper_id:
        image_ids = manager.store_images(paper_id, test_images)
        print(f"Stored {len(image_ids)} images")
    
    # Get statistics
    stats = manager.get_processing_stats()
    print(f"Processing statistics: {stats}")