#!/usr/bin/env python3
"""
PostgreSQL Manager for ArXiv Raw Data Storage
Handles all database operations for papers, images, chunks, and synchronization
"""

import json
import hashlib
import logging
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
from pathlib import Path
import psycopg2
from psycopg2.extras import RealDictCursor, Json
from psycopg2 import sql
import psycopg2.pool
from contextlib import contextmanager
import config

logger = logging.getLogger(__name__)



def clean_null_chars(text):
    """Remove NUL (0x00) characters from text"""
    if text is None:
        return None
    return text.replace('\x00', ' ')

class PostgresManager:
    """Manager for PostgreSQL database operations"""
    
    def __init__(self, db_config: Optional[Dict[str, Any]] = None):
        """
        Initialize PostgreSQL connection pool
        
        Args:
            db_config: Database configuration (host, port, database, user, password)
        """
        if db_config is None:
            db_config = {
                'host': config.POSTGRES_HOST,
                'port': config.POSTGRES_PORT,
                'database': config.POSTGRES_DATABASE,
                'user': config.POSTGRES_USER,
                'password': config.POSTGRES_PASSWORD if config.POSTGRES_PASSWORD else None
            }
        
        self.db_config = db_config
        self.connection_pool = None
        self._init_connection_pool()
    
    def _init_connection_pool(self):
        """Initialize connection pool for better performance"""
        try:
            self.connection_pool = psycopg2.pool.SimpleConnectionPool(
                1,  # Min connections
                10,  # Max connections
                **self.db_config
            )
            logger.info("PostgreSQL connection pool initialized")
        except Exception as e:
            logger.error(f"Failed to create connection pool: {e}")
            raise
    
    @contextmanager
    def get_connection(self):
        """Context manager for database connections"""
        conn = self.connection_pool.getconn()
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            logger.error(f"Database error: {e}")
            raise
        finally:
            self.connection_pool.putconn(conn)
    
    def store_raw_paper(self, paper_data: Dict[str, Any], images: Optional[List[Dict[str, Any]]] = None) -> str:
        """
        Store complete paper data with all metadata and images
        
        Args:
            paper_data: Paper metadata and content
            images: List of image data dictionaries
            
        Returns:
            paper_id (UUID string)
        """
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                # Calculate content hash for deduplication
                content_hash = None
                if clean_null_chars(paper_data.get('full_text')):
                    content_hash = hashlib.sha256(paper_data['full_text'].encode()).hexdigest()
                
                # Insert paper
                insert_query = """
                    INSERT INTO raw_papers (
                        arxiv_id, version, title, abstract, authors, categories,
                        published_date, updated_date, pdf_url, abs_url, html_url,
                        source_type, full_text, full_text_size, content_hash,
                        topics, extracted_entities, paper_references,
                        qdrant_collection, processing_status
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    ON CONFLICT (arxiv_id) DO UPDATE SET
                        version = raw_papers.version + 1,
                        title = EXCLUDED.title,
                        abstract = EXCLUDED.abstract,
                        full_text = EXCLUDED.full_text,
                        full_text_size = EXCLUDED.full_text_size,
                        content_hash = EXCLUDED.content_hash,
                        updated_at = NOW()
                    RETURNING id, version
                """
                
                cur.execute(insert_query, (
                    paper_data.get('arxiv_id'),
                    paper_data.get('version', 1),
                    clean_null_chars(paper_data.get('title')),
                    clean_null_chars(paper_data.get('abstract')),
                    Json(paper_data.get('authors', [])),
                    Json(paper_data.get('categories', [])),
                    paper_data.get('published_date'),
                    paper_data.get('updated_date'),
                    paper_data.get('pdf_url'),
                    paper_data.get('abs_url'),
                    paper_data.get('html_url'),
                    paper_data.get('source_type'),
                    clean_null_chars(paper_data.get('full_text')),
                    len(paper_data.get('full_text', '')) if clean_null_chars(paper_data.get('full_text')) else None,
                    content_hash,
                    Json(paper_data.get('topics', [])),
                    Json(paper_data.get('extracted_entities', {})),
                    Json(paper_data.get('paper_references', [])),
                    paper_data.get('qdrant_collection', 'arxiv_bge_m3'),
                    paper_data.get('processing_status', 'pending')
                ))
                
                result = cur.fetchone()
                paper_id = str(result['id'])
                version = result['version']
                
                logger.info(f"Stored paper {paper_data.get('arxiv_id')} with ID {paper_id} (version {version})")
                
                # Store images if provided
                if images:
                    self._store_images(cur, paper_id, images)
                
                # Create sync record
                cur.execute("""
                    INSERT INTO qdrant_sync (paper_id, sync_status)
                    VALUES (%s, 'pending')
                    ON CONFLICT DO NOTHING
                """, (paper_id,))
                
                return paper_id
    
    def _store_images(self, cursor, paper_id: str, images: List[Dict[str, Any]]):
        """Store images for a paper"""
        logger.info(f"📸 Storing {len(images)} images for paper {paper_id}")
        stored_count = 0
        
        for idx, img in enumerate(images):
            # Calculate image hash
            image_hash = None
            if img.get('image_data'):
                image_hash = hashlib.sha256(img['image_data']).hexdigest()
                logger.debug(f"  Image {idx+1}: has binary data, hash={image_hash[:16]}...")
            elif img.get('image_hash'):
                image_hash = img.get('image_hash')
                logger.debug(f"  Image {idx+1}: using provided hash={image_hash[:16]}...")
            elif img.get('original_url'):
                image_hash = hashlib.sha256(img['original_url'].encode()).hexdigest()
                logger.debug(f"  Image {idx+1}: hash from URL={image_hash[:16]}...")
            
            if not image_hash:
                logger.warning(f"  Image {idx+1}: NO HASH, skipping!")
                continue
            
            insert_query = """
                INSERT INTO raw_images (
                    paper_id, image_hash, original_url, local_path,
                    image_data, image_size, mime_type, caption, alt_text,
                    figure_number, context_before, context_after,
                    section_title, page_number, position_in_doc,
                    image_type, is_referenced, reference_text,
                    width, height, quality_score, relevance_score,
                    text_position, paragraph_number, yandex_disk_url, 
                    yandex_disk_path, upload_status, upload_date
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s
                )
                ON CONFLICT (image_hash) DO UPDATE SET
                    caption = COALESCE(EXCLUDED.caption, raw_images.caption),
                    alt_text = COALESCE(EXCLUDED.alt_text, raw_images.alt_text),
                    text_position = COALESCE(EXCLUDED.text_position, raw_images.text_position),
                    paragraph_number = COALESCE(EXCLUDED.paragraph_number, raw_images.paragraph_number),
                    yandex_disk_url = COALESCE(EXCLUDED.yandex_disk_url, raw_images.yandex_disk_url),
                    yandex_disk_path = COALESCE(EXCLUDED.yandex_disk_path, raw_images.yandex_disk_path),
                    upload_status = COALESCE(EXCLUDED.upload_status, raw_images.upload_status)
            """
            
            try:
                # Determine upload status based on Yandex info
                from datetime import datetime
                upload_status = 'pending'
                upload_date = None
                if img.get('yandex_disk_url'):
                    upload_status = 'completed'
                    upload_date = datetime.now()
                
                cursor.execute(insert_query, (
                    paper_id,
                    image_hash,
                    img.get('original_url'),
                    img.get('local_path'),
                    img.get('image_data'),  # Binary data
                    img.get('image_size'),
                    img.get('mime_type'),
                    img.get('caption'),
                    img.get('alt_text'),
                    img.get('figure_number'),
                    img.get('context_before'),
                    img.get('context_after'),
                    img.get('section_title'),
                    img.get('page_number'),
                    img.get('position_in_doc'),
                    img.get('image_type'),
                    img.get('is_referenced', False),
                    img.get('reference_text'),
                    img.get('width'),
                    img.get('height'),
                    img.get('quality_score', 0.0),
                    img.get('relevance_score', 0.0),
                    img.get('text_position'),  # New field
                    img.get('paragraph_number'),  # New field
                    img.get('yandex_disk_url'),  # Yandex.Disk public URL
                    img.get('yandex_disk_path'),  # Yandex.Disk file path
                    upload_status,  # Upload status
                    upload_date  # Upload timestamp
                ))
                stored_count += 1
                logger.debug(f"  ✅ Image {idx+1} stored successfully")
            except Exception as e:
                logger.error(f"  ❌ Failed to store image {idx+1}: {e}")
        
        logger.info(f"✅ Successfully stored {stored_count}/{len(images)} images for paper {paper_id}")
    
    def store_paper_chunks(self, paper_id: str, chunks: List[Dict[str, Any]]):
        """
        Store paper chunks for Qdrant synchronization
        
        Args:
            paper_id: UUID of the paper
            chunks: List of chunk dictionaries
        """
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                for chunk in chunks:
                    insert_query = """
                        INSERT INTO paper_chunks (
                            paper_id, chunk_index, total_chunks,
                            chunk_text, enriched_text, image_refs,
                            has_images, section_path, section_title,
                            qdrant_point_id, qdrant_score,
                            char_start, char_end
                        ) VALUES (
                            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                        )
                        ON CONFLICT (paper_id, chunk_index) DO UPDATE SET
                            chunk_text = EXCLUDED.chunk_text,
                            enriched_text = EXCLUDED.enriched_text,
                            qdrant_point_id = EXCLUDED.qdrant_point_id
                    """
                    
                    cur.execute(insert_query, (
                        paper_id,
                        chunk.get('chunk_index'),
                        chunk.get('total_chunks'),
                        clean_null_chars(chunk.get('chunk_text')),
                        clean_null_chars(chunk.get('enriched_text')),
                        chunk.get('image_refs', []),
                        chunk.get('has_images', False),
                        chunk.get('section_path', []),
                        clean_null_chars(chunk.get('section_title')),
                        chunk.get('qdrant_point_id'),
                        chunk.get('qdrant_score'),
                        chunk.get('char_start'),
                        chunk.get('char_end')
                    ))
                
                logger.info(f"Stored {len(chunks)} chunks for paper {paper_id}")
    
    def get_paper_by_arxiv_id(self, arxiv_id: str) -> Optional[Dict[str, Any]]:
        """Get complete paper data by ArXiv ID"""
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT * FROM raw_papers WHERE arxiv_id = %s
                """, (arxiv_id,))
                
                paper = cur.fetchone()
                if paper:
                    # Convert to dict and handle JSON fields
                    paper = dict(paper)
                    
                    # Get images
                    cur.execute("""
                        SELECT * FROM raw_images 
                        WHERE paper_id = %s
                        ORDER BY position_in_doc
                    """, (paper['id'],))
                    paper['images'] = [dict(img) for img in cur.fetchall()]
                    
                    # Get chunks
                    cur.execute("""
                        SELECT * FROM paper_chunks
                        WHERE paper_id = %s
                        ORDER BY chunk_index
                    """, (paper['id'],))
                    paper['chunks'] = [dict(chunk) for chunk in cur.fetchall()]
                    
                    return paper
                return None
    
    def get_papers_for_sync(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get papers that need Qdrant synchronization"""
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT p.*, s.sync_status, s.last_sync_at
                    FROM raw_papers p
                    LEFT JOIN qdrant_sync s ON p.id = s.paper_id
                    WHERE s.sync_status IN ('pending', 'out_of_sync')
                       OR s.sync_status IS NULL
                    ORDER BY p.created_at DESC
                    LIMIT %s
                """, (limit,))
                
                return [dict(row) for row in cur.fetchall()]
    
    def update_sync_status(self, paper_id: str, status: str, chunks_synced: int = 0, 
                          embeddings_synced: int = 0, error: Optional[str] = None):
        """Update Qdrant synchronization status"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                if error:
                    # Add error to sync_errors array
                    cur.execute("""
                        UPDATE qdrant_sync
                        SET sync_status = %s,
                            sync_errors = sync_errors || %s::jsonb,
                            retry_count = retry_count + 1,
                            updated_at = NOW()
                        WHERE paper_id = %s
                    """, (status, Json({'error': error, 'timestamp': datetime.now().isoformat()}), paper_id))
                else:
                    cur.execute("""
                        INSERT INTO qdrant_sync (
                            paper_id, sync_status, chunks_synced, 
                            embeddings_synced, last_sync_at
                        ) VALUES (%s, %s, %s, %s, NOW())
                        ON CONFLICT (paper_id) DO UPDATE SET
                            sync_status = EXCLUDED.sync_status,
                            chunks_synced = EXCLUDED.chunks_synced,
                            embeddings_synced = EXCLUDED.embeddings_synced,
                            last_sync_at = NOW(),
                            updated_at = NOW()
                    """, (paper_id, status, chunks_synced, embeddings_synced))
    
    def search_papers(self, query: Optional[str] = None, filters: Optional[Dict[str, Any]] = None,
                     limit: int = 20, offset: int = 0) -> List[Dict[str, Any]]:
        """
        Search papers with optional filters
        
        Args:
            query: Text search query
            filters: Dictionary of filters (categories, authors, date_from, date_to)
            limit: Number of results
            offset: Pagination offset
        """
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                where_clauses = []
                params = []
                
                if query:
                    where_clauses.append("""
                        (title ILIKE %s OR abstract ILIKE %s OR full_text ILIKE %s)
                    """)
                    search_term = f"%{query}%"
                    params.extend([search_term, search_term, search_term])
                
                if filters:
                    if filters.get('categories'):
                        where_clauses.append("categories @> %s")
                        params.append(Json(filters['categories']))
                    
                    if filters.get('authors'):
                        where_clauses.append("authors @> %s")
                        params.append(Json(filters['authors']))
                    
                    if filters.get('date_from'):
                        where_clauses.append("published_date >= %s")
                        params.append(filters['date_from'])
                    
                    if filters.get('date_to'):
                        where_clauses.append("published_date <= %s")
                        params.append(filters['date_to'])
                    
                    if filters.get('source_type'):
                        where_clauses.append("source_type = %s")
                        params.append(filters['source_type'])
                
                where_sql = " AND ".join(where_clauses) if where_clauses else "1=1"
                
                query_sql = f"""
                    SELECT id, arxiv_id, title, abstract, authors, categories,
                           published_date, source_type, processing_status,
                           qdrant_points_count, created_at
                    FROM raw_papers
                    WHERE {where_sql}
                    ORDER BY published_date DESC
                    LIMIT %s OFFSET %s
                """
                params.extend([limit, offset])
                
                cur.execute(query_sql, params)
                return [dict(row) for row in cur.fetchall()]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get database statistics"""
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                stats = {}
                
                # Total papers
                cur.execute("SELECT COUNT(*) as count FROM raw_papers")
                stats['total_papers'] = cur.fetchone()['count']
                
                # Papers by source type
                cur.execute("""
                    SELECT source_type, COUNT(*) as count
                    FROM raw_papers
                    GROUP BY source_type
                """)
                stats['by_source'] = {row['source_type']: row['count'] for row in cur.fetchall()}
                
                # Total images
                cur.execute("SELECT COUNT(*) as count FROM raw_images")
                stats['total_images'] = cur.fetchone()['count']
                
                # Images by type
                cur.execute("""
                    SELECT image_type, COUNT(*) as count
                    FROM raw_images
                    WHERE image_type IS NOT NULL
                    GROUP BY image_type
                """)
                stats['images_by_type'] = {row['image_type']: row['count'] for row in cur.fetchall()}
                
                # Sync status
                cur.execute("""
                    SELECT sync_status, COUNT(*) as count
                    FROM qdrant_sync
                    GROUP BY sync_status
                """)
                stats['sync_status'] = {row['sync_status']: row['count'] for row in cur.fetchall()}
                
                # Processing status
                cur.execute("""
                    SELECT processing_status, COUNT(*) as count
                    FROM raw_papers
                    GROUP BY processing_status
                """)
                stats['processing_status'] = {row['processing_status']: row['count'] for row in cur.fetchall()}
                
                # Recent papers
                cur.execute("""
                    SELECT COUNT(*) as count
                    FROM raw_papers
                    WHERE created_at > NOW() - INTERVAL '24 hours'
                """)
                stats['papers_last_24h'] = cur.fetchone()['count']
                
                # Database size
                cur.execute("""
                    SELECT pg_database_size(current_database()) as size
                """)
                stats['database_size_bytes'] = cur.fetchone()['size']
                
                return stats
    
    def migrate_from_sqlite(self, sqlite_db_path: str):
        """
        Migrate data from SQLite images.db to PostgreSQL
        
        Args:
            sqlite_db_path: Path to SQLite database
        """
        import sqlite3
        
        sqlite_conn = sqlite3.connect(sqlite_db_path)
        sqlite_conn.row_factory = sqlite3.Row
        sqlite_cur = sqlite_conn.cursor()
        
        try:
            # Get all images from SQLite
            sqlite_cur.execute("SELECT * FROM images")
            images = sqlite_cur.fetchall()
            
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    for img in images:
                        # First, ensure paper exists
                        arxiv_id = img['arxiv_id']
                        cur.execute("""
                            INSERT INTO raw_papers (arxiv_id, title, processing_status)
                            VALUES (%s, %s, 'migrated')
                            ON CONFLICT (arxiv_id) DO UPDATE SET
                                updated_at = NOW()
                            RETURNING id
                        """, (arxiv_id, f"Paper {arxiv_id}"))
                        
                        paper_id = cur.fetchone()[0]
                        
                        # Load image file if path exists
                        image_data = None
                        if img['file_path'] and Path(img['file_path']).exists():
                            with open(img['file_path'], 'rb') as f:
                                image_data = f.read()
                        
                        # Calculate hash
                        image_hash = hashlib.sha256(
                            image_data if image_data else img['url'].encode()
                        ).hexdigest()
                        
                        # Insert image
                        cur.execute("""
                            INSERT INTO raw_images (
                                paper_id, image_hash, original_url, local_path,
                                image_data, caption, alt_text, context_before,
                                context_after, extracted_at
                            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                            ON CONFLICT (image_hash) DO NOTHING
                        """, (
                            paper_id, image_hash, img['url'], img['file_path'],
                            image_data, img['caption'], img['alt_text'],
                            img['context_before'][:500] if img['context_before'] else None,
                            img['context_after'][:500] if img['context_after'] else None,
                            img['extraction_date']
                        ))
            
            logger.info(f"Migrated {len(images)} images from SQLite to PostgreSQL")
            
        finally:
            sqlite_conn.close()
    
    def store_chunk(self, chunk_data: Dict[str, Any]) -> str:
        """
        Store a single chunk in the database with enriched text and metadata
        
        Args:
            chunk_data: Dictionary with chunk information including:
                - paper_id: UUID of the paper
                - chunk_index: Position of chunk
                - total_chunks: Total number of chunks
                - chunk_text: Original chunk text
                - enriched_text: Contextually enriched text (optional)
                - enrichment_metadata: Metadata from enrichment process (optional)
                - section_title: Section title (optional)
                - section_path: Section hierarchy (optional)
            
        Returns:
            chunk_id (UUID string)
        """
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                insert_query = """
                    INSERT INTO paper_chunks (
                        paper_id, chunk_index, total_chunks,
                        chunk_text, enriched_text, enrichment_metadata,
                        section_title, section_path, char_start, char_end
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    ON CONFLICT (paper_id, chunk_index) 
                    DO UPDATE SET
                        total_chunks = EXCLUDED.total_chunks,
                        chunk_text = EXCLUDED.chunk_text,
                        enriched_text = EXCLUDED.enriched_text,
                        enrichment_metadata = EXCLUDED.enrichment_metadata,
                        section_title = EXCLUDED.section_title,
                        section_path = EXCLUDED.section_path,
                        char_start = EXCLUDED.char_start,
                        char_end = EXCLUDED.char_end
                    RETURNING id
                """
                
                # Clean NUL characters from text fields before inserting
                cleaned_chunk_text = clean_null_chars(chunk_data.get('chunk_text'))
                cleaned_enriched_text = clean_null_chars(chunk_data.get('enriched_text'))
                cleaned_section_title = clean_null_chars(chunk_data.get('section_title', ''))
                
                cur.execute(insert_query, (
                    chunk_data.get('paper_id'),
                    chunk_data.get('chunk_index'),
                    chunk_data.get('total_chunks'),
                    cleaned_chunk_text,
                    cleaned_enriched_text,
                    Json(chunk_data.get('enrichment_metadata', {})),
                    cleaned_section_title,
                    chunk_data.get('section_path', []),
                    chunk_data.get('char_start'),  # Add char_start
                    chunk_data.get('char_end')     # Add char_end
                ))
                
                result = cur.fetchone()
                chunk_id = str(result['id'])
                
                logger.debug(f"Stored chunk {chunk_data.get('chunk_index')} with enriched_text: {bool(chunk_data.get('enriched_text'))}")
                return chunk_id
    
    def get_enriched_chunks(self, paper_id: str) -> List[Dict[str, Any]]:
        """
        Get all enriched chunks for a paper
        
        Args:
            paper_id: UUID of the paper
            
        Returns:
            List of chunk dictionaries with enriched text and metadata
        """
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                query = """
                    SELECT id, chunk_index, total_chunks, 
                           chunk_text, enriched_text, enrichment_metadata,
                           section_title, section_path, qdrant_point_id
                    FROM paper_chunks
                    WHERE paper_id = %s
                    ORDER BY chunk_index
                """
                cur.execute(query, (paper_id,))
                return cur.fetchall()
    
    def update_chunk_sync_status(self, chunk_id: str, qdrant_point_id: str):
        """
        Update the Qdrant sync status for a chunk
        
        Args:
            chunk_id: UUID of the chunk
            qdrant_point_id: ID of the point in Qdrant
        """
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                update_query = """
                    UPDATE paper_chunks
                    SET qdrant_point_id = %s
                    WHERE id = %s
                """
                cur.execute(update_query, (qdrant_point_id, chunk_id))
    
    def update_image_chunk_id(self, paper_id: str, image_indices: List[int], chunk_id: str, 
                              extracted_images: List[Dict] = None, char_start: int = None, char_end: int = None):
        """
        Update chunk_id for images based on chunk boundaries OR indices
        
        Args:
            paper_id: UUID of the paper
            image_indices: List of image indices to update
            chunk_id: UUID of the chunk these images belong to
            extracted_images: Optional list of extracted images with text_position
            char_start: Optional start position of chunk
            char_end: Optional end position of chunk
        """
        if not image_indices:
            return
        
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                # If we have positions, update by text_position range
                if char_start is not None and char_end is not None:
                    cur.execute("""
                        UPDATE raw_images 
                        SET chunk_id = %s
                        WHERE paper_id = %s 
                        AND text_position >= %s 
                        AND text_position <= %s
                        AND chunk_id IS NULL
                    """, (chunk_id, paper_id, char_start, char_end))
                    updated_count = cur.rowcount
                else:
                    # Fallback to old method using indices
                    cur.execute("""
                        SELECT id FROM raw_images 
                        WHERE paper_id = %s
                        ORDER BY extracted_at, created_at
                    """, (paper_id,))
                    
                    all_image_ids = [row[0] for row in cur.fetchall()]
                    
                    updated_count = 0
                    for img_idx in image_indices:
                        if img_idx < len(all_image_ids):
                            cur.execute("""
                                UPDATE raw_images 
                                SET chunk_id = %s
                                WHERE id = %s
                            """, (chunk_id, all_image_ids[img_idx]))
                            updated_count += cur.rowcount
                
                if updated_count > 0:
                    logger.debug(f"Updated chunk_id for {updated_count} images in chunk {chunk_id}")
    
    def update_sync_status(self, paper_id: str, sync_status: str, chunks_synced: int):
        """
        Update the overall sync status for a paper
        
        Args:
            paper_id: UUID of the paper
            sync_status: Status string ('synced', 'pending', 'error')
            chunks_synced: Number of chunks successfully synced
        """
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                # Update or insert sync status
                upsert_query = """
                    INSERT INTO qdrant_sync (
                        paper_id, sync_status, chunks_synced, last_sync_at
                    ) VALUES (
                        %s, %s, %s, NOW()
                    )
                    ON CONFLICT (paper_id) DO UPDATE SET
                        sync_status = EXCLUDED.sync_status,
                        chunks_synced = EXCLUDED.chunks_synced,
                        last_sync_at = NOW(),
                        updated_at = NOW()
                """
                cur.execute(upsert_query, (paper_id, sync_status, chunks_synced))
    
    def test_connection(self) -> bool:
        """Test database connection"""
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    result = cur.fetchone()
                    return result[0] == 1
        except Exception as e:
            logger.error(f"Connection test failed: {e}")
            return False
    
    def get_database_stats(self) -> Dict[str, Any]:
        """Get database statistics"""
        stats = {
            'total_papers': 0,
            'total_images': 0,
            'total_chunks': 0,
            'database_size_bytes': 0
        }
        
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    # Count papers
                    cur.execute("SELECT COUNT(*) FROM raw_papers")
                    stats['total_papers'] = cur.fetchone()[0]
                    
                    # Count images
                    cur.execute("SELECT COUNT(*) FROM raw_images")
                    stats['total_images'] = cur.fetchone()[0]
                    
                    # Count chunks
                    cur.execute("SELECT COUNT(*) FROM paper_chunks")
                    stats['total_chunks'] = cur.fetchone()[0]
                    
                    # Database size
                    cur.execute("SELECT pg_database_size(current_database())")
                    stats['database_size_bytes'] = cur.fetchone()[0]
        except Exception as e:
            logger.warning(f"Failed to get database stats: {e}")
        
        return stats
    
    def close(self):
        """Close all database connections"""
        if self.connection_pool:
            self.connection_pool.closeall()
            logger.info("PostgreSQL connection pool closed")


def main():
    """Test PostgreSQL manager"""
    import sys
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    manager = PostgresManager()
    
    # Test storing a paper
    test_paper = {
        'arxiv_id': '2401.00001',
        'title': 'Test Paper for PostgreSQL Storage',
        'abstract': 'This is a test abstract',
        'authors': ['Author One', 'Author Two'],
        'categories': ['cs.AI', 'cs.LG'],
        'full_text': 'This is the full text of the paper...' * 100,
        'source_type': 'test',
        'pdf_url': 'https://arxiv.org/pdf/2401.00001.pdf'
    }
    
    test_images = [
        {
            'original_url': 'https://example.com/image1.png',
            'caption': 'Figure 1: Test figure',
            'alt_text': 'A test figure',
            'context_before': 'As shown in the figure below',
            'context_after': 'The figure demonstrates',
            'image_type': 'figure'
        }
    ]
    
    try:
        # Store paper
        paper_id = manager.store_raw_paper(test_paper, test_images)
        print(f"✅ Stored paper with ID: {paper_id}")
        
        # Get paper
        retrieved = manager.get_paper_by_arxiv_id('2401.00001')
        if retrieved:
            print(f"✅ Retrieved paper: {retrieved['title']}")
            print(f"   Images: {len(retrieved['images'])}")
        
        # Get statistics
        stats = manager.get_statistics()
        print(f"\n📊 Database Statistics:")
        print(f"   Total papers: {stats['total_papers']}")
        print(f"   Total images: {stats['total_images']}")
        print(f"   Database size: {stats['database_size_bytes'] / 1024 / 1024:.2f} MB")
        
        # Check for SQLite migration
        sqlite_path = Path('images.db')
        if sqlite_path.exists():
            print(f"\n🔄 Found SQLite database, migrating...")
            manager.migrate_from_sqlite(str(sqlite_path))
            print(f"✅ Migration complete")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
    finally:
        manager.close()


if __name__ == "__main__":
    main()
