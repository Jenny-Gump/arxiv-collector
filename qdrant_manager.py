"""
Qdrant Vector Database Manager for ArXiv Papers
Handles connection and operations with Qdrant Cloud for storing and searching scientific paper embeddings
"""
import logging
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, 
    FieldCondition, MatchValue, PointIdsList,
    SparseVector, NamedVector, SparseVectorParams,
    SearchParams, SparseIndexParams, SearchRequest,
    Batch
)
try:
    from qdrant_client.models import CollectionStatus, OptimizersConfigDiff, HnswConfigDiff
except ImportError:
    # Older versions might not have these
    CollectionStatus = None
    OptimizersConfigDiff = None
    HnswConfigDiff = None
import hashlib
import numpy as np
from datetime import datetime
import time
from concurrent.futures import ThreadPoolExecutor
import json

import config

# Set up logging
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL))
logger = logging.getLogger(__name__)

class QdrantManager:
    """Manages Qdrant vector database operations for ArXiv papers"""
    
    # Default vector size (1024 for BGE-M3, 384 for legacy MiniLM)
    DEFAULT_VECTOR_SIZE = 1024  # BGE-M3 dense vector size
    LEGACY_VECTOR_SIZE = 384    # For backward compatibility
    # Batch processing parameters
    BATCH_SIZE = 100
    MAX_BATCH_SIZE = 500
    
    def __init__(self, collection_name: str = None, vector_size: int = None):
        """
        Initialize Qdrant Manager
        
        Args:
            collection_name: Optional custom collection name
            vector_size: Optional custom vector size (default 384 for MiniLM)
        """
        self.collection_name = collection_name or config.QDRANT_COLLECTION_NAME
        self.vector_size = vector_size or self.DEFAULT_VECTOR_SIZE
        self.client = None
        self._connect()
    
    def _connect(self):
        """Establish connection to Qdrant Cloud"""
        try:
            logger.info(f"Connecting to Qdrant Cloud at {config.QDRANT_URL}")
            self.client = QdrantClient(
                url=config.QDRANT_URL,
                api_key=config.QDRANT_API_KEY,
                timeout=30,  # 30 seconds timeout
                prefer_grpc=False  # Use REST API for cloud
            )
            
            # Test connection and get cluster info
            collections = self.client.get_collections()
            logger.info("✅ Successfully connected to Qdrant Cloud")
            logger.info(f"Available collections: {[c.name for c in collections.collections]}")
            
            # Check cluster health
            try:
                cluster_info = self.client.get_cluster_info()
                logger.info(f"Cluster status: {cluster_info}")
            except:
                pass  # Some Qdrant versions might not support this
            
        except Exception as e:
            logger.error(f"Failed to connect to Qdrant Cloud: {e}")
            raise ConnectionError(f"Cannot connect to Qdrant: {e}")
    
    def create_collection(self, vector_size: int = None, recreate: bool = False, enable_hybrid: bool = True):
        """
        Create a new collection for storing ArXiv paper embeddings with hybrid search support
        
        Args:
            vector_size: Dimensionality of dense vectors (default 1024 for BGE-M3)
            recreate: If True, delete existing collection and create new
            enable_hybrid: If True, enable both dense and sparse vectors for hybrid search
        """
        vector_size = vector_size or self.vector_size
        
        try:
            # Check if collection already exists
            collection_exists = self._collection_exists()
            
            if collection_exists:
                if recreate:
                    logger.warning(f"Deleting existing collection '{self.collection_name}'")
                    self.client.delete_collection(self.collection_name)
                    time.sleep(1)  # Wait for deletion
                else:
                    logger.info(f"Collection '{self.collection_name}' already exists")
                    # Check if it supports hybrid search
                    info = self.client.get_collection(self.collection_name)
                    return info
            
            logger.info(f"Creating optimized collection '{self.collection_name}' with hybrid search support")
            
            # Create collection with hybrid search support
            if enable_hybrid:
                # Configure dense vectors as named vectors
                vectors_config = {
                    "dense": VectorParams(
                        size=vector_size,
                        distance=Distance.COSINE  # Best for semantic similarity
                    )
                }
                
                # Configure sparse vectors separately
                sparse_vectors_config = {
                    "sparse": SparseVectorParams(
                        index=SparseIndexParams(
                            on_disk=False  # Keep sparse vectors in memory for speed
                        )
                    )
                }
                
                create_params = {
                    'collection_name': self.collection_name,
                    'vectors_config': vectors_config,
                    'sparse_vectors_config': sparse_vectors_config
                }
            else:
                # Backward compatibility: single dense vector
                vectors_config = VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE
                )
                
                create_params = {
                    'collection_name': self.collection_name,
                    'vectors_config': vectors_config
                }
            
            self.client.create_collection(**create_params)
            
            # Wait for collection to be ready
            self._wait_for_collection_ready()
            
            # Create payload indexes for faster filtering and search
            self.create_payload_indexes()
            
            logger.info(f"✅ Successfully created collection with {'hybrid' if enable_hybrid else 'dense-only'} search")
            return self.client.get_collection(self.collection_name)
            
        except Exception as e:
            logger.error(f"Error creating collection: {e}")
            raise
    
    def upsert_with_bge_m3(self,
                          arxiv_id: str,
                          title: str,
                          abstract: str,
                          authors: List[str],
                          categories: List[str],
                          pdf_url: str,
                          abs_url: str,
                          published_date: str,
                          bge_embeddings: Dict[str, Any],
                          chunk_text: str = None,
                          chunk_index: int = None,
                          full_text: str = None,
                          human_categories: List[str] = None,
                          topics: List[str] = None,
                          total_chunks: int = None) -> bool:
        """
        Add or update a paper using BGE-M3 multi-vector embeddings
        
        Args:
            arxiv_id: ArXiv paper ID
            title: Paper title
            abstract: Paper abstract  
            authors: List of authors
            categories: List of ArXiv categories
            pdf_url: URL to PDF file
            abs_url: URL to abstract page
            published_date: Publication date (ISO format string)
            bge_embeddings: Dict with 'dense' and 'sparse' vectors
            chunk_text: Optional chunk text for chunked documents
            chunk_index: Optional chunk index for chunked documents
            full_text: Optional full text from PDF
            human_categories: Optional human-readable categories
            topics: Optional extracted topics
            total_chunks: Optional total number of chunks for this paper
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Generate unique point ID
            if chunk_index is not None:
                point_id = self._generate_point_id(f"{arxiv_id}_{chunk_index}")
            else:
                point_id = self._generate_point_id(arxiv_id)
            
            # Prepare payload
            payload = {
                'arxiv_id': arxiv_id,
                'title': title,
                'abstract': abstract,
                'authors': authors,
                'categories': categories,
                'pdf_url': pdf_url,
                'abs_url': abs_url,
                'published_date': published_date,
                'added_date': datetime.now().isoformat(),
                'is_chunked': chunk_index is not None,
                'embedding_model': 'bge-m3'  # Track which embedding model was used
            }
            
            # Add optional fields
            if full_text:
                payload['full_text'] = full_text
            if human_categories:
                payload['human_categories'] = human_categories
            if topics:
                payload['topics'] = topics
            if chunk_index is not None:
                payload['chunk_text'] = chunk_text
                payload['chunk_index'] = chunk_index
                if total_chunks:
                    payload['total_chunks'] = total_chunks
            
            # Prepare vectors from BGE-M3 embeddings
            vectors = {}
            
            # Dense vector (always present for BGE-M3)
            if 'dense' in bge_embeddings:
                dense_vec = bge_embeddings['dense']
                if isinstance(dense_vec, np.ndarray):
                    dense_vec = dense_vec.tolist()
                vectors['dense'] = dense_vec
            
            # Sparse vector (if present) - store in the same vectors dict
            if 'sparse' in bge_embeddings:
                sparse_data = bge_embeddings['sparse']
                if isinstance(sparse_data, dict) and 'indices' in sparse_data and 'values' in sparse_data:
                    # Store sparse vector in the vectors dict with a specific name
                    vectors['sparse'] = SparseVector(
                        indices=sparse_data['indices'],
                        values=sparse_data['values']
                    )
            
            # Create point
            point = PointStruct(
                id=point_id,
                vector=vectors if vectors else {},
                payload=payload
            )
            
            # Upload to Qdrant
            result = self.client.upsert(
                collection_name=self.collection_name,
                points=[point]
            )
            
            if chunk_index is not None:
                logger.info(f"✅ Successfully added BGE-M3 paper {arxiv_id} chunk {chunk_index}")
            else:
                logger.info(f"✅ Successfully added BGE-M3 paper {arxiv_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error adding BGE-M3 paper {arxiv_id}: {e}")
            logger.debug(f"BGE embeddings keys: {list(bge_embeddings.keys()) if bge_embeddings else 'None'}")
            return False
    
    def _collection_exists(self) -> bool:
        """Check if collection exists"""
        try:
            self.client.get_collection(self.collection_name)
            return True
        except:
            return False
    
    def _wait_for_collection_ready(self, timeout: int = 30):
        """Wait for collection to be ready for operations"""
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                info = self.client.get_collection(self.collection_name)
                # Check status if CollectionStatus is available
                if CollectionStatus and hasattr(info, 'status'):
                    if info.status == CollectionStatus.GREEN:
                        return True
                else:
                    # Just check if collection exists
                    return True
                time.sleep(0.5)
            except:
                time.sleep(0.5)
        raise TimeoutError(f"Collection {self.collection_name} not ready after {timeout} seconds")
    
    def create_payload_indexes(self):
        """
        Create payload indexes for faster filtering and text search
        
        This method creates various index types for different fields:
        - Keyword indexes for exact matching (categories, topics, authors)
        - Text indexes for full-text search (title, abstract, chunk_text)
        
        Returns:
            bool: True if all indexes created successfully, False otherwise
        """
        try:
            from qdrant_client.models import PayloadSchemaType
            
            logger.info(f"Creating payload indexes for collection '{self.collection_name}'")
            
            # Define indexes with their types
            indexes = [
                # Text indexes for full-text search
                ("title", PayloadSchemaType.TEXT),
                ("abstract", PayloadSchemaType.TEXT),
                ("chunk_text", PayloadSchemaType.TEXT),
                
                # Keyword indexes for exact matching and filtering
                ("categories", PayloadSchemaType.KEYWORD),
                ("topics", PayloadSchemaType.KEYWORD),
                ("authors", PayloadSchemaType.KEYWORD),
                ("human_categories", PayloadSchemaType.KEYWORD),
                
                # Additional indexes for common filters
                ("arxiv_id", PayloadSchemaType.KEYWORD),
                ("published_date", PayloadSchemaType.DATETIME),  # Use datetime for date range queries
                ("is_chunked", PayloadSchemaType.BOOL),
            ]
            
            # Create each index
            for field_name, index_type in indexes:
                try:
                    self.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name=field_name,
                        field_schema=index_type,
                        wait=True  # Wait for index to be created
                    )
                    logger.info(f"✅ Created {index_type.value} index for field '{field_name}'")
                except Exception as e:
                    # Index might already exist or field might not be present
                    logger.warning(f"Could not create index for '{field_name}': {e}")
            
            logger.info("✅ Payload indexes creation completed")
            return True
            
        except ImportError:
            logger.warning("PayloadSchemaType not available in this Qdrant client version")
            logger.info("Skipping payload index creation - indexes will be created automatically on first use")
            return False
        except Exception as e:
            logger.error(f"Error creating payload indexes: {e}")
            return False
    
    def upsert_paper(self, 
                    arxiv_id: str, 
                    title: str, 
                    abstract: str, 
                    authors: List[str],
                    categories: List[str],
                    pdf_url: str,
                    abs_url: str,
                    published_date: str,
                    vector: List[float] = None,
                    dense_vector: List[float] = None,
                    sparse_vector: Dict[str, List] = None,
                    chunk_text: str = None,
                    chunk_index: int = None,
                    full_text: str = None,
                    human_categories: List[str] = None,
                    topics: List[str] = None,
                    total_chunks: int = None,
                    **additional_metadata) -> bool:
        """
        Add or update a paper in the vector database with hybrid search support
        
        Args:
            arxiv_id: ArXiv paper ID
            title: Paper title
            abstract: Paper abstract
            authors: List of authors
            categories: List of ArXiv categories
            pdf_url: URL to PDF file
            abs_url: URL to abstract page
            published_date: Publication date (ISO format string)
            vector: Legacy single embedding vector (for backward compatibility)
            dense_vector: Dense embedding vector for hybrid search (1024-dim)
            sparse_vector: Sparse vector dict with 'indices' and 'values' for hybrid search
            chunk_text: Optional chunk text for chunked documents
            chunk_index: Optional chunk index for chunked documents
            full_text: Optional full text from PDF
            human_categories: Optional human-readable categories
            topics: Optional extracted topics
            total_chunks: Optional total number of chunks for this paper
            **additional_metadata: Additional metadata to include in payload
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Generate unique point ID (include chunk index if chunked)
            if chunk_index is not None:
                point_id = self._generate_point_id(f"{arxiv_id}_{chunk_index}")
            else:
                point_id = self._generate_point_id(arxiv_id)
            
            # Prepare payload according to requirements
            payload = {
                'arxiv_id': arxiv_id,
                'title': title,
                'abstract': abstract,
                'authors': authors,
                'categories': categories,
                'pdf_url': pdf_url,
                'abs_url': abs_url,
                'published_date': published_date,
                'added_date': datetime.now().isoformat(),
                'is_chunked': chunk_index is not None
            }
            
            # Add full text if provided
            if full_text:
                payload['full_text'] = full_text
                
            # Add human-readable categories if provided
            if human_categories:
                payload['human_categories'] = human_categories
                
            # Add topics if provided
            if topics:
                payload['topics'] = topics
            
            # Add chunk-specific fields if applicable
            if chunk_index is not None:
                payload['chunk_text'] = chunk_text
                payload['chunk_index'] = chunk_index
                if total_chunks:
                    payload['total_chunks'] = total_chunks
            
            # Add any additional metadata to payload
            if additional_metadata:
                payload.update(additional_metadata)
                # DEBUG: Check if image_positions is present
                if 'image_positions' in additional_metadata and additional_metadata['image_positions']:
                    logger.info(f"  📸 Adding {len(additional_metadata['image_positions'])} image positions to chunk {chunk_index}")
            
            # DEBUG: Log image positions if present (absence is normal)
            if 'image_positions' in payload and payload['image_positions']:
                logger.debug(f"📸 Chunk {chunk_index} has {len(payload['image_positions'])} image positions")
            
            # Prepare vectors based on what's provided
            vectors = {}
            
            # Handle dense vector
            if dense_vector is not None:
                vectors["dense"] = dense_vector
            elif vector:
                # Backward compatibility: single vector
                vectors = vector
            
            # Handle sparse vector with improved fallback - store in vectors dict
            if sparse_vector is not None:
                indices = sparse_vector.get('indices', [])
                values = sparse_vector.get('values', [])
                
                # Only add sparse vector if it has content
                if indices and values and len(indices) > 0:
                    # Store sparse vector in the main vectors dict, not separately
                    vectors["sparse"] = SparseVector(
                        indices=indices,
                        values=values
                    )
                else:
                    logger.debug(f"Sparse vector empty for paper {arxiv_id}, skipping")
            
            # Check if we have at least one vector
            if not vectors:
                logger.error(f"No valid vectors provided for paper {arxiv_id}")
                return False
            
            # Create point with all vectors in one dict
            point = PointStruct(
                id=point_id,
                vector=vectors,
                payload=payload
            )
            
            # Upload to Qdrant
            result = self.client.upsert(
                collection_name=self.collection_name,
                points=[point]
            )
            
            # DEBUG: Verify what was actually saved
            if 'image_positions' in payload and payload['image_positions']:
                # Immediately retrieve the point to check if image_positions were saved
                try:
                    retrieved = self.client.retrieve(
                        collection_name=self.collection_name,
                        ids=[point_id],
                        with_payload=True
                    )
                    if retrieved and len(retrieved) > 0:
                        saved_positions = retrieved[0].payload.get('image_positions', [])
                        if saved_positions:
                            logger.warning(f"✅ VERIFIED: Chunk {chunk_index} saved with {len(saved_positions)} image_positions")
                        else:
                            logger.error(f"❌ LOST DATA: Chunk {chunk_index} saved but image_positions are MISSING!")
                            logger.error(f"   Sent: {payload['image_positions']}")
                            logger.error(f"   Retrieved payload keys: {list(retrieved[0].payload.keys())}")
                except Exception as e:
                    logger.error(f"Failed to verify saved data: {e}")
            
            if chunk_index is not None:
                logger.info(f"✅ Successfully added paper {arxiv_id} chunk {chunk_index} to collection")
            else:
                logger.info(f"✅ Successfully added paper {arxiv_id} to collection")
            return True
            
        except Exception as e:
            logger.error(f"Error adding paper {arxiv_id}: {e}")
            return False
    
    def batch_upsert(self, papers: List[Dict[str, Any]], batch_size: int = None) -> Tuple[int, int]:
        """
        Batch upsert multiple papers for better performance
        
        Args:
            papers: List of paper dictionaries with required fields and 'vector' key
            batch_size: Optional batch size (default 100, max 500)
            
        Returns:
            Tuple of (successful_count, failed_count)
        """
        batch_size = min(batch_size or self.BATCH_SIZE, self.MAX_BATCH_SIZE)
        successful = 0
        failed = 0
        
        logger.info(f"Starting batch upsert of {len(papers)} papers with batch size {batch_size}")
        
        for i in range(0, len(papers), batch_size):
            batch = papers[i:i + batch_size]
            points = []
            
            for paper in batch:
                try:
                    # Extract required fields
                    arxiv_id = paper['arxiv_id']
                    chunk_index = paper.get('chunk_index')
                    
                    # Generate point ID
                    if chunk_index is not None:
                        point_id = self._generate_point_id(f"{arxiv_id}_{chunk_index}")
                    else:
                        point_id = self._generate_point_id(arxiv_id)
                    
                    # Prepare payload (exclude vector from payload)
                    payload = {k: v for k, v in paper.items() if k != 'vector'}
                    payload['added_date'] = datetime.now().isoformat()
                    payload['is_chunked'] = chunk_index is not None
                    
                    # Create point
                    point = PointStruct(
                        id=point_id,
                        vector=paper['vector'],
                        payload=payload
                    )
                    points.append(point)
                    
                except Exception as e:
                    logger.error(f"Error preparing paper {paper.get('arxiv_id', 'unknown')}: {e}")
                    failed += 1
                    continue
            
            # Upsert batch
            if points:
                try:
                    result = self.client.upsert(
                        collection_name=self.collection_name,
                        points=points,
                        wait=True
                    )
                    successful += len(points)
                    logger.info(f"Batch {i//batch_size + 1}: Successfully upserted {len(points)} papers")
                except Exception as e:
                    logger.error(f"Error upserting batch: {e}")
                    failed += len(points)
        
        logger.info(f"Batch upsert completed: {successful} successful, {failed} failed")
        return successful, failed
    
    def search_similar(self, 
                       query_vector: List[float] = None,
                       dense_vector: List[float] = None,
                       sparse_vector: Dict[str, List] = None,
                       limit: int = 10,
                       score_threshold: float = 0.0,
                       filter_conditions: Dict[str, Any] = None,
                       text_filters: Dict[str, str] = None,
                       hybrid_mode: str = "weighted",
                       dense_weight: float = 0.7,
                       sparse_weight: float = 0.3) -> List[Dict[str, Any]]:
        """
        Search for similar papers using vector similarity with enhanced text filtering
        
        Args:
            query_vector: Legacy query embedding vector (for backward compatibility)
            dense_vector: Dense query vector for hybrid search
            sparse_vector: Sparse query vector dict for hybrid search
            limit: Maximum number of results
            score_threshold: Minimum similarity score (0-1)
            filter_conditions: Optional filter conditions for exact matching
            text_filters: Optional text search filters (e.g., {'title': 'neural', 'abstract': 'transformer'})
            hybrid_mode: How to combine dense and sparse scores ("weighted", "rrf")
            dense_weight: Weight for dense vector score (used in weighted mode)
            sparse_weight: Weight for sparse vector score (used in weighted mode)
            
        Returns:
            List of similar papers with metadata and similarity scores
        """
        try:
            from qdrant_client.models import MatchText, FusionQuery, Fusion, Prefetch
            
            # Validate sparse vector - if it has no indices, treat as None
            if sparse_vector is not None:
                if isinstance(sparse_vector, dict):
                    indices = sparse_vector.get('indices', [])
                    if not indices or len(indices) == 0:
                        logger.debug("Sparse vector has no indices, treating as None")
                        sparse_vector = None
            
            # For backward compatibility - use query_vector as dense_vector if dense not provided
            if query_vector is not None and dense_vector is None:
                dense_vector = query_vector
            
            # Build filter from conditions
            query_filter = None
            must_conditions = []
            should_conditions = []
            
            if filter_conditions or text_filters:
                try:
                    # Handle exact match filters
                    if filter_conditions:
                        # Handle categories filter
                        if 'categories' in filter_conditions:
                            categories = filter_conditions['categories']
                            if isinstance(categories, list):
                                # Match any of the categories (use should for OR logic)
                                cat_conditions = []
                                for cat in categories:
                                    cat_conditions.append(
                                        FieldCondition(
                                            key="categories",
                                            match=MatchValue(value=cat)
                                        )
                                    )
                                if len(cat_conditions) == 1:
                                    must_conditions.append(cat_conditions[0])
                                else:
                                    # Use should for OR between categories
                                    should_conditions.extend(cat_conditions)
                        
                        # Handle topics filter
                        if 'topics' in filter_conditions:
                            topics = filter_conditions['topics']
                            if isinstance(topics, list):
                                topic_conditions = []
                                for topic in topics:
                                    topic_conditions.append(
                                        FieldCondition(
                                            key="topics",
                                            match=MatchValue(value=topic)
                                        )
                                    )
                                if len(topic_conditions) == 1:
                                    must_conditions.append(topic_conditions[0])
                                else:
                                    should_conditions.extend(topic_conditions)
                        
                        # Handle author filter
                        if 'authors' in filter_conditions:
                            authors = filter_conditions['authors']
                            if isinstance(authors, list):
                                for author in authors:
                                    must_conditions.append(
                                        FieldCondition(
                                            key="authors",
                                            match=MatchValue(value=author)
                                        )
                                    )
                        
                        # Handle date range filter
                        if 'published_after' in filter_conditions:
                            must_conditions.append(
                                FieldCondition(
                                    key="published_date",
                                    range={
                                        "gte": filter_conditions['published_after']
                                    }
                                )
                            )
                        
                        if 'published_before' in filter_conditions:
                            must_conditions.append(
                                FieldCondition(
                                    key="published_date",
                                    range={
                                        "lte": filter_conditions['published_before']
                                    }
                                )
                            )
                        
                        # Handle is_chunked filter
                        if 'is_chunked' in filter_conditions:
                            must_conditions.append(
                                FieldCondition(
                                    key="is_chunked",
                                    match=MatchValue(value=filter_conditions['is_chunked'])
                                )
                            )
                    
                    # Handle text search filters
                    if text_filters:
                        # Full-text search in specific fields
                        if 'title' in text_filters:
                            must_conditions.append(
                                FieldCondition(
                                    key="title",
                                    match=MatchText(text=text_filters['title'])
                                )
                            )
                        
                        if 'abstract' in text_filters:
                            must_conditions.append(
                                FieldCondition(
                                    key="abstract",
                                    match=MatchText(text=text_filters['abstract'])
                                )
                            )
                        
                        if 'chunk_text' in text_filters:
                            must_conditions.append(
                                FieldCondition(
                                    key="chunk_text",
                                    match=MatchText(text=text_filters['chunk_text'])
                                )
                            )
                        
                        # Exact match for arxiv_id
                        if 'arxiv_id' in text_filters:
                            must_conditions.append(
                                FieldCondition(
                                    key="arxiv_id",
                                    match=MatchValue(value=text_filters['arxiv_id'])
                                )
                            )
                    
                    # Build the filter
                    if must_conditions or should_conditions:
                        filter_params = {}
                        if must_conditions:
                            filter_params['must'] = must_conditions
                        if should_conditions:
                            filter_params['should'] = should_conditions
                        query_filter = Filter(**filter_params)
                        
                except Exception as e:
                    logger.warning(f"Error building filter (indexes may help): {e}")
                    query_filter = None
            
            # Prepare search based on available vectors
            if dense_vector is not None and sparse_vector is not None:
                # Hybrid search using FusionQuery with RRF
                
                try:
                    # Convert numpy array to list if needed
                    if hasattr(dense_vector, 'tolist'):
                        dense_vector = dense_vector.tolist()
                    
                    # Prepare prefetch queries - always include dense
                    prefetch_queries = [
                        Prefetch(
                            query=dense_vector,
                            using="dense",
                            limit=limit * 3,
                            filter=query_filter,
                            score_threshold=score_threshold if score_threshold > 0 else None
                        )
                    ]
                    
                    # Only add sparse if it has data
                    if sparse_vector is not None:
                        # Convert to SparseVector if it's a dict
                        from qdrant_client.models import SparseVector
                        if isinstance(sparse_vector, dict) and 'indices' in sparse_vector and 'values' in sparse_vector:
                            sparse_query = SparseVector(
                                indices=sparse_vector['indices'],
                                values=sparse_vector['values']
                            )
                        else:
                            sparse_query = sparse_vector
                        
                        prefetch_queries.append(
                            Prefetch(
                                query=sparse_query,
                                using="sparse",
                                limit=limit * 3,
                                filter=query_filter
                            )
                        )
                    
                    # Perform fusion search using RRF
                    search_result = self.client.query_points(
                        collection_name=self.collection_name,
                        query=FusionQuery(fusion=Fusion.RRF),
                        prefetch=prefetch_queries,
                        limit=limit,
                        with_payload=True,
                        with_vectors=False
                    ).points
                    
                except Exception as e:
                    logger.error(f"Fusion search failed, falling back to dense-only: {e}")
                    # Fallback to dense-only search
                    search_result = self.client.query_points(
                        collection_name=self.collection_name,
                        query=dense_vector if isinstance(dense_vector, list) else dense_vector.tolist(),
                        using="dense",
                        query_filter=query_filter,
                        limit=limit,
                        score_threshold=score_threshold,
                        with_payload=True,
                        with_vectors=False
                    ).points
                
                # FusionQuery already handles the combination, just use the results
                
            elif dense_vector is not None:
                # Dense-only search (named vector)
                # Convert numpy array to list if needed
                if hasattr(dense_vector, 'tolist'):
                    dense_vector = dense_vector.tolist()
                    
                search_result = self.client.query_points(
                    collection_name=self.collection_name,
                    query=dense_vector,
                    using="dense",
                    query_filter=query_filter,
                    limit=limit,
                    score_threshold=score_threshold if score_threshold > 0 else None,
                    with_payload=True,
                    with_vectors=False
                ).points
            elif sparse_vector is not None:
                # Sparse-only search
                # Convert to SparseVector if it's a dict
                from qdrant_client.models import SparseVector
                if isinstance(sparse_vector, dict) and 'indices' in sparse_vector and 'values' in sparse_vector:
                    sparse_query = SparseVector(
                        indices=sparse_vector['indices'],
                        values=sparse_vector['values']
                    )
                else:
                    sparse_query = sparse_vector
                
                search_result = self.client.query_points(
                    collection_name=self.collection_name,
                    query=sparse_query,
                    using="sparse",
                    query_filter=query_filter,
                    limit=limit,
                    with_payload=True,
                    with_vectors=False
                ).points
            elif query_vector:
                # Legacy search with single vector
                search_result = self.client.query_points(
                    collection_name=self.collection_name,
                    query=query_vector,
                    query_filter=query_filter,
                    limit=limit,
                    score_threshold=score_threshold,
                    with_payload=True,
                    with_vectors=False
                ).points
            else:
                logger.error("No query vector provided for search")
                return []
            
            # Format results using _format_search_result to include all fields
            results = []
            for scored_point in search_result:
                result = self._format_search_result(scored_point.payload, scored_point.score)
                results.append(result)
            
            logger.info(f"Found {len(results)} similar papers")
            return results
            
        except Exception as e:
            logger.error(f"Error searching for similar papers: {e}")
            return []
    
    def search_with_bge_m3(self,
                           bge_embeddings: Dict[str, Any],
                           limit: int = 10,
                           score_threshold: float = 0.0,
                           filter_conditions: Dict[str, Any] = None,
                           text_filters: Dict[str, str] = None,
                           hybrid_mode: str = "weighted",
                           dense_weight: float = 0.6,
                           sparse_weight: float = 0.3) -> List[Dict[str, Any]]:
        """
        Advanced search using BGE-M3 multi-vector embeddings
        
        Args:
            bge_embeddings: Dict with 'dense' and 'sparse' query vectors
            limit: Maximum number of results
            score_threshold: Minimum similarity score
            filter_conditions: Optional filter conditions for exact matching
            text_filters: Optional text search filters
            hybrid_mode: How to combine scores ("weighted", "rrf")
            dense_weight: Weight for dense vector score
            sparse_weight: Weight for sparse vector score
            
        Returns:
            List of similar papers with metadata and hybrid scores
        """
        try:
            from qdrant_client.models import MatchText
            
            # Build filter from conditions (reuse existing logic)
            query_filter = None
            if filter_conditions or text_filters:
                query_filter = self._build_search_filter(filter_conditions, text_filters)
            
            all_results = []
            search_requests = []
            
            # Prepare search requests for different vector types
            if 'dense' in bge_embeddings:
                dense_vec = bge_embeddings['dense']
                if isinstance(dense_vec, np.ndarray):
                    dense_vec = dense_vec.tolist()
                
                search_requests.append({
                    'type': 'dense',
                    'weight': dense_weight,
                    'request': {
                        'collection_name': self.collection_name,
                        'query_vector': dense_vec,
                        'vector_name': 'dense',
                        'filter': query_filter,
                        'limit': limit * 2,  # Get more results for fusion
                        'with_payload': True,
                        'with_vectors': False
                    }
                })
            
            if 'sparse' in bge_embeddings:
                sparse_data = bge_embeddings['sparse']
                if isinstance(sparse_data, dict) and sparse_data.get('indices') and sparse_data.get('values'):
                    sparse_vec = SparseVector(
                        indices=sparse_data['indices'],
                        values=sparse_data['values']
                    )
                    
                    search_requests.append({
                        'type': 'sparse',
                        'weight': sparse_weight,
                        'request': {
                            'collection_name': self.collection_name,
                            'query_vector': sparse_vec,
                            'vector_name': 'sparse',
                            'filter': query_filter,
                            'limit': limit * 2,
                            'with_payload': True,
                            'with_vectors': False
                        }
                    })
            
            # Execute searches
            search_results = {}
            for req_data in search_requests:
                try:
                    if req_data['type'] == 'sparse':
                        # Use query_points for sparse vectors
                        results = self.client.query_points(
                            **req_data['request']
                        ).points
                    else:
                        # Use search for dense vectors
                        req = req_data['request']
                        results = self.client.search(
                            collection_name=req['collection_name'],
                            query_vector=req['query_vector'],
                            vector_name=req['vector_name'],
                            query_filter=req['filter'],
                            limit=req['limit'],
                            with_payload=req['with_payload'],
                            with_vectors=req['with_vectors']
                        )
                    
                    search_results[req_data['type']] = {
                        'results': results,
                        'weight': req_data['weight']
                    }
                    
                    logger.debug(f"{req_data['type']} search returned {len(results)} results")
                    
                except Exception as e:
                    logger.error(f"Error in {req_data['type']} search: {e}")
                    search_results[req_data['type']] = {'results': [], 'weight': req_data['weight']}
            
            # Combine results based on fusion mode
            if hybrid_mode == "weighted":
                combined_results = self._weighted_fusion(search_results)
            else:  # RRF
                combined_results = self._rrf_fusion(search_results)
            
            # Sort by combined score and apply threshold
            sorted_results = sorted(
                combined_results.items(),
                key=lambda x: x[1]['score'],
                reverse=True
            )[:limit]
            
            # Format final results
            final_results = []
            for point_id, data in sorted_results:
                if data['score'] >= score_threshold:
                    result = self._format_search_result(data['payload'], data['score'])
                    # Add fusion metadata
                    result['fusion_scores'] = {
                        k: v for k, v in data.items() 
                        if k.endswith('_score') and k != 'score'
                    }
                    result['fusion_mode'] = hybrid_mode
                    final_results.append(result)
            
            logger.info(f"BGE-M3 search found {len(final_results)} results using {len(search_results)} vector types")
            return final_results
            
        except Exception as e:
            logger.error(f"Error in BGE-M3 search: {e}")
            return []
    
    def _build_search_filter(self, filter_conditions: Dict[str, Any] = None, text_filters: Dict[str, str] = None):
        """Build search filter from conditions (extracted from search_similar method)"""
        try:
            from qdrant_client.models import MatchText
            
            must_conditions = []
            should_conditions = []
            
            # Handle exact match filters
            if filter_conditions:
                # Categories filter
                if 'categories' in filter_conditions:
                    categories = filter_conditions['categories']
                    if isinstance(categories, list):
                        if len(categories) == 1:
                            must_conditions.append(
                                FieldCondition(key="categories", match=MatchValue(value=categories[0]))
                            )
                        else:
                            should_conditions.extend([
                                FieldCondition(key="categories", match=MatchValue(value=cat))
                                for cat in categories
                            ])
                
                # Topics filter
                if 'topics' in filter_conditions:
                    topics = filter_conditions['topics']
                    if isinstance(topics, list):
                        if len(topics) == 1:
                            must_conditions.append(
                                FieldCondition(key="topics", match=MatchValue(value=topics[0]))
                            )
                        else:
                            should_conditions.extend([
                                FieldCondition(key="topics", match=MatchValue(value=topic))
                                for topic in topics
                            ])
                
                # Other filters
                if 'authors' in filter_conditions:
                    authors = filter_conditions['authors']
                    if isinstance(authors, list):
                        for author in authors:
                            must_conditions.append(
                                FieldCondition(key="authors", match=MatchValue(value=author))
                            )
                
                # Date range filters
                if 'published_after' in filter_conditions:
                    must_conditions.append(
                        FieldCondition(key="published_date", range={"gte": filter_conditions['published_after']})
                    )
                
                if 'published_before' in filter_conditions:
                    must_conditions.append(
                        FieldCondition(key="published_date", range={"lte": filter_conditions['published_before']})
                    )
                
                if 'is_chunked' in filter_conditions:
                    must_conditions.append(
                        FieldCondition(key="is_chunked", match=MatchValue(value=filter_conditions['is_chunked']))
                    )
            
            # Handle text search filters
            if text_filters:
                for field, text in text_filters.items():
                    if field in ['title', 'abstract', 'chunk_text']:
                        must_conditions.append(
                            FieldCondition(key=field, match=MatchText(text=text))
                        )
                    elif field == 'arxiv_id':
                        must_conditions.append(
                            FieldCondition(key=field, match=MatchValue(value=text))
                        )
            
            # Build filter
            if must_conditions or should_conditions:
                filter_params = {}
                if must_conditions:
                    filter_params['must'] = must_conditions
                if should_conditions:
                    filter_params['should'] = should_conditions
                return Filter(**filter_params)
                
        except Exception as e:
            logger.warning(f"Error building filter: {e}")
            
        return None
    
    def _weighted_fusion(self, search_results: Dict[str, Dict]) -> Dict[str, Dict]:
        """Weighted fusion of multiple search results"""
        combined_results = {}
        
        for search_type, data in search_results.items():
            results = data['results']
            weight = data['weight']
            
            for result in results:
                point_id = result.id
                score = result.score * weight
                
                if point_id in combined_results:
                    combined_results[point_id]['score'] += score
                    combined_results[point_id][f'{search_type}_score'] = result.score
                else:
                    combined_results[point_id] = {
                        'score': score,
                        'payload': result.payload,
                        f'{search_type}_score': result.score
                    }
        
        return combined_results
    
    def _rrf_fusion(self, search_results: Dict[str, Dict], k: int = 60) -> Dict[str, Dict]:
        """Reciprocal Rank Fusion of multiple search results"""
        combined_results = {}
        
        for search_type, data in search_results.items():
            results = data['results']
            
            for rank, result in enumerate(results, 1):
                point_id = result.id
                rrf_score = 1 / (k + rank)
                
                if point_id in combined_results:
                    combined_results[point_id]['score'] += rrf_score
                    combined_results[point_id][f'{search_type}_score'] = result.score
                    combined_results[point_id][f'{search_type}_rank'] = rank
                else:
                    combined_results[point_id] = {
                        'score': rrf_score,
                        'payload': result.payload,
                        f'{search_type}_score': result.score,
                        f'{search_type}_rank': rank
                    }
        
        return combined_results
    
    def _format_search_result(self, payload: Dict, score: float) -> Dict[str, Any]:
        """Format a search result payload into standard format"""
        # DEBUG: Check what's in payload
        if payload.get('postgres_chunk_id'):
            logger.info(f"DEBUG: Found postgres_chunk_id in payload: {payload.get('postgres_chunk_id')}")
        else:
            logger.warning(f"DEBUG: No postgres_chunk_id in payload. Keys: {list(payload.keys())}")
        
        return {
            'score': score,
            'arxiv_id': payload['arxiv_id'],
            'title': payload['title'],
            'abstract': payload['abstract'],
            'authors': payload['authors'],
            'categories': payload['categories'],
            'published_date': payload.get('published_date'),
            'pdf_url': payload.get('pdf_url'),
            'abs_url': payload.get('abs_url'),
            'is_chunked': payload.get('is_chunked', False),
            'chunk_index': payload.get('chunk_index'),
            'chunk_text': payload.get('chunk_text'),
            'embedding_model': payload.get('embedding_model', 'unknown'),
            # Preserve postgres_chunk_id for image retrieval
            'postgres_chunk_id': payload.get('postgres_chunk_id'),
            # Preserve image_positions if present
            'image_positions': payload.get('image_positions', [])
        }
    
    def get_paper(self, arxiv_id: str, include_chunks: bool = False) -> Optional[Dict[str, Any]]:
        """
        Retrieve a specific paper by ArXiv ID
        
        Args:
            arxiv_id: ArXiv paper ID
            include_chunks: If True, also retrieve all chunks for chunked documents
            
        Returns:
            Paper data with metadata or None if not found
        """
        try:
            point_id = self._generate_point_id(arxiv_id)
            
            # Retrieve main paper
            result = self.client.retrieve(
                collection_name=self.collection_name,
                ids=[point_id],
                with_payload=True,
                with_vectors=False
            )
            
            if not result:
                return None
            
            paper_data = result[0].payload
            
            # If paper is chunked and chunks are requested
            if include_chunks and paper_data.get('is_chunked'):
                # Search for all chunks of this paper
                chunks_filter = Filter(
                    must=[
                        FieldCondition(
                            key="arxiv_id",
                            match=MatchValue(value=arxiv_id)
                        ),
                        FieldCondition(
                            key="is_chunked",
                            match=MatchValue(value=True)
                        )
                    ]
                )
                
                # Scroll through all chunks
                chunks = []
                scroll_result = self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=chunks_filter,
                    limit=100,
                    with_payload=True,
                    with_vectors=False
                )
                
                for point in scroll_result[0]:
                    chunk_data = point.payload
                    chunks.append({
                        'chunk_index': chunk_data.get('chunk_index'),
                        'chunk_text': chunk_data.get('chunk_text')
                    })
                
                # Sort chunks by index
                chunks.sort(key=lambda x: x.get('chunk_index', 0))
                paper_data['chunks'] = chunks
            
            return paper_data
            
        except Exception as e:
            logger.error(f"Error retrieving paper {arxiv_id}: {e}")
            return None
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        try:
            # Get collection info
            info = self.client.get_collection(self.collection_name)
            
            stats = {
                'collection_name': self.collection_name,
                'total_points': info.points_count,
                'vectors_config': str(info.config.params.vectors),
                'status': info.status
            }
            
            # Add sparse vectors info if available
            if hasattr(info.config.params, 'sparse_vectors'):
                stats['sparse_vectors'] = str(info.config.params.sparse_vectors)
            
            # Get payload schema if available
            if hasattr(info, 'payload_schema'):
                stats['payload_schema'] = info.payload_schema
            
            return stats
            
        except Exception as e:
            logger.error(f"Error retrieving paper {arxiv_id}: {e}")
            return None
    
    def delete_paper(self, arxiv_id: str, delete_chunks: bool = True) -> bool:
        """
        Delete a paper from the collection
        
        Args:
            arxiv_id: ArXiv paper ID
            delete_chunks: If True, also delete all chunks for this paper
            
        Returns:
            True if successful, False otherwise
        """
        try:
            points_to_delete = []
            
            # Add main paper ID
            point_id = self._generate_point_id(arxiv_id)
            points_to_delete.append(point_id)
            
            # If deleting chunks, generate chunk IDs
            # Since we can't filter without index, we'll try to delete common chunk patterns
            if delete_chunks:
                # Try to delete up to 100 chunks (should be enough for most papers)
                for i in range(100):
                    chunk_id = self._generate_point_id(f"{arxiv_id}_{i}")
                    points_to_delete.append(chunk_id)
            
            # Delete all points (Qdrant will ignore non-existent IDs)
            if points_to_delete:
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=points_to_delete  # Pass list directly
                )
                
                logger.info(f"Successfully deleted paper {arxiv_id}")
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error deleting paper {arxiv_id}: {e}")
            return False
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get detailed statistics about the collection
        
        Returns:
            Dictionary with comprehensive collection statistics
        """
        try:
            if not self._collection_exists():
                return {
                    'exists': False,
                    'collection_name': self.collection_name
                }
            
            collection_info = self.client.get_collection(self.collection_name)
            
            # Get category distribution
            category_counts = {}
            try:
                # Sample some points to get category distribution
                sample = self.client.scroll(
                    collection_name=self.collection_name,
                    limit=1000,
                    with_payload=["categories"],
                    with_vectors=False
                )[0]
                
                for point in sample:
                    categories = point.payload.get('categories', [])
                    for cat in categories:
                        category_counts[cat] = category_counts.get(cat, 0) + 1
            except:
                pass
            
            # Handle both single vector and named vector configurations
            vector_info = {}
            if hasattr(collection_info.config.params, 'vectors'):
                vectors_config = collection_info.config.params.vectors
                if isinstance(vectors_config, dict):
                    # Named vectors (hybrid search)
                    for name, config in vectors_config.items():
                        vector_info[f'{name}_size'] = config.size
                        vector_info[f'{name}_distance'] = config.distance.name
                else:
                    # Single vector
                    vector_info['vector_size'] = vectors_config.size
                    vector_info['distance_metric'] = vectors_config.distance.name
            
            stats = {
                'exists': True,
                'collection_name': self.collection_name,
                'total_points': collection_info.points_count,
                **vector_info,  # Include vector configuration info
                'status': collection_info.status.name if hasattr(collection_info, 'status') else 'unknown',
                'indexed_vectors': getattr(collection_info, 'indexed_vectors_count', None),
                'segments_count': len(collection_info.segments) if hasattr(collection_info, 'segments') else None,
                'category_distribution': category_counts,
                'optimizer_status': getattr(collection_info, 'optimizer_status', None),
                'disk_usage_bytes': getattr(collection_info, 'disk_data_size', None)
            }
            
            # Clean up None values
            stats = {k: v for k, v in stats.items() if v is not None}
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting collection statistics: {e}")
            return {'error': str(e)}
    
    def paper_exists(self, arxiv_id: str) -> bool:
        """
        Check if a paper exists in the collection
        
        Args:
            arxiv_id: ArXiv paper ID
            
        Returns:
            True if paper exists, False otherwise
        """
        logger.info(f"🔎 paper_exists() CALLED for {arxiv_id}")
        try:
            point_id = self._generate_point_id(arxiv_id)
            logger.info(f"🔎 paper_exists() generated point_id: {point_id}")
            
            logger.info(f"🔎 paper_exists() BEFORE client.retrieve() for {arxiv_id}")
            result = self.client.retrieve(
                collection_name=self.collection_name,
                ids=[point_id],
                with_payload=False,
                with_vectors=False
            )
            logger.info(f"🔎 paper_exists() AFTER client.retrieve() for {arxiv_id} - Found: {len(result)} points")
            
            exists = len(result) > 0
            logger.info(f"🔎 paper_exists() RETURNING {exists} for {arxiv_id}")
            return exists
        except Exception as e:
            logger.error(f"🔎 paper_exists() ERROR for {arxiv_id}: {e}")
            return False
    
    def count_papers(self) -> int:
        """
        Get total count of papers (excluding chunks)
        
        Returns:
            Number of unique papers in collection
        """
        try:
            # Count papers that are not chunks
            count_filter = Filter(
                must=[
                    FieldCondition(
                        key="is_chunked",
                        match=MatchValue(value=False)
                    )
                ]
            )
            
            result = self.client.count(
                collection_name=self.collection_name,
                count_filter=count_filter
            )
            
            return result.count
        except:
            # Fallback to total point count if filtering not supported
            try:
                info = self.client.get_collection(self.collection_name)
                return info.points_count
            except:
                return 0
    
    def optimize_collection(self) -> bool:
        """
        Optimize collection for better search performance
        
        Returns:
            True if optimization started successfully
        """
        try:
            logger.info(f"Starting optimization of collection '{self.collection_name}'")
            
            # Update collection optimizer settings if available
            if OptimizersConfigDiff is not None:
                self.client.update_collection(
                    collection_name=self.collection_name,
                    optimizer_config=OptimizersConfigDiff(
                        indexing_threshold=10000,
                        memmap_threshold=20000
                    )
                )
            else:
                logger.info("Optimizer config not available in this Qdrant version")
            
            logger.info("✅ Collection optimization initiated")
            return True
            
        except Exception as e:
            logger.error(f"Error optimizing collection: {e}")
            return False
    
    def ensure_indexes(self) -> bool:
        """
        Ensure payload indexes exist for the collection (use for existing collections)
        
        This method checks if the collection exists and creates indexes if needed.
        It's useful for adding indexes to existing collections that were created
        without them.
        
        Returns:
            bool: True if indexes exist or were created successfully
        """
        try:
            if not self._collection_exists():
                logger.warning(f"Collection '{self.collection_name}' does not exist")
                return False
            
            logger.info(f"Ensuring indexes for existing collection '{self.collection_name}'")
            return self.create_payload_indexes()
            
        except Exception as e:
            logger.error(f"Error ensuring indexes: {e}")
            return False
    
    def list_indexes(self) -> Dict[str, Any]:
        """
        List all payload indexes for the collection
        
        Returns:
            Dict containing index information for each field
        """
        try:
            if not self._collection_exists():
                return {'error': f"Collection '{self.collection_name}' does not exist"}
            
            # Get collection info which includes payload schema
            collection_info = self.client.get_collection(self.collection_name)
            
            indexes = {}
            if hasattr(collection_info.config, 'payload_schema') and collection_info.config.payload_schema:
                for field_name, field_info in collection_info.config.payload_schema.items():
                    indexes[field_name] = {
                        'type': field_info.__class__.__name__ if field_info else 'unknown'
                    }
            
            return {
                'collection': self.collection_name,
                'indexes': indexes if indexes else 'No indexes found'
            }
            
        except Exception as e:
            logger.error(f"Error listing indexes: {e}")
            return {'error': str(e)}
    
    def _generate_point_id(self, identifier: str) -> str:
        """Generate a unique point ID from identifier"""
        # Use a stable hash for consistent IDs
        # Convert to integer for Qdrant (some versions prefer integer IDs)
        hash_hex = hashlib.md5(identifier.encode()).hexdigest()
        # Take first 16 chars and convert to int (fits in 64-bit)
        return int(hash_hex[:16], 16)
    
    def search_similar_papers(self, **kwargs) -> List[Dict[str, Any]]:
        """
        Alias for search_similar method for backward compatibility
        
        Returns:
            List of similar papers with metadata and similarity scores
        """
        return self.search_similar(**kwargs)
    
    def close(self):
        """Close the Qdrant client connection"""
        if self.client:
            # Qdrant client doesn't need explicit closing
            logger.info("Qdrant connection closed")

# Quick test function
def test_connection():
    """Test Qdrant connection and basic operations"""
    try:
        manager = QdrantManager()
        stats = manager.get_statistics()
        print("✅ Qdrant connection successful!")
        print(f"📊 Collection stats: {json.dumps(stats, indent=2)}")
        return True
    except Exception as e:
        print(f"❌ Qdrant connection failed: {e}")
        return False

if __name__ == "__main__":
    test_connection()