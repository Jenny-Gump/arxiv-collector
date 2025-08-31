#!/usr/bin/env python3
"""
ArXiv Collector - Unified Data Pipeline for Research Paper Collection
Integrates all components: ArXiv client, enhanced HTML processing, BGE-M3 embeddings,
hybrid search, BGE reranker, quality monitoring, contextual retrieval, and image management

Phase 10: Complete pipeline integration with production-ready orchestration
"""

# CRITICAL: Set thread limits BEFORE importing any libraries
# This prevents deadlocks between OpenMP, Tokenizers, and Python threading
import os
os.environ['OMP_NUM_THREADS'] = '1'           # OpenMP threads (PyTorch)
os.environ['TOKENIZERS_PARALLELISM'] = 'false' # Disable Rayon threads
os.environ['MKL_NUM_THREADS'] = '1'           # Intel MKL
os.environ['NUMEXPR_NUM_THREADS'] = '1'       # NumExpr
os.environ['OPENBLAS_NUM_THREADS'] = '1'      # OpenBLAS
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'    # macOS Accelerate
os.environ['TORCH_NUM_THREADS'] = '1'         # PyTorch threads
os.environ['TF_NUM_THREADS'] = '1'            # TensorFlow threads (if used)
os.environ['RAYON_NUM_THREADS'] = '1'         # Rust Rayon threads

import argparse
import json
import logging
import sys
import time
import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# Configure PyTorch threads after import
import torch
torch.set_num_threads(1)  # Limit PyTorch to single thread per process

# Local imports - Core components
import config
from arxiv_client import ArxivClient, ArxivPaper
from pdf_processor import PDFProcessor
from qdrant_manager import QdrantManager
from topic_extractor import TopicExtractor

# Phase 10 imports - Integrated components
from bge_m3_embedder import BGEM3Embedder
from enhanced_html_processor import EnhancedHTMLProcessor
from contextual_embedder import ContextualEmbedder
from hybrid_search import AdvancedHybridSearch, SearchConfig
from reranker import Reranker
from image_manager import ImageManager
from pdf_image_extractor import PDFImageExtractor
from monitoring.monitoring_integration import MonitoringIntegration
from quality_metrics import SearchQualityEvaluator
from pipeline_manager import PipelineManager
from batch_processor import BatchProcessor

# PostgreSQL integration
from postgres_manager import PostgresManager

# Set up logging with improved file handling
config.ensure_directories()

# Clear existing handlers to avoid duplicates
logging.getLogger().handlers = []

# Create formatters
log_formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# Console handler
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(getattr(logging, config.LOG_LEVEL))
console_handler.setFormatter(log_formatter)

# File handler with absolute path and immediate flush
from logging.handlers import RotatingFileHandler
log_file_path = Path(config.LOG_FILE).absolute()
log_file_path.parent.mkdir(parents=True, exist_ok=True)

file_handler = RotatingFileHandler(
    str(log_file_path),
    maxBytes=50*1024*1024,  # 50MB
    backupCount=5,
    encoding='utf-8'
)
file_handler.setLevel(getattr(logging, config.LOG_LEVEL))
file_handler.setFormatter(log_formatter)

# Error file handler - only ERROR and CRITICAL
error_log_path = log_file_path.parent / 'errors.log'
error_handler = RotatingFileHandler(
    str(error_log_path),
    maxBytes=10*1024*1024,  # 10MB
    backupCount=3,
    encoding='utf-8'
)
error_handler.setLevel(logging.ERROR)
error_handler.setFormatter(log_formatter)

# Configure root logger
root_logger = logging.getLogger()
root_logger.setLevel(logging.DEBUG)  # Capture all levels
root_logger.addHandler(console_handler)
root_logger.addHandler(file_handler)
root_logger.addHandler(error_handler)

# Get module logger
logger = logging.getLogger(__name__)

# Test logging
logger.info(f"✅ Logging initialized - Main log: {log_file_path}")
logger.info(f"✅ Error log: {error_log_path}")
logger.debug("Debug logging enabled")

def check_logging_status():
    """Check if logging is working properly"""
    try:
        # Check if log files exist and are writable
        if log_file_path.exists():
            size = log_file_path.stat().st_size
            logger.info(f"📊 Main log file size: {size:,} bytes")
        else:
            logger.warning(f"⚠️ Main log file not created yet: {log_file_path}")
            
        if error_log_path.exists():
            size = error_log_path.stat().st_size
            logger.info(f"📊 Error log file size: {size:,} bytes")
        else:
            logger.info("ℹ️ Error log file not created yet (no errors)")
            
        # Force flush all handlers
        for handler in root_logger.handlers:
            handler.flush()
            
        return True
    except Exception as e:
        print(f"❌ Logging check failed: {e}")
        return False

# Check logging status on startup
check_logging_status()


class ArxivCollector:
    """Unified ArXiv paper collection system with complete pipeline integration
    
    Phase 10 Features:
    - BGE-M3 embeddings (dense, sparse)
    - Enhanced HTML processing with multi-source support
    - Advanced hybrid search with multiple strategies
    - BGE reranker for result quality improvement
    - Comprehensive quality monitoring and SLO tracking
    - Image extraction and management system
    - Contextual retrieval for better search results
    - Production-ready pipeline orchestration
    """
    
    def __init__(self, mode: str = "production"):
        """Initialize unified pipeline with all integrated components
        
        Args:
            mode: Operating mode ('production', 'development', 'test')
        """
        self.mode = mode
        logger.info(f"Initializing ArXiv Collector (Mode: {mode})...")
        
        # Validate critical configuration FIRST
        try:
            config.validate_config()
            logger.info("✅ Configuration validated successfully")
        except ValueError as e:
            logger.error(f"CRITICAL CONFIGURATION ERROR: {e}")
            raise SystemExit(f"Cannot start system: {e}")
        
        # Initialize core components with comprehensive error handling
        try:
            # Core ArXiv and Qdrant components
            self.arxiv_client = ArxivClient()
            self.qdrant_manager = QdrantManager()
            logger.info("✅ Core components initialized")
            
            # Initialize PostgreSQL manager for raw data storage
            logger.info("🐘 Initializing PostgreSQL manager...")
            self.postgres_manager = PostgresManager(
                db_config={
                    'host': config.POSTGRES_HOST,
                    'port': config.POSTGRES_PORT,
                    'database': config.POSTGRES_DB,
                    'user': config.POSTGRES_USER,
                    'password': config.POSTGRES_PASSWORD
                }
            )
            logger.info("✅ PostgreSQL manager initialized")
            
            # Initialize BGE-M3 embedder (replaces old sentence-transformers)
            logger.info("🧠 Initializing BGE-M3 embedder...")
            self.bge_m3_embedder = BGEM3Embedder(
                use_fp16=True,
                batch_size=32 if mode == "production" else 16
            )
            logger.info("✅ BGE-M3 embedder initialized")
            
            # Initialize enhanced HTML processor
            logger.info("🌐 Initializing enhanced HTML processor...")
            self.html_processor = EnhancedHTMLProcessor(
                timeout=30,
                cache_checks=True
            )
            logger.info("✅ Enhanced HTML processor initialized")
            
            # Initialize PDF processor with smart selection
            if config.USE_FIRECRAWL:
                logger.info("🔥 Using Firecrawl for PDF to Markdown conversion")
                from firecrawl_processor import FirecrawlProcessor
                self.pdf_processor = FirecrawlProcessor()
                self.use_firecrawl = True
            else:
                logger.info("📄 Using local PDF processor")
                self.pdf_processor = PDFProcessor()
                self.use_firecrawl = False
            
            # Initialize topic extractor with Gemini API
            self.topic_extractor = TopicExtractor()
            logger.info("✅ Topic extractor initialized")
            
            # Initialize contextual embedder
            self.contextual_embedder = ContextualEmbedder()
            logger.info("✅ Contextual embedder initialized")
            
        except Exception as e:
            logger.error(f"CRITICAL: Failed to initialize core components: {e}")
            raise SystemExit(f"System initialization failed: {e}")
        
        # Initialize advanced components
        try:
            # Advanced hybrid search system
            logger.info("🔍 Initializing advanced hybrid search...")
            self.hybrid_search = AdvancedHybridSearch(
                qdrant_manager=self.qdrant_manager,
                embedder=self.bge_m3_embedder,
                config=SearchConfig(
                    dense_weight=0.7,
                    sparse_weight=0.3,
                    diversity_factor=0.7  # MMR diversity
                )
            )
            logger.info("✅ Advanced hybrid search initialized")
            
            # BGE reranker for search quality improvement
            logger.info("🎯 Initializing BGE reranker...")
            self.reranker = None
            self.reranking_enabled = False
            try:
                self.reranker = Reranker()
                self.reranker.warmup()
                self.reranking_enabled = True
                logger.info("✅ BGE reranker initialized successfully")
            except Exception as e:
                logger.warning(f"Failed to initialize reranker: {e}")
                logger.warning("Continuing without reranking functionality")
                self.reranker = None
                self.reranking_enabled = False
            
            # Image management system
            logger.info("🖼️ Initializing image management system...")
            self.image_manager = ImageManager(
                storage_path=config.BASE_DIR / "images",
                postgres_manager=self.postgres_manager
            )
            
            # PDF Image extractor for direct PDF image extraction
            logger.info("📄 Initializing PDF image extractor...")
            self.pdf_image_extractor = PDFImageExtractor(
                min_width=100,
                min_height=100,
                extract_vector_graphics=True
            )
            logger.info("✅ Image management system initialized")
            
            # Quality monitoring integration
            if mode == "production":
                logger.info("📊 Initializing monitoring integration...")
                self.monitoring = MonitoringIntegration(
                    validation_dataset_path=str(config.BASE_DIR / "validation_dataset.json"),
                    enable_real_time=True
                )
                logger.info("✅ Monitoring integration initialized")
            else:
                self.monitoring = None
                
        except Exception as e:
            logger.warning(f"Advanced components initialization failed: {e}")
            logger.warning("Continuing with basic functionality")
            self.hybrid_search = None
            self.image_manager = None
            self.pdf_image_extractor = None
            self.monitoring = None
        
        # Initialize pipeline orchestration
        try:
            logger.info("🎼 Initializing pipeline manager...")
            self.pipeline_manager = PipelineManager(
                collector=self,
                max_workers=8 if mode == "production" else 4,
                checkpoint_interval=50,
                enable_recovery=True
            )
            
            logger.info("📦 Initializing batch processor...")
            from batch_processor import BatchConfig
            batch_config = BatchConfig(
                batch_size=20 if mode == "production" else 10,
                max_concurrent_batches=3 if mode == "production" else 2
            )
            self.batch_processor = BatchProcessor(
                pipeline_manager=self.pipeline_manager,
                config=batch_config
            )
            logger.info("✅ Pipeline orchestration initialized")
            
        except Exception as e:
            logger.error(f"Pipeline orchestration initialization failed: {e}")
            self.pipeline_manager = None
            self.batch_processor = None
        
        # Legacy compatibility - maintain old interface
        self.embedding_model = self.bge_m3_embedder  # For backward compatibility
        self.embedding_dim = BGEM3Embedder.DENSE_DIM  # BGE-M3 uses 1024-dim vectors
        
        # Progress tracking
        self.progress_file = config.BASE_DIR / "progress.json"
        self.checkpoint_interval = 50
        self.batch_size = 20 if mode == "production" else 10
        
        # Performance statistics
        self.stats = {
            'total_processed': 0,
            'successful_processed': 0,
            'failed_processed': 0,
            'start_time': datetime.now().isoformat(),
            'mode': mode
        }
        
        logger.info(f"✅ ArXiv Collector initialized successfully (Mode: {mode})")
        logger.info(f"📊 Embedding dimension: {self.embedding_dim}")
        logger.info(f"🎯 Reranking enabled: {getattr(self, 'reranking_enabled', False)}")
        logger.info(f"🔧 Advanced features enabled: {self.hybrid_search is not None}")
    
    def generate_embeddings(self, text: str, embedding_type: str = "dense") -> Optional[Union[List[float], Dict[str, Any]]]:
        """
        Generate embeddings using BGE-M3 (dense, sparse)
        
        Args:
            text: Text content to embed
            embedding_type: Type of embedding ('dense', 'sparse', 'all')
            
        Returns:
            Embedding vector(s) or None if failed
        """
        try:
            if not text or not text.strip():
                logger.warning("Empty text provided for embedding generation")
                return None
            
            # Use BGE-M3 for high-quality embeddings
            if embedding_type == "dense":
                result = self.bge_m3_embedder.encode_batch(
                    [text], 
                    return_dense=True,
                    return_sparse=False
                )
                if result and 'dense' in result and len(result['dense']) > 0:
                    return result['dense'][0].tolist()
            elif embedding_type == "sparse":
                result = self.bge_m3_embedder.encode_batch(
                    [text],
                    return_dense=False,
                    return_sparse=True
                )
                if result and 'sparse' in result and len(result['sparse']) > 0:
                    return result['sparse'][0]
            elif embedding_type == "all":
                # Generate both types of embeddings
                result = self.bge_m3_embedder.encode_batch(
                    [text],
                    return_dense=True,
                    return_sparse=True
                )
                
                return {
                    'dense': result['dense'][0].tolist() if result and 'dense' in result and len(result['dense']) > 0 else None,
                    'sparse': result['sparse'][0] if result and 'sparse' in result and len(result['sparse']) > 0 else None
                }
            
            return None
            
        except Exception as e:
            logger.error(f"Error generating {embedding_type} embeddings: {e}")
            return None
    
    def fit_sparse_encoder(self, corpus: List[str]):
        """
        Fit the sparse encoder on a corpus of texts
        
        Args:
            corpus: List of text documents to fit the encoder on
        """
        try:
            if not corpus:
                logger.warning("Empty corpus provided for sparse encoder fitting")
                return
            
            logger.info(f"Fitting sparse encoder on {len(corpus)} documents...")
            self.sparse_encoder.fit(corpus)
            
            # Save the fitted model
            self.sparse_model_path.parent.mkdir(parents=True, exist_ok=True)
            self.sparse_encoder.save_model(str(self.sparse_model_path))
            logger.info(f"Sparse encoder fitted and saved to {self.sparse_model_path}")
            
        except Exception as e:
            logger.error(f"Error fitting sparse encoder: {e}")
    
    def process_paper(self, paper: ArxivPaper) -> bool:
        """
        Process a single paper with PostgreSQL as primary storage
        Flow: ArXiv → PostgreSQL (raw data) → Qdrant (vectors)
        
        Args:
            paper: ArxivPaper object
            
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.debug(f"Processing paper: {paper.arxiv_id} - {paper.title[:60]}...")
            start_time = time.time()
            
            # Step 0: Check if already processed or has processing status
            try:
                with self.postgres_manager.get_connection() as conn:
                    with conn.cursor() as cur:
                        # First check if paper exists in raw_papers table
                        cur.execute(
                            "SELECT id FROM raw_papers WHERE arxiv_id = %s",
                            (paper.arxiv_id,)
                        )
                        existing_paper = cur.fetchone()
                        if existing_paper:
                            logger.info(f"⏭️ Skipping {paper.arxiv_id} - already in database (paper_id: {existing_paper[0]})")
                            return True
                        
                        # Then check processing status
                        cur.execute(
                            "SELECT status, attempt_count FROM processing_status WHERE arxiv_id = %s",
                            (paper.arxiv_id,)
                        )
                        existing_status = cur.fetchone()
                        
                        if existing_status:
                            status, attempts = existing_status
                            if status == 'processed':
                                logger.info(f"⏭️ Skipping {paper.arxiv_id} - already processed")
                                return True
                            elif status == 'content_too_short' and attempts >= 2:
                                logger.info(f"⏭️ Skipping {paper.arxiv_id} - marked as too short after {attempts} attempts")
                                return False
                            else:
                                logger.info(f"🔄 Retrying {paper.arxiv_id} - previous status: {status} (attempt {attempts + 1})")
            except Exception as e:
                logger.debug(f"Could not check processing status: {e}")
            
            # Step 1: Multi-source content extraction with enhanced HTML processing
            content_sources = self._extract_content_from_multiple_sources(paper)
            
            if not content_sources['success']:
                logger.warning(f"⚠️ No content sources available for {paper.arxiv_id}")
                content_sources = {'text': paper.abstract, 'source': 'abstract_only', 'success': True}
            
            full_text = content_sources['text']
            content_source = content_sources['source']
            
            logger.info(f"✅ Content extracted from {content_source} for {paper.arxiv_id} ({len(full_text)} chars)")
            
            # Step 2: Image extraction if available
            extracted_images = []
            logger.info(f"🔍 Starting image extraction: content_source={content_source}, has_html_processor={self.html_processor is not None}")
            logger.info(f"📊 Content sources available: {list(content_sources.keys())}")
            
            # Try enhanced HTML processor first for better position tracking
            if self.html_processor and content_source.startswith('html_'):
                try:
                    logger.info(f"🎯 Using EnhancedHTMLProcessor for image extraction with position tracking")
                    result = self.html_processor.process_with_fallback(paper.arxiv_id, full_text=full_text)
                    
                    if result and result.get('success'):
                        raw_images = result.get('images', [])
                        logger.info(f"📸 Enhanced processor extracted {len(raw_images)} images with positions")
                        
                        # DEBUG: Check if positions are present
                        images_with_pos = sum(1 for img in raw_images if img.get('text_position') is not None)
                        logger.info(f"   📍 Images with text_position: {images_with_pos}/{len(raw_images)}")
                        
                        # Convert to format expected by pipeline
                        import hashlib
                        for img in raw_images:
                            # Generate hash from URL if not present
                            img_hash = hashlib.sha256(img.get('original_url', img.get('url', '')).encode()).hexdigest()
                            
                            extracted_images.append({
                                'hash': img_hash,
                                'url': img.get('original_url', img.get('url', '')),
                                'caption': img.get('caption', ''),
                                'alt_text': img.get('alt_text', ''),
                                'type': img.get('type', 'figure'),
                                'section': img.get('section', ''),
                                'width': img.get('width', 0),
                                'height': img.get('height', 0),
                                'quality_score': img.get('quality_score', 0.0),
                                'text_position': img.get('text_position'),  # Position tracking
                                'position_in_doc': img.get('text_position'),  # Copy text_position to position_in_doc
                                'paragraph_number': img.get('paragraph_number'),  # Paragraph tracking
                                'context_before': img.get('context_before'),  # Context tracking
                                'context_after': img.get('context_after'),    # Context tracking
                                'format': 'image/png'
                            })
                    else:
                        logger.warning("Enhanced HTML processor failed, falling back to ImageManager")
                except Exception as e:
                    logger.warning(f"Enhanced HTML processor error: {e}, falling back to ImageManager")
            
            # Fallback to original ImageManager if enhanced processor didn't work
            if not extracted_images and self.image_manager:
                logger.info(f"📸 Attempting ImageManager extraction (no images yet, content_source={content_source})")
                try:
                    # Extract images based on content source
                    if content_source.startswith('html_'):
                        # Try HTML image extraction first
                        html_url = content_sources.get('html_url')
                        logger.debug(f"  📍 HTML URL: {html_url}")
                        if html_url:
                            logger.debug(f"  🚀 Calling extract_images_from_html with full_text...")
                            extracted_images = self.image_manager.extract_images_from_html(
                                html_url=html_url,
                                paper_id=paper.arxiv_id,
                                arxiv_id=paper.arxiv_id,
                                full_text=full_text  # Pass the actual full text for accurate position calculation
                            )
                    
                    # For PDF/Firecrawl sources or if no HTML images found, try PDF
                    if content_source in ['pdf', 'pdf_local', 'firecrawl', 'firecrawl_markdown'] or (content_source.startswith('html_') and not extracted_images):
                        logger.debug(f"  📄 Attempting PDF image extraction (source: {content_source}, existing images: {len(extracted_images)})")
                        # Try to download and extract from PDF using dedicated PDF extractor
                        try:
                            # Download PDF if not exists
                            pdf_path = self._ensure_pdf_downloaded(paper)
                            if pdf_path and pdf_path.exists() and self.pdf_image_extractor:
                                logger.info(f"🔧 Using PDFImageExtractor for {pdf_path}")
                                pdf_images = self.pdf_image_extractor.extract_images(
                                    pdf_path=pdf_path,
                                    paper_title=paper.title,
                                    arxiv_id=paper.arxiv_id
                                )
                                if pdf_images:
                                    logger.info(f"📷 Extracted {len(pdf_images)} images from PDF using PyMuPDF")
                                    # Convert PDF extractor format to expected format
                                    for img in pdf_images:
                                        extracted_images.append({
                                            'hash': img.get('hash', ''),
                                            'url': img.get('source_url', ''),
                                            'data': img.get('image_data'),
                                            'caption': img.get('caption', ''),
                                            'alt_text': img.get('context_text', ''),
                                            'type': 'pdf_extracted',
                                            'page_number': img.get('page_num', 0),
                                            'position_in_doc': img.get('position_in_text', 0),  # Add position_in_doc for PDF images
                                            'width': img.get('width', 0),
                                            'height': img.get('height', 0)
                                        })
                            elif not self.pdf_image_extractor:
                                logger.warning("PDF image extractor not available")
                        except Exception as e:
                            logger.warning(f"PDF image extraction failed: {e}")
                    
                    if extracted_images:
                        logger.info(f"🖼️ Extracted {len(extracted_images)} images for {paper.arxiv_id}")
                    else:
                        logger.warning(f"⚠️ No images extracted from ImageManager for {paper.arxiv_id} (content_source={content_source})")
                        
                except Exception as e:
                    logger.warning(f"Image extraction failed for {paper.arxiv_id}: {e}")
            
            # Step 3: Process extracted images (download and upload to Yandex.Disk)
            if extracted_images and self.image_manager:
                logger.info(f"🚀 Processing {len(extracted_images)} extracted images...")
                processed_images = []
                
                for idx, img_info in enumerate(extracted_images):
                    try:
                        logger.info(f"  [{idx+1}/{len(extracted_images)}] Processing image: {img_info.get('url', 'no-url')[:100]}...")
                        
                        # Process image (download, store locally, upload to Yandex)
                        # process_image modifies img_info in-place and returns hash
                        image_hash = self.image_manager.process_image(
                            image_info=img_info,
                            paper_id=paper.arxiv_id,
                            arxiv_id=paper.arxiv_id
                        )
                        
                        if image_hash:
                            # img_info уже изменен process_image
                            img_info['hash'] = image_hash
                            img_info['image_data'] = img_info.pop('stored_data', None)  # Переносим данные
                            img_info['local_path'] = img_info.pop('stored_path', '')  # Переносим путь
                            processed_images.append(img_info)
                            logger.info(f"    ✅ Image processed successfully")
                            if img_info.get('yandex_disk_url'):
                                logger.info(f"    ☁️ Uploaded to Yandex.Disk: {img_info['yandex_disk_url']}")
                        else:
                            logger.warning(f"    ⚠️ Failed to process image")
                            processed_images.append(img_info)  # Keep original info even if processing failed
                            
                    except Exception as e:
                        logger.error(f"    ❌ Error processing image {idx+1}: {e}")
                        processed_images.append(img_info)  # Keep original info
                
                # Update extracted_images with processed data
                extracted_images = processed_images
                
                # Подсчет успешно загруженных на Яндекс.Диск
                yandex_uploaded = len([p for p in processed_images if p.get('yandex_disk_url')])
                if yandex_uploaded > 0:
                    logger.info(f"☁️ Загружено на Яндекс.Диск: {yandex_uploaded}/{len(processed_images)} изображений")
                else:
                    logger.warning(f"⚠️ Ни одно изображение не загружено на Яндекс.Диск")
            
            # Step 4: Extract topics using LLM
            topics = []
            try:
                topics = self.topic_extractor.extract_topics(
                    paper.title, 
                    paper.abstract, 
                    paper.categories
                )
                if topics:
                    logger.debug(f"📝 Extracted topics: {topics}")
            except Exception as e:
                logger.warning(f"Topic extraction failed: {e}")
            
            # Step 5: Check if content is sufficient for storage
            MIN_FULL_ARTICLE_LENGTH = 15000  # Same threshold as HTML processing
            
            if len(full_text) < MIN_FULL_ARTICLE_LENGTH:
                logger.warning(f"⚠️ Content too short for {paper.arxiv_id}: {len(full_text)} chars (min: {MIN_FULL_ARTICLE_LENGTH})")
                # Record processing status but don't store in main tables
                self._record_processing_status(
                    paper.arxiv_id, 
                    'content_too_short', 
                    html_size=len(full_text),
                    error_message=f"Content only {len(full_text)} chars, likely abstract only"
                )
                return False
            
            # Step 5: Store raw data in PostgreSQL (SOURCE OF TRUTH)
            logger.info(f"🐘 Storing raw data in PostgreSQL for {paper.arxiv_id}...")
            
            # Prepare paper data for PostgreSQL
            paper_data = {
                'arxiv_id': paper.arxiv_id,
                'title': paper.title,
                'abstract': paper.abstract,
                'authors': paper.authors,
                'categories': paper.categories,
                'published_date': paper.published_date,
                'updated_date': paper.updated_date,
                'pdf_url': paper.pdf_url,
                'abs_url': paper.abs_url,
                'html_url': content_sources.get('html_url', ''),
                'source_type': content_source,
                'full_text': full_text,
                'topics': topics,
                'qdrant_collection': config.QDRANT_COLLECTION_NAME
            }
            
            # Prepare image data for PostgreSQL
            postgres_images = []
            logger.info(f"📸 Preparing {len(extracted_images)} images for PostgreSQL storage")
            for img in extracted_images:
                # Get image data from storage if available
                image_data = None
                if img.get('hash') and self.image_manager:
                    try:
                        # Retrieve stored image data by hash
                        image_data = self.image_manager.storage.retrieve_image(
                            img['hash'], 
                            img.get('type', 'other')
                        )
                    except Exception as e:
                        logger.warning(f"Failed to retrieve image data for hash {img.get('hash')}: {e}")
                
                # If no stored data but we have raw data from extraction
                if not image_data and img.get('data'):
                    image_data = img.get('data')
                
                # Если есть image_data из process_image
                if not image_data and img.get('image_data'):
                    image_data = img.get('image_data')
                
                if image_data:
                    logger.debug(f"  ✅ Image {img.get('hash', 'unknown')[:8]}... has data ({len(image_data)} bytes)")
                else:
                    logger.debug(f"  ℹ️ Image {img.get('hash', 'unknown')[:8]}... stored by URL only (no binary data)")
                
                # Добавляем информацию о Яндекс.Диск
                yandex_url = img.get('yandex_disk_url', '')
                yandex_path = img.get('yandex_disk_path', '')
                upload_status = 'uploaded' if yandex_url else img.get('upload_status', 'pending')
                
                if yandex_url:
                    logger.debug(f"  ☁️ Image has Yandex.Disk URL: {yandex_url[:50]}...")
                
                postgres_images.append({
                    'image_hash': img.get('hash', ''),
                    'original_url': img.get('url', ''),
                    'local_path': img.get('local_path', img.get('path', '')),
                    'image_data': image_data,  # Binary image data
                    'caption': img.get('caption', ''),
                    'alt_text': img.get('alt_text', ''),
                    'width': img.get('width', 0),
                    'height': img.get('height', 0),
                    'image_type': img.get('type', 'figure'),
                    'section_title': img.get('section', ''),
                    'page_number': img.get('page_number'),
                    'quality_score': img.get('quality_score', 0.0),
                    'mime_type': img.get('format', 'image/png'),
                    'text_position': img.get('text_position'),  # Added position tracking
                    'position_in_doc': img.get('position_in_doc', img.get('text_position')),  # Copy text_position to position_in_doc if not set
                    'paragraph_number': img.get('paragraph_number'),  # Added paragraph tracking
                    'context_before': img.get('context_before'),  # Added context tracking
                    'context_after': img.get('context_after'),  # Added context tracking
                    'yandex_disk_url': yandex_url,  # Яндекс.Диск публичная ссылка
                    'yandex_disk_path': yandex_path,  # Путь на Яндекс.Диск
                    'upload_status': upload_status  # Статус загрузки
                })
            
            # Store in PostgreSQL and get paper_id
            try:
                paper_id = self.postgres_manager.store_raw_paper(paper_data, postgres_images)
                logger.info(f"✅ Stored raw paper in PostgreSQL with ID: {paper_id}")
            except Exception as e:
                logger.error(f"Failed to store paper in PostgreSQL: {e}")
                return False
            
            # Step 5: Prepare for vector storage (chunking and embedding)
            text_for_processing = f"{paper.title}\n\n{paper.abstract}\n\n{full_text}"
            
            # Convert categories to human-readable
            human_categories = self._convert_to_human_categories(paper.categories)
            
            # Intelligent chunking with overlap - increased size for better context
            chunks = self._chunk_text(text_for_processing, chunk_size=2500, overlap=400)
            logger.info(f"📄 Created {len(chunks)} chunks for {paper.arxiv_id}")
            
            # Map images to chunks based on text position
            # IMPORTANT: No offset needed! Image positions from EnhancedHTMLProcessor are already
            # relative to the FULL document text that was chunked (text_for_processing)
            # Adding offset would double-count the title/abstract position
            chunk_image_map = self._map_images_to_chunks(extracted_images, chunks, text_for_processing, position_offset=0)
            
            # DEBUG: Log detailed mapping info
            total_images_mapped = sum(len(imgs) for imgs in chunk_image_map.values())
            logger.info(f"🗺️ Mapped {len(extracted_images)} images to chunks: {len(chunk_image_map)} chunks have images, {total_images_mapped} total mappings")
            
            # DEBUG: Check why images might not be mapped
            if extracted_images and not chunk_image_map:
                logger.warning(f"⚠️ No chunks have images despite {len(extracted_images)} extracted!")
                # Check text positions
                positions = [img.get('text_position', -1) for img in extracted_images[:5]]
                logger.warning(f"   First 5 image positions: {positions}")
                # Check text length
                logger.warning(f"   Full text length: {len(text_for_processing)} chars")
                logger.warning(f"   Number of chunks: {len(chunks)}")
            
            if chunk_image_map:
                # Show first few mappings
                for chunk_idx in sorted(chunk_image_map.keys())[:3]:
                    img_indices = chunk_image_map[chunk_idx]
                    positions = [extracted_images[i].get('text_position', 0) for i in img_indices if i < len(extracted_images)]
                    logger.debug(f"  Chunk {chunk_idx}: {len(img_indices)} images at positions {positions}")
            
            # Contextual enrichment of chunks
            paper_metadata = {
                'title': paper.title,
                'abstract': paper.abstract,  # CRITICAL: Add abstract for enrichment!
                'authors': paper.authors,
                'arxiv_id': paper.arxiv_id,
                'categories': paper.categories,
                'topics': topics
            }
            
            # Step 5: CONTEXTUALIZATION - Enrich chunks with contextual information
            enriched_results = []
            # Extract just the texts for enrichment
            chunk_texts = [chunk[0] for chunk in chunks]  # chunk is (text, start, end)
            try:
                enriched_results = self.contextual_embedder.enrich_chunks_batch(chunk_texts, paper_metadata)
                logger.debug(f"🔍 Enriched {len(enriched_results)} chunks with context")
            except Exception as e:
                logger.warning(f"Contextual enrichment failed: {e}, using original chunks")
                # Create fallback enriched results
                enriched_results = [{'enriched_text': text, 'section_context_added': False} for text in chunk_texts]
            
            # Step 6: Combined processing - Store chunks in PostgreSQL and generate embeddings in ONE loop
            chunk_ids = []
            successful_chunks = 0
            vectors_batch = []  # Batch for Qdrant upsert
            texts_for_embedding = []  # Collect texts for batch embedding
            texts_metadata = []  # Keep track of metadata for each text
            
            for chunk_index, ((chunk_text, char_start, char_end), enriched_result) in enumerate(zip(chunks, enriched_results)):
                try:
                    # Extract enriched text and metadata from result
                    enriched_text = enriched_result.get('enriched_text', chunk_text) if isinstance(enriched_result, dict) else str(enriched_result)
                    enrichment_metadata = {
                        'section_context_added': enriched_result.get('section_context_added', False) if isinstance(enriched_result, dict) else False,
                        'has_section_path': enriched_result.get('has_section_path', False) if isinstance(enriched_result, dict) else False,
                        'section_path': enriched_result.get('section_path', []) if isinstance(enriched_result, dict) else [],
                        'content_description': enriched_result.get('content_description', '') if isinstance(enriched_result, dict) else '',
                        'llm_analyzed': enriched_result.get('llm_analyzed', False) if isinstance(enriched_result, dict) else False
                    }
                    
                    # Store chunk in PostgreSQL
                    chunk_data = {
                        'paper_id': paper_id,
                        'chunk_index': chunk_index,
                        'chunk_text': chunk_text,  # Now using chunk_text from tuple
                        'enriched_text': enriched_text,
                        'enrichment_metadata': enrichment_metadata,
                        'section_title': enrichment_metadata.get('section_path', [''])[0] if enrichment_metadata.get('section_path') else '',
                        'section_path': enrichment_metadata.get('section_path', []),
                        'total_chunks': len(chunks),
                        'char_start': char_start,  # CRITICAL: Add position info!
                        'char_end': char_end        # CRITICAL: Add position info!
                    }
                    
                    chunk_id = None
                    try:
                        chunk_id = self.postgres_manager.store_chunk(chunk_data)
                        chunk_ids.append(chunk_id)
                        logger.debug(f"✅ Stored chunk {chunk_index} with enriched_text in PostgreSQL")
                        
                        # Update images with chunk_id if this chunk has images
                        # Pass char_start and char_end for accurate position-based update
                        if chunk_index in chunk_image_map:
                            self.postgres_manager.update_image_chunk_id(
                                paper_id=paper_id,
                                image_indices=chunk_image_map[chunk_index],
                                chunk_id=chunk_id,
                                char_start=char_start,
                                char_end=char_end
                            )
                            logger.debug(f"  📎 Linked {len(chunk_image_map[chunk_index])} images to chunk {chunk_index}")
                    except Exception as e:
                        logger.warning(f"Failed to store chunk {chunk_index} in PostgreSQL: {e}")
                        chunk_ids.append(None)
                    
                    # Generate embeddings using BGE-M3 from enriched text
                    embeddings = self.generate_embeddings(enriched_text, embedding_type="all")
                    
                    if not embeddings or not embeddings.get('dense'):
                        logger.error(f"Failed to generate embeddings for chunk {chunk_index}")
                        continue
                    
                    # Prepare vectors for Qdrant storage
                    dense_vector = embeddings['dense']
                    sparse_vector = embeddings.get('sparse', {'indices': [], 'values': []})
                    
                    # Get image positions for this chunk
                    image_positions = []
                    if chunk_index in chunk_image_map:
                        for img_idx in chunk_image_map[chunk_index]:
                            if img_idx < len(extracted_images):
                                img = extracted_images[img_idx]
                                text_pos = img.get('text_position', 0)
                                if text_pos > 0:  # Only add valid positions
                                    # Add complete image object with all metadata
                                    image_positions.append({
                                        'hash': img.get('hash', ''),
                                        'position': text_pos,
                                        'caption': img.get('caption', ''),
                                        'url': img.get('yandex_disk_url', ''),
                                        'type': img.get('type', 'other')
                                    })
                        if image_positions:
                            logger.info(f"  ✅ Chunk {chunk_index} has {len(image_positions)} images at positions: {image_positions}")
                    else:
                        # DEBUG: Log why chunk has no images
                        if chunk_index == 0:
                            logger.debug(f"  Chunk {chunk_index} has no images (chunk_image_map keys: {list(chunk_image_map.keys())[:5]})")
                    
                    # DEBUG: Log image_positions for every chunk with images to track the issue
                    if image_positions:
                        logger.debug(f"🔍 DEBUG: chunk_index={chunk_index}, image_positions={image_positions} will be added to vector_data")
                    
                    # Extract enrichment metadata for Qdrant
                    qdrant_enrichment_metadata = {
                        'enriched_text': enriched_result.get('enriched_text', '') if isinstance(enriched_result, dict) else '',
                        'has_enriched_text': True,
                        'section_context_added': enrichment_metadata['section_context_added'],
                        'has_section_path': enrichment_metadata['has_section_path'],
                        'section_path': enrichment_metadata['section_path'],
                        'llm_analyzed': enrichment_metadata['llm_analyzed'],
                        'content_description': enrichment_metadata['content_description'],
                        'expansion_ratio': enriched_result.get('expansion_ratio', 1.0) if isinstance(enriched_result, dict) else 1.0,
                        'sparse_uses_enriched_text': True
                    }
                    
                    # Prepare data for batch upsert
                    vector_data = {
                        'arxiv_id': paper.arxiv_id,
                        'title': paper.title,
                        'abstract': paper.abstract,
                        'authors': paper.authors,
                        'categories': paper.categories,
                        'pdf_url': paper.pdf_url,
                        'abs_url': paper.abs_url,
                        'published_date': paper.published_date,
                        'dense_vector': dense_vector,
                        'sparse_vector': sparse_vector,
                        'chunk_text': chunk_text,  # Using chunk_text from tuple
                        'chunk_index': chunk_index,
                        'full_text': full_text,
                        'human_categories': human_categories,
                        'topics': topics,
                        'total_chunks': len(chunks),
                        'content_source': content_source,
                        'extracted_images': len(extracted_images),
                        'image_positions': image_positions,  # Add image positions for this chunk
                        'processing_timestamp': datetime.now().isoformat(),
                        'embeddings_type': 'bge_m3',
                        'postgres_paper_id': str(paper_id),
                        'postgres_chunk_id': str(chunk_id) if chunk_id else None,
                        **qdrant_enrichment_metadata
                    }
                    
                    vectors_batch.append(vector_data)
                    
                    # Batch upsert every 20 chunks or at the end
                    if len(vectors_batch) >= 20 or chunk_index == len(chunks) - 1:
                        # DEBUG: Check image_positions before sending
                        chunks_with_images_in_batch = sum(1 for item in vectors_batch if item.get('image_positions'))
                        if chunks_with_images_in_batch > 0:
                            logger.debug(f"🔍 Batch has {chunks_with_images_in_batch} chunks with image_positions")
                            for item in vectors_batch:
                                if item.get('image_positions'):
                                    logger.debug(f"  - Chunk {item['chunk_index']}: {len(item['image_positions'])} positions")
                        
                        for batch_item in vectors_batch:
                            success = self.qdrant_manager.upsert_paper(**batch_item)
                            if success:
                                successful_chunks += 1
                                # Update sync status in PostgreSQL
                                batch_chunk_index = batch_item['chunk_index']
                                if batch_chunk_index < len(chunk_ids) and chunk_ids[batch_chunk_index]:
                                    self.postgres_manager.update_chunk_sync_status(
                                        chunk_ids[batch_chunk_index], 
                                        qdrant_point_id=f"{paper.arxiv_id}_{batch_chunk_index}"
                                    )
                                # DEBUG: Verify what was sent
                                if batch_item.get('image_positions'):
                                    logger.debug(f"✅ Sent chunk {batch_chunk_index} with {len(batch_item['image_positions'])} image positions to Qdrant")
                            else:
                                logger.error(f"❌ Failed to store chunk {batch_item['chunk_index']} of {paper.arxiv_id}")
                        
                        batch_size_sent = len(vectors_batch)
                        vectors_batch = []  # Clear batch
                        logger.info(f"📦 Sent batch of {batch_size_sent} vectors to Qdrant")
                        
                except Exception as e:
                    logger.error(f"Error processing chunk {chunk_index} of {paper.arxiv_id}: {e}")
                    continue
            
            # Process remaining vectors in batch after loop ends
            if vectors_batch:
                logger.info(f"📦 Processing final batch of {len(vectors_batch)} vectors")
                for batch_item in vectors_batch:
                    success = self.qdrant_manager.upsert_paper(**batch_item)
                    if success:
                        successful_chunks += 1
                        # Update sync status in PostgreSQL
                        batch_chunk_index = batch_item['chunk_index']
                        if batch_chunk_index < len(chunk_ids) and chunk_ids[batch_chunk_index]:
                            self.postgres_manager.update_chunk_sync_status(
                                chunk_ids[batch_chunk_index], 
                                qdrant_point_id=f"{paper.arxiv_id}_{batch_chunk_index}"
                            )
                    else:
                        logger.error(f"❌ Failed to store chunk {batch_item['chunk_index']} of {paper.arxiv_id}")
                vectors_batch = []  # Clear batch
            
            # Step 7: Update sync status in PostgreSQL
            if successful_chunks > 0:
                try:
                    self.postgres_manager.update_sync_status(
                        paper_id=paper_id,
                        sync_status='synced',
                        chunks_synced=successful_chunks
                    )
                    logger.info(f"✅ Sync status updated in PostgreSQL")
                except Exception as e:
                    logger.warning(f"Failed to update sync status: {e}")
            
            # Update statistics
            processing_time = time.time() - start_time
            self.stats['total_processed'] += 1
            
            # Determine success
            paper_success = successful_chunks > 0
            
            if paper_success:
                self.stats['successful_processed'] += 1
                logger.info(f"✅ Successfully processed {paper.arxiv_id} "
                          f"({successful_chunks}/{len(chunks)} chunks, {processing_time:.1f}s)")
                logger.info(f"   PostgreSQL ID: {paper_id}")
                logger.info(f"   Flow: ArXiv → PostgreSQL → Qdrant ✓")
                
                # Update processing status to 'completed' in raw_papers table
                try:
                    with self.postgres_manager.get_connection() as conn:
                        with conn.cursor() as cur:
                            cur.execute(
                                """UPDATE raw_papers 
                                   SET processing_status = 'completed', 
                                       processed_at = NOW()
                                   WHERE id = %s""",
                                (paper_id,)
                            )
                            conn.commit()
                    logger.debug(f"✅ Updated processing status to 'completed' for paper {paper.arxiv_id}")
                except Exception as e:
                    logger.error(f"Failed to update processing status: {e}")
                
                # Record successful processing status
                self._record_processing_status(
                    paper.arxiv_id, 
                    'processed', 
                    html_size=len(full_text),
                    error_message=None
                )
                
                # Quality monitoring (if enabled)
                logger.info(f"📊 Checking if monitoring enabled: {self.monitoring is not None}")
                if self.monitoring:
                    try:
                        logger.info(f"📊 BEFORE record_processing_success for {paper.arxiv_id}")
                        self.monitoring.record_processing_success(
                            arxiv_id=paper.arxiv_id,
                            processing_time=processing_time,
                            chunks_created=successful_chunks,
                            content_source=content_source,
                            images_extracted=len(extracted_images)
                        )
                        logger.info(f"📊 AFTER record_processing_success for {paper.arxiv_id}")
                    except Exception as e:
                        logger.warning(f"Monitoring record failed: {e}")
            else:
                self.stats['failed_processed'] += 1
                logger.error(f"❌ Failed to process any chunks for {paper.arxiv_id}")
            
            return paper_success
            
        except Exception as e:
            self.stats['failed_processed'] += 1
            logger.error(f"Critical error processing paper {paper.arxiv_id}: {e}")
            return False
    
    def _convert_to_human_categories(self, categories: List[str]) -> List[str]:
        """Convert arXiv categories to human-readable names"""
        category_mapping = {
            'cs.LG': 'Машинное обучение',
            'stat.ML': 'Статистическое машинное обучение',
            'cs.AI': 'Искусственный интеллект',
            'cs.DB': 'Базы данных',
            'cs.DC': 'Распределённые вычисления',
            'cs.DS': 'Структуры данных и алгоритмы',
            'cs.IR': 'Информационный поиск',
            'cs.CL': 'Обработка естественного языка',
            'cs.CV': 'Компьютерное зрение',
            'cs.NE': 'Нейронные сети',
            'cs.RO': 'Робототехника',
            'cs.SE': 'Разработка ПО'
        }
        
        human_categories = []
        for cat in categories:
            # Handle subcategories like cs.LG.ML
            base_cat = cat.split('.')[0] + '.' + cat.split('.')[1] if '.' in cat else cat
            if base_cat in category_mapping:
                human_categories.append(category_mapping[base_cat])
            else:
                # Keep original if no mapping
                human_categories.append(cat)
                
        return human_categories
    
    def _map_images_to_chunks(self, extracted_images: List[Dict], chunks: List[tuple[str, int, int]], full_text: str, position_offset: int = 0) -> Dict[int, List[int]]:
        """
        Map images to their corresponding text chunks based on text position
        
        Args:
            extracted_images: List of extracted images with text_position
            chunks: List of tuples (chunk_text, char_start, char_end)
            full_text: Full document text (text_for_processing)
            position_offset: Offset to add to image positions (for title/abstract prepending)
            
        Returns:
            Dictionary mapping chunk_index to list of image indices
        """
        chunk_image_map = {}  # chunk_index -> list of image indices
        
        # Now we have exact positions from chunks!
        # Map images to chunks based on their text_position
        for img_idx, img in enumerate(extracted_images):
            # Use text_position directly - it's already relative to the text that was chunked
            text_pos = img.get('text_position', 0)
            
            # Find which chunk this image belongs to
            for chunk_idx, (chunk_text, start, end) in enumerate(chunks):
                if start <= text_pos <= end:
                    if chunk_idx not in chunk_image_map:
                        chunk_image_map[chunk_idx] = []
                    chunk_image_map[chunk_idx].append(img_idx)
                    logger.debug(f"  Image {img_idx} (pos {text_pos}) -> Chunk {chunk_idx} (bounds {start}-{end})")
                    break
        
        logger.debug(f"Image mapping: {len(extracted_images)} images mapped to {len(chunk_image_map)} chunks")
        return chunk_image_map

    def _chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 100) -> List[tuple[str, int, int]]:
        """
        Split large text into overlapping chunks WITH position tracking
        
        Args:
            text: Text to chunk
            chunk_size: Size of each chunk
            overlap: Overlap between chunks
            
        Returns:
            List of tuples (chunk_text, char_start, char_end)
        """
        if len(text) <= chunk_size:
            return [(text, 0, len(text))]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk = text[start:end]
            chunks.append((chunk, start, end))
            
            if end >= len(text):
                break
                
            start = end - overlap
        
        return chunks
    
    def _extract_main_text(self, content: str) -> str:
        """Extract only main article text without metadata and navigation"""
        import re
        
        # Remove RDF/metadata blocks
        clean = re.sub(r'<rdf:RDF.*?</rdf:RDF>', '', content, flags=re.DOTALL)
        clean = re.sub(r'rdf:RDF.*?</rdf:RDF>', '', clean, flags=re.DOTALL)
        
        # Remove HTML tags
        clean = re.sub(r'<[^>]+>', '', clean)
        
        # Remove navigation and metadata patterns
        clean = re.sub(r'xmlns:[^=]+="[^"]*"', '', clean)
        clean = re.sub(r'trackback:ping="[^"]*"', '', clean)
        clean = re.sub(r'dc:\w+="[^"]*"', '', clean)
        clean = re.sub(r'arXiv:\d+\.\d+v?\d*', '', clean)
        
        # Remove category/navigation text
        clean = re.sub(r'Computer Science > [^#\n]+', '', clean)
        clean = re.sub(r'\[Submitted on[^\]]+\]', '', clean)
        
        # Remove multiple spaces and normalize
        clean = re.sub(r'\s+', ' ', clean)
        clean = re.sub(r'\n{3,}', '\n\n', clean)
        
        return clean.strip()
    
    def _record_processing_status(self, arxiv_id: str, status: str, html_size: int = None, 
                                 pdf_size: int = None, error_message: str = None):
        """Record processing status to avoid reprocessing and track issues"""
        try:
            with self.postgres_manager.get_connection() as conn:
                with conn.cursor() as cur:
                    # Check if record already exists
                    cur.execute(
                        "SELECT attempt_count FROM processing_status WHERE arxiv_id = %s",
                        (arxiv_id,)
                    )
                    existing = cur.fetchone()
                    
                    if existing:
                        # Update existing record
                        attempt_count = existing[0] + 1
                        cur.execute(
                            """UPDATE processing_status 
                               SET status = %s, html_size = %s, pdf_size = %s, 
                                   error_message = %s, attempt_count = %s, 
                                   last_attempted_at = NOW(), updated_at = NOW()
                               WHERE arxiv_id = %s""",
                            (status, html_size, pdf_size, error_message, attempt_count, arxiv_id)
                        )
                    else:
                        # Insert new record
                        cur.execute(
                            """INSERT INTO processing_status 
                               (arxiv_id, status, html_size, pdf_size, error_message, attempt_count)
                               VALUES (%s, %s, %s, %s, %s, %s)""",
                            (arxiv_id, status, html_size, pdf_size, error_message, 1)
                        )
                    
                    logger.debug(f"📝 Recorded processing status: {arxiv_id} -> {status}")
            
        except Exception as e:
            logger.warning(f"Failed to record processing status for {arxiv_id}: {e}")
    
    def _extract_content_from_multiple_sources(self, paper: ArxivPaper) -> Dict[str, Any]:
        """
        Extract content from multiple sources with priority:
        1. Enhanced HTML sources (ar5iv, arxiv_html, arxiv_vanity)
        2. Firecrawl PDF processing
        3. Local PDF processing
        4. Abstract only (fallback)
        
        Args:
            paper: ArxivPaper object
            
        Returns:
            Dict with extracted content and metadata
        """
        result = {'text': '', 'source': 'none', 'success': False, 'html_url': None}
        
        # Step 1: Try enhanced HTML processing first
        if self.html_processor:
            try:
                html_sources = self.html_processor.check_all_html_sources(paper.arxiv_id)
                
                # Find best available HTML source
                for source_name, source_info in html_sources.items():
                    if source_info.get('available', False):
                        logger.info(f"🌐 Attempting HTML extraction from {source_name} for {paper.arxiv_id}")
                        
                        html_result = self.html_processor.extract_content_from_source(
                            arxiv_id=paper.arxiv_id,
                            source_name=source_name,
                            extract_images=True
                        )
                        
                        if html_result.get('success') and html_result.get('content'):
                            content = html_result['content']
                            
                            # Check if HTML contains full article (not just abstract)
                            clean_text = self._extract_main_text(content)
                            MIN_FULL_ARTICLE_LENGTH = 15000  # Minimum for full article
                            
                            if len(clean_text) >= MIN_FULL_ARTICLE_LENGTH:
                                logger.info(f"✅ Full HTML article found: {len(clean_text)} chars of clean text")
                                result['text'] = content  # Use original content
                                result['source'] = f"html_{source_name}"
                                result['success'] = True
                                result['html_url'] = source_info.get('url')
                                return result
                            else:
                                logger.warning(f"⚠️ HTML content too short ({len(clean_text)} chars), likely abstract only - will try PDF")
                                # Continue to PDF processing
                            
            except Exception as e:
                logger.warning(f"Enhanced HTML processing failed for {paper.arxiv_id}: {e}")
        
        # Step 2: Try Firecrawl PDF processing
        if self.use_firecrawl:
            try:
                logger.info(f"🔥 Attempting Firecrawl processing for {paper.arxiv_id}")
                firecrawl_result = self.pdf_processor.smart_scrape(
                    pdf_url=paper.pdf_url,
                    arxiv_id=paper.arxiv_id
                )
                
                if firecrawl_result and firecrawl_result.get('markdown'):
                    result['text'] = firecrawl_result['markdown']
                    result['source'] = firecrawl_result.get('source', 'firecrawl')
                    result['success'] = True
                    return result
                    
            except Exception as e:
                logger.warning(f"Firecrawl processing failed for {paper.arxiv_id}: {e}")
        
        # Step 3: Try local PDF processing
        try:
            logger.info(f"📄 Attempting local PDF processing for {paper.arxiv_id}")
            pdf_result = self.pdf_processor.process_paper(
                paper.pdf_url, 
                paper.arxiv_id, 
                paper.categories
            )
            
            if pdf_result.get('success') and pdf_result.get('text_content'):
                result['text'] = pdf_result['text_content']
                result['source'] = 'pdf_local'
                result['success'] = True
                return result
                
        except Exception as e:
            logger.warning(f"Local PDF processing failed for {paper.arxiv_id}: {e}")
        
        # Step 4: Fallback to abstract only
        logger.warning(f"⚠️ All content extraction methods failed for {paper.arxiv_id}, using abstract only")
        result['text'] = paper.abstract
        result['source'] = 'abstract_only'
        result['success'] = True
        
        return result
    
    def _ensure_pdf_downloaded(self, paper: ArxivPaper) -> Optional[Path]:
        """Download PDF if not exists and return path"""
        pdf_path = self._get_pdf_path(paper)
        
        if pdf_path and pdf_path.exists():
            return pdf_path
        
        # Download PDF
        try:
            import requests
            logger.info(f"📥 Downloading PDF for {paper.arxiv_id}")
            
            pdf_dir = config.PDF_DOWNLOAD_DIR
            pdf_dir.mkdir(exist_ok=True, parents=True)
            
            pdf_path = pdf_dir / f"{paper.arxiv_id}.pdf"
            
            response = requests.get(paper.pdf_url, timeout=30)
            response.raise_for_status()
            
            with open(pdf_path, 'wb') as f:
                f.write(response.content)
            
            logger.info(f"✅ PDF downloaded: {pdf_path}")
            return pdf_path
            
        except Exception as e:
            logger.error(f"Failed to download PDF: {e}")
            return None
    
    def _get_pdf_path(self, paper: ArxivPaper) -> Optional[Path]:
        """Get local PDF path if it exists"""
        try:
            # Try different possible PDF locations
            pdf_paths = [
                config.PDF_DOWNLOAD_DIR / f"{paper.arxiv_id}.pdf",
                config.PDF_DOWNLOAD_DIR / f"{paper.arxiv_id}v1.pdf",
                config.BASE_DIR / "old_pdfs" / paper.arxiv_id,
                config.BASE_DIR / "downloads" / "ai_core" / f"{paper.arxiv_id}.pdf",
                config.BASE_DIR / "downloads" / "machine_learning" / f"{paper.arxiv_id}.pdf",
                config.BASE_DIR / "downloads" / "computer_vision" / f"{paper.arxiv_id}.pdf",
                config.BASE_DIR / "downloads" / "nlp" / f"{paper.arxiv_id}.pdf",
            ]
            
            for pdf_path in pdf_paths:
                if pdf_path.exists():
                    return pdf_path
                    
            return None
            
        except Exception as e:
            logger.warning(f"Error locating PDF for {paper.arxiv_id}: {e}")
            return None
    
    def collect_papers_unified(self,
                             test_mode: bool = False,
                             days: Optional[int] = None,
                             from_date: Optional[str] = None,
                             to_date: Optional[str] = None,
                             categories: Optional[List[str]] = None,
                             keywords: Optional[str] = None,
                             resume: bool = False,
                             use_pipeline: bool = True,
                             batch_processing: bool = True,
                             max_papers: Optional[int] = None,
                             start_index: int = 0) -> Dict[str, Any]:
        """
        Unified paper collection using integrated pipeline
        
        Args:
            test_mode: If True, limit to 100 papers
            days: Collect papers from last N days
            from_date: Start date (YYYY-MM-DD)
            to_date: End date (YYYY-MM-DD)
            categories: Specific categories to search
            resume: Resume from last checkpoint
            use_pipeline: Use pipeline manager for orchestration
            batch_processing: Use batch processor for high throughput
            
        Returns:
            Collection results with comprehensive metrics
        """
        start_time = datetime.now()
        logger.info(f"🚀 Starting unified paper collection at {start_time}")
        
        # Initialize results with enhanced metrics
        results = {
            'start_time': start_time.isoformat(),
            'total_found': 0,
            'processed': 0,
            'new_papers': 0,
            'existing_papers': 0,
            'failed_papers': 0,
            'skipped_papers': 0,
            'errors': [],
            'test_mode': test_mode,
            'pipeline_used': use_pipeline,
            'batch_processing': batch_processing,
            'content_sources': {},
            'images_extracted': 0,
            'processing_time_breakdown': {},
            'quality_metrics': {}
        }
        
        try:
            # Step 1: Fetch papers based on parameters
            logger.info("📚 Fetching papers from ArXiv...")
            fetch_start = time.time()
            
            papers = self._fetch_papers(days, from_date, to_date, categories, keywords, max_papers, start_index)
            results['total_found'] = len(papers)
            
            if not papers:
                logger.warning("No papers found matching criteria")
                return results
            
            results['processing_time_breakdown']['fetch_time'] = time.time() - fetch_start
            logger.info(f"✅ Found {len(papers)} papers from ArXiv API (requested: {max_papers})")
            
            # Log if we got fewer papers than requested
            if len(papers) < max_papers:
                logger.info(f"ℹ️ ArXiv returned {len(papers)} papers (less than requested {max_papers})")
                logger.info(f"   This is normal if there aren't enough papers matching the criteria")
            
            # Step 2: Filter existing papers if resuming
            if resume:
                logger.info("🔄 Checking for existing papers...")
                filter_start = time.time()
                
                original_count = len(papers)
                papers = self._filter_existing_papers(papers)
                results['skipped_papers'] = original_count - len(papers)
                
                results['processing_time_breakdown']['filter_time'] = time.time() - filter_start
                logger.info(f"Filtered out {results['skipped_papers']} existing papers")
            
            # Limit for test mode
            if test_mode:
                papers = papers[:100]
                logger.info(f"🧪 Test mode: limited to {len(papers)} papers")
            
            # Step 3: Choose processing method
            if use_pipeline and self.pipeline_manager and batch_processing and self.batch_processor:
                # Use advanced pipeline with batch processing
                results.update(self._process_papers_with_pipeline_batch(papers))
                
            elif use_pipeline and self.pipeline_manager:
                # Use pipeline manager without batch processing
                results.update(self._process_papers_with_pipeline(papers))
                
            else:
                # Fallback to legacy processing
                logger.info("📊 Using legacy processing method")
                results.update(self._process_papers_legacy(papers))
            
            # Step 4: Finalize results
            end_time = datetime.now()
            duration = end_time - start_time
            results['end_time'] = end_time.isoformat()
            results['duration_seconds'] = duration.total_seconds()
            
            # Enhanced statistics
            if results['processed'] > 0:
                results['success_rate'] = results['new_papers'] / results['processed']
                results['processing_rate'] = results['processed'] / (duration.total_seconds() / 60)  # per minute
            
            # Quality monitoring summary
            if self.monitoring:
                try:
                    quality_summary = self.monitoring.get_session_summary()
                    results['quality_metrics'] = quality_summary
                except Exception as e:
                    logger.warning(f"Could not get quality metrics: {e}")
            
            logger.info(f"🏁 Collection completed in {duration}")
            logger.info(f"📊 Results: {results['processed']} processed, {results['new_papers']} new, "
                       f"{results['failed_papers']} failed, {results.get('success_rate', 0):.2%} success rate")
            
            return results
            
        except Exception as e:
            logger.error(f"Critical error during collection: {e}")
            results['errors'].append(str(e))
            return results
    
    def collect_papers(self, 
                      test_mode: bool = False,
                      days: Optional[int] = None,
                      from_date: Optional[str] = None,
                      to_date: Optional[str] = None,
                      categories: Optional[List[str]] = None,
                      keywords: Optional[str] = None,
                      resume: bool = False,
                      use_pipeline: bool = False,
                      batch_processing: bool = False,
                      max_papers: Optional[int] = None,
                      start_index: int = 0) -> Dict[str, Any]:
        """
        Main collection method - coordinates the entire pipeline
        
        Args:
            test_mode: If True, limit to 100 papers
            days: Collect papers from last N days
            from_date: Start date (YYYY-MM-DD)
            to_date: End date (YYYY-MM-DD)
            categories: Specific categories to search
            resume: Resume from last checkpoint
            
        Returns:
            Collection results dictionary
        """
        start_time = datetime.now()
        logger.info(f"Starting paper collection at {start_time}")
        
        # Initialize results
        results = {
            'start_time': start_time.isoformat(),
            'total_found': 0,
            'processed': 0,
            'new_papers': 0,
            'existing_papers': 0,
            'failed_papers': 0,
            'skipped_papers': 0,
            'errors': [],
            'test_mode': test_mode
        }
        
        try:
            # Resume from checkpoint if requested
            processed_ids = set()
            if resume:
                processed_ids = self.resume_from_checkpoint()
                logger.info(f"Resuming: found {len(processed_ids)} already processed papers")
            
            # Fetch papers based on parameters
            papers = self._fetch_papers(days, from_date, to_date, categories, keywords, max_papers, start_index)
            results['total_found'] = len(papers)
            
            if not papers:
                logger.warning("No papers found matching criteria")
                return results
            
            # Filter out already processed papers
            if processed_ids:
                papers = [p for p in papers if p.arxiv_id not in processed_ids]
                results['skipped_papers'] = results['total_found'] - len(papers)
                logger.info(f"Filtered out {results['skipped_papers']} already processed papers")
            
            # Limit for test mode
            if test_mode:
                papers = papers[:100]
                logger.info(f"Test mode: limiting to {len(papers)} papers")
            
            logger.info(f"Processing {len(papers)} papers...")
            
            # Choose processing method based on flags
            if not batch_processing and not use_pipeline:
                # Sequential processing without threading or progress bars
                logger.info("📊 Processing papers with sequential method (no threading)")
                self._process_papers_sequential(papers, results)
            else:
                # Normal processing with progress tracking
                self._process_papers_with_progress(papers, results)
            
            # Final statistics
            end_time = datetime.now()
            duration = end_time - start_time
            results['end_time'] = end_time.isoformat()
            results['duration_seconds'] = duration.total_seconds()
            
            # Add Firecrawl statistics if using Firecrawl
            if self.use_firecrawl and hasattr(self.pdf_processor, 'get_usage_stats'):
                results['firecrawl_stats'] = self.pdf_processor.get_usage_stats()
                results['firecrawl_stats'].update(self.pdf_processor.stats)
            
            logger.info(f"Collection completed in {duration}")
            logger.info(f"Results: {results['processed']} processed, {results['new_papers']} new, "
                       f"{results['failed_papers']} failed")
            
            return results
            
        except Exception as e:
            logger.error(f"Error during collection: {e}")
            results['errors'].append(str(e))
            return results
    
    def _fetch_papers(self, 
                     days: Optional[int] = None,
                     from_date: Optional[str] = None,
                     to_date: Optional[str] = None,
                     categories: Optional[List[str]] = None,
                     keywords: Optional[str] = None,
                     max_papers: Optional[int] = None,
                     start_index: int = 0) -> List[ArxivPaper]:
        """Fetch papers based on date/category/keyword criteria"""
        
        # Determine date range if needed
        start_dt = None
        end_dt = None
        
        if days:
            # Limit to maximum range
            if days > config.MAX_DAYS_RANGE:
                logger.warning(f"Requested {days} days exceeds maximum of {config.MAX_DAYS_RANGE}. Using {config.MAX_DAYS_RANGE} days.")
                days = config.MAX_DAYS_RANGE
            end_dt = datetime.now()
            start_dt = end_dt - timedelta(days=days)
            logger.info(f"Fetching papers from last {days} days" + (f" (max {max_papers})" if max_papers else ""))
        
        elif from_date and to_date:
            # Convert string dates to datetime
            start_dt = datetime.strptime(from_date, "%Y-%m-%d")
            end_dt = datetime.strptime(to_date, "%Y-%m-%d")
            
            # Check date range doesn't exceed maximum
            date_diff = (end_dt - start_dt).days
            if date_diff > config.MAX_DAYS_RANGE:
                logger.warning(f"Date range of {date_diff} days exceeds maximum of {config.MAX_DAYS_RANGE} days")
                # Adjust start date to fit within range
                start_dt = end_dt - timedelta(days=config.MAX_DAYS_RANGE)
                logger.info(f"Adjusted to: {start_dt.date()} to {end_dt.date()}")
            else:
                logger.info(f"Fetching papers from {from_date} to {to_date}")
        
        # Handle keyword search
        if keywords:
            logger.info(f"🔍 Searching for papers with keywords: '{keywords}'")
            if categories:
                logger.info(f"   Limiting to categories: {categories}")
            if start_dt and end_dt:
                logger.info(f"   Date range: {start_dt.date()} to {end_dt.date()}")
            
            # Use search_papers with keywords
            return self.arxiv_client.search_papers(
                query=keywords,
                categories=categories,
                start_date=start_dt,
                end_date=end_dt,
                max_results=max_papers,
                start=start_index,  # Add pagination offset
                sort_by='relevance' if not (start_dt or end_dt) else 'submittedDate'
            )
        
        # Handle date-based fetching
        elif start_dt and end_dt:
            papers = self.arxiv_client.get_papers_by_date_range(start_dt, end_dt, max_results=max_papers)
            return papers
        
        # Handle category-only search
        elif categories:
            logger.info(f"Fetching papers from categories: {categories}")
            # Use None for max_results to get ALL available papers
            return self.arxiv_client.search_papers(categories=categories, max_results=None)
        
        else:
            # Default: last year (365 days)
            default_days = config.DEFAULT_DAYS_RANGE
            logger.info(f"Using default: papers from last {default_days} days (1 year)")
            return self.arxiv_client.get_recent_papers(days=default_days)
    
    def _process_papers_with_progress(self, papers: List[ArxivPaper], results: Dict[str, Any]):
        """Process papers with progress tracking and checkpointing"""
        
        total_papers = len(papers)
        
        # Create progress bar
        with tqdm(total=total_papers, desc="Processing papers", unit="paper") as pbar:
            
            for i, paper in enumerate(papers):
                try:
                    # Check if paper already exists in Qdrant
                    if self.qdrant_manager.paper_exists(paper.arxiv_id):
                        results['existing_papers'] += 1
                        pbar.set_postfix(status="exists", paper_id=paper.arxiv_id)
                    else:
                        # Process new paper
                        success = self.process_paper(paper)
                        if success:
                            results['new_papers'] += 1
                            pbar.set_postfix(status="✅", paper_id=paper.arxiv_id)
                        else:
                            results['failed_papers'] += 1
                            pbar.set_postfix(status="❌", paper_id=paper.arxiv_id)
                    
                    results['processed'] += 1
                    pbar.update(1)
                    
                    # Save checkpoint every N papers
                    if (i + 1) % self.checkpoint_interval == 0:
                        self.save_progress(papers[:i+1], results)
                        logger.info(f"Checkpoint saved at paper {i+1}/{total_papers}")
                    
                except Exception as e:
                    error_msg = f"Error processing paper {paper.arxiv_id}: {e}"
                    logger.error(error_msg)
                    results['errors'].append(error_msg)
                    results['failed_papers'] += 1
                    pbar.set_postfix(status="ERROR", paper_id=paper.arxiv_id)
                    pbar.update(1)
        
        # Final checkpoint
        self.save_progress(papers, results)
    
    def _process_papers_sequential(self, papers: List[ArxivPaper], results: Dict[str, Any]):
        """Process papers sequentially without threading or progress bars"""
        total_papers = len(papers)
        
        for i, paper in enumerate(papers):
            logger.info(f"Processing paper {i+1}/{total_papers}: {paper.arxiv_id}")
            try:
                # Check if paper already exists
                if self.qdrant_manager.paper_exists(paper.arxiv_id):
                    results['existing_papers'] += 1
                    logger.info(f"⏭️ Paper {paper.arxiv_id} already exists")
                else:
                    # Process new paper
                    success = self.process_paper(paper)
                    if success:
                        results['new_papers'] += 1
                        logger.info(f"✅ Successfully processed {paper.arxiv_id}")
                    else:
                        results['failed_papers'] += 1
                        logger.warning(f"❌ Failed to process {paper.arxiv_id}")
                
                results['processed'] += 1
                
                # Save checkpoint every 10 papers
                if (i + 1) % 10 == 0:
                    self.save_progress(papers[:i+1], results)
                    logger.info(f"📝 Checkpoint saved after {i+1} papers")
                    
            except Exception as e:
                logger.error(f"Error processing {paper.arxiv_id}: {e}")
                results['failed_papers'] += 1
                results['errors'].append(f"{paper.arxiv_id}: {str(e)}")
                results['processed'] += 1
        
        # Final checkpoint
        self.save_progress(papers, results)
        logger.info("✅ Sequential processing completed")
    
    def _filter_existing_papers(self, papers: List) -> List:
        """Filter out papers that already exist in the database"""
        try:
            filtered_papers = []
            for paper in papers:
                if not self.qdrant_manager.paper_exists(paper.arxiv_id):
                    filtered_papers.append(paper)
            return filtered_papers
        except Exception as e:
            logger.error(f"Error filtering existing papers: {e}")
            return papers
    
    def _process_papers_with_pipeline_batch(self, papers: List) -> Dict[str, Any]:
        """Process papers using pipeline manager with batch processing"""
        logger.info("🚀 Processing papers with advanced pipeline and batch processing")
        
        processing_start = time.time()
        
        # Convert papers to data format
        paper_data_list = []
        for paper in papers:
            paper_data = {
                'arxiv_id': paper.arxiv_id,
                'title': paper.title,
                'abstract': paper.abstract,
                'authors': paper.authors,
                'categories': paper.categories,
                'pdf_url': paper.pdf_url,
                'abs_url': paper.abs_url,
                'published_date': paper.published_date
            }
            paper_data_list.append(paper_data)
        
        # Create batches
        batches = self.batch_processor.create_batches_from_papers(paper_data_list)
        logger.info(f"📦 Created {len(batches)} batches for processing")
        
        # Process batches
        def progress_callback(progress):
            logger.info(f"Progress: {progress['current_batch']}/{progress['total_batches']} batches, "
                       f"{progress['papers_processed']} papers processed")
        
        try:
            batch_metrics = self.batch_processor.process_batches(batches, progress_callback)
            
            # Convert batch metrics to results format
            results = {
                'processed': batch_metrics.papers_processed,
                'new_papers': batch_metrics.papers_successful,
                'failed_papers': batch_metrics.papers_failed,
                'processing_time_breakdown': {
                    'batch_processing_time': batch_metrics.total_processing_time,
                    'average_batch_time': batch_metrics.average_batch_time,
                    'throughput': batch_metrics.throughput_papers_per_minute
                },
                'batch_metrics': {
                    'total_batches': batch_metrics.total_batches,
                    'completed_batches': batch_metrics.completed_batches,
                    'failed_batches': batch_metrics.failed_batches,
                    'processing_strategy': 'pipeline_batch'
                }
            }
            
            return results
            
        except Exception as e:
            logger.error(f"Batch processing failed: {e}")
            return {
                'processed': 0,
                'new_papers': 0,
                'failed_papers': len(papers),
                'errors': [str(e)]
            }
    
    def _process_papers_with_pipeline(self, papers: List) -> Dict[str, Any]:
        """Process papers using pipeline manager without batch processing"""
        logger.info("🎯 Processing papers with pipeline manager")
        
        processing_start = time.time()
        
        try:
            # Start pipeline
            if not self.pipeline_manager.start_pipeline(recover_from_checkpoint=True):
                raise RuntimeError("Failed to start pipeline")
            
            # Add papers to pipeline
            task_ids = []
            for paper in papers:
                paper_data = {
                    'arxiv_id': paper.arxiv_id,
                    'title': paper.title,
                    'abstract': paper.abstract,
                    'authors': paper.authors,
                    'categories': paper.categories,
                    'pdf_url': paper.pdf_url,
                    'abs_url': paper.abs_url,
                    'published_date': paper.published_date
                }
                
                try:
                    task_id = self.pipeline_manager.add_task(
                        arxiv_id=paper.arxiv_id,
                        paper_data=paper_data,
                        priority=0
                    )
                    task_ids.append(task_id)
                except Exception as e:
                    logger.error(f"Failed to add task for {paper.arxiv_id}: {e}")
            
            logger.info(f"Added {len(task_ids)} tasks to pipeline")
            
            # Wait for completion with progress updates
            completed = False
            last_update = time.time()
            
            while not completed:
                status = self.pipeline_manager.get_status()
                
                # Log progress every 30 seconds
                if time.time() - last_update > 30:
                    logger.info(f"Pipeline progress: {status['completed_tasks']}/{status['total_tasks']} "
                              f"({status['throughput_per_minute']:.1f} papers/min)")
                    last_update = time.time()
                
                # Check if finished
                if (status['completed_tasks'] + status['failed_tasks'] >= status['total_tasks'] 
                    and status['queue_size'] == 0 and status['in_progress_tasks'] == 0):
                    completed = True
                else:
                    time.sleep(1.0)  # Reduced from 5.0 to 1.0 for faster status checks
            
            # Get final status
            final_status = self.pipeline_manager.get_status()
            
            results = {
                'processed': final_status['completed_tasks'] + final_status['failed_tasks'],
                'new_papers': final_status['completed_tasks'],
                'failed_papers': final_status['failed_tasks'],
                'processing_time_breakdown': {
                    'pipeline_processing_time': time.time() - processing_start,
                    'throughput': final_status['throughput_per_minute']
                },
                'pipeline_metrics': final_status['metrics']
            }
            
            return results
            
        except Exception as e:
            logger.error(f"Pipeline processing failed: {e}")
            return {
                'processed': 0,
                'new_papers': 0,
                'failed_papers': len(papers),
                'errors': [str(e)]
            }
        
        finally:
            # Stop pipeline
            try:
                self.pipeline_manager.stop_pipeline()
            except Exception as e:
                logger.error(f"Error stopping pipeline: {e}")
    
    def _process_papers_legacy(self, papers: List) -> Dict[str, Any]:
        """Process papers using legacy method for compatibility"""
        logger.info("📊 Processing papers with legacy method")
        
        processed = 0
        new_papers = 0
        failed_papers = 0
        existing_papers = 0
        
        # Process papers without tqdm to avoid threading deadlock
        print(f"\n🚀 Processing {len(papers)} papers...")
        logger.info(f"🚀 Starting loop for {len(papers)} papers")
        logger.info(f"📋 Papers list type: {type(papers)}, length: {len(papers)}")
        
        # Log all paper IDs before processing
        for idx, p in enumerate(papers):
            logger.info(f"📋 Paper [{idx}]: {p.arxiv_id} - type: {type(p)}")
        
        logger.info("🔄 Starting FOR loop...")
        for i, paper in enumerate(papers):
            logger.info(f"🔄 ⭐ FOR LOOP HEAD: i={i}, entering iteration body")
            logger.info(f"🔄 FOR loop getting paper at index {i}")
            logger.info(f"🔄 LOOP ITERATION {i+1}/{len(papers)} - Paper: {paper.arxiv_id}")
            try:
                # Check if paper already exists
                logger.info(f"📍 BEFORE paper_exists() call for {paper.arxiv_id}")
                exists = self.qdrant_manager.paper_exists(paper.arxiv_id)
                logger.info(f"📍 AFTER paper_exists() call for {paper.arxiv_id} - Result: {exists}")
                
                if exists:
                    existing_papers += 1
                    print(f"[{i+1}/{len(papers)}] Paper {paper.arxiv_id} - Already exists ⏩")
                    logger.info(f"⏩ Paper {paper.arxiv_id} already exists")
                else:
                    # Process new paper
                    print(f"[{i+1}/{len(papers)}] Processing {paper.arxiv_id}...")
                    logger.info(f"📍 BEFORE process_paper() call for {paper.arxiv_id}")
                    success = self.process_paper(paper)
                    logger.info(f"📍 AFTER process_paper() call for {paper.arxiv_id} - Success: {success}")
                    
                    if success:
                        new_papers += 1
                        print(f"[{i+1}/{len(papers)}] Paper {paper.arxiv_id} - Success ✅")
                    else:
                        failed_papers += 1
                        print(f"[{i+1}/{len(papers)}] Paper {paper.arxiv_id} - Failed ❌")
                
                processed += 1
                logger.info(f"✅ Finished processing iteration {i+1}/{len(papers)}")
                logger.info(f"🔄 About to continue to next iteration (current i={i}, next will be {i+1})")
                logger.info(f"🔄 ⭐ LOOP TAIL: exiting iteration {i}, returning to loop head")
                
            except Exception as e:
                logger.error(f"Error processing paper {paper.arxiv_id}: {e}")
                failed_papers += 1
                print(f"[{i+1}/{len(papers)}] Paper {paper.arxiv_id} - ERROR: {str(e)[:100]}")
                processed += 1
        
        logger.info(f"🏁 FOR loop completed. Processed {processed} papers")
        
        return {
            'processed': processed,
            'new_papers': new_papers,
            'failed_papers': failed_papers,
            'existing_papers': existing_papers
        }
    
    def save_progress(self, processed_papers: List[ArxivPaper], results: Dict[str, Any]):
        """Save progress to checkpoint file"""
        try:
            checkpoint_data = {
                'timestamp': datetime.now().isoformat(),
                'processed_papers': [paper.arxiv_id for paper in processed_papers],
                'results': results
            }
            
            with open(self.progress_file, 'w') as f:
                json.dump(checkpoint_data, f, indent=2)
                
            logger.debug(f"Progress saved: {len(processed_papers)} papers processed")
            
        except Exception as e:
            logger.error(f"Error saving progress: {e}")
    
    def resume_from_checkpoint(self) -> set:
        """Resume from last checkpoint"""
        try:
            if not self.progress_file.exists():
                logger.info("No checkpoint file found")
                return set()
            
            with open(self.progress_file, 'r') as f:
                checkpoint_data = json.load(f)
            
            processed_ids = set(checkpoint_data.get('processed_papers', []))
            timestamp = checkpoint_data.get('timestamp', 'unknown')
            
            logger.info(f"Loaded checkpoint from {timestamp}: {len(processed_ids)} papers")
            return processed_ids
            
        except Exception as e:
            logger.error(f"Error loading checkpoint: {e}")
            return set()
    
    def search_papers(self, 
                     query: str, 
                     limit: int = 10, 
                     enable_reranking: bool = None,
                     search_strategy: str = "auto",
                     timeout: float = 30.0) -> List[Dict[str, Any]]:
        """
        Advanced search using integrated hybrid search and reranking
        
        Args:
            query: Search query
            limit: Maximum number of results to return
            enable_reranking: Override reranking setting (None=auto, True/False=force)
            search_strategy: Search strategy ('auto', 'hybrid', 'dense', 'semantic', 'advanced')
            
        Returns:
            List of matching papers with quality metrics and reranking
        """
        logger.info(f"🔍 Searching papers: '{query}' (strategy: {search_strategy})")
        
        if not query or not query.strip():
            logger.warning("Empty or invalid search query provided")
            return []
        
        search_start_time = time.time()
        
        # Use ThreadPoolExecutor for timeout instead of signal
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
        
        def _do_search():
            try:
                # Use advanced hybrid search if available
                if self.hybrid_search and search_strategy in ["auto", "hybrid", "advanced"]:
                    logger.info("🚀 Using advanced hybrid search pipeline")
                    
                    # Configure search based on strategy
                    search_config = self.hybrid_search.config
                    if search_strategy == "advanced":
                        # Use all available techniques for best results
                        search_config.diversity_factor = 0.7  # Enable MMR diversity
                        search_config.use_reranking = True  # Enable reranking
                        search_config.dense_weight = 0.7
                        search_config.sparse_weight = 0.3
                    
                    # Perform advanced search
                    search_results, search_metrics = self.hybrid_search.search(
                        query=query,
                        limit=limit * 3 if enable_reranking != False else limit
                    )
                    
                    # Convert to legacy format for compatibility
                    results = []
                    for result in search_results:
                        result_dict = {
                            'arxiv_id': result.arxiv_id,
                            'title': result.title,
                            'abstract': result.abstract,
                            'authors': result.authors,
                            'categories': result.categories,
                            'score': result.final_score,
                            'chunk_text': result.chunk_text,
                            'chunk_index': result.chunk_index,
                            'search_strategy': search_strategy,
                            'search_time': search_metrics.total_time
                        }
                        
                        # Add reranking score if available
                        if hasattr(result, 'rerank_score'):
                            result_dict['rerank_score'] = result.rerank_score
                            result_dict['original_score'] = result.original_score
                        
                        results.append(result_dict)
                    
                    # Apply additional reranking if requested and not already done
                    if enable_reranking and self.reranker and not any('rerank_score' in r for r in results):
                        logger.info(f"🎯 Applying additional reranking to {len(results)} results")
                        try:
                            results = self.reranker.rerank_results(
                                query=query,
                                documents=results,
                                top_k=limit,
                                score_field='chunk_text'
                            )
                            logger.info("✅ Additional reranking completed")
                        except Exception as e:
                            logger.warning(f"Additional reranking failed: {e}")
                    
                    # Quality monitoring
                    if self.monitoring:
                        try:
                            self.monitoring.monitor_search(
                                search_instance=self.hybrid_search,
                                query=query,
                                results=search_results,
                                metrics=search_metrics
                            )
                        except Exception as e:
                            logger.warning(f"Search monitoring failed: {e}")
                    
                else:
                    # Fallback to legacy search method
                    logger.info("📊 Using legacy search method")
                    results = self._legacy_search(query, limit, enable_reranking)
                
                search_time = time.time() - search_start_time
                logger.info(f"🏁 Search completed: {len(results)} results in {search_time:.2f}s")
                
                return results[:limit]  # Ensure we don't exceed the requested limit
            except Exception as e:
                logger.error(f"Search error in _do_search: {e}")
                return []
        
        # Execute search with timeout
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_do_search)
                results = future.result(timeout=timeout)
                return results
        except FuturesTimeoutError:
            logger.error(f"Search timed out after {timeout}s")
            return []
        except Exception as e:
            logger.error(f"Search error: {e}")
            return []
    
    def _legacy_search(self, query: str, limit: int, enable_reranking: bool = None) -> List[Dict[str, Any]]:
        """Legacy search method for backward compatibility"""
        try:
            # Determine if reranking should be used
            use_reranking = self.reranking_enabled if enable_reranking is None else enable_reranking
            use_reranking = use_reranking and self.reranker is not None
            
            # Generate embeddings for query
            dense_vector = self.generate_embeddings(query.strip(), embedding_type="dense")
            if not dense_vector:
                logger.error("Failed to generate query embeddings")
                return []
            
            # Determine candidate limit for initial search
            candidate_limit = limit * 5 if use_reranking else limit
            candidate_limit = min(candidate_limit, 50)
            
            # Search in Qdrant
            logger.info(f"Performing legacy search for {candidate_limit} candidates")
            results = self.qdrant_manager.search_similar(
                dense_vector=dense_vector,
                limit=candidate_limit
            )
            
            logger.info(f"Legacy search found {len(results)} candidates")
            
            # Apply reranking if enabled
            if use_reranking and results and len(results) > 1:
                logger.info(f"Reranking {len(results)} candidates")
                try:
                    results = self.reranker.rerank_results(
                        query=query,
                        documents=results,
                        top_k=limit,
                        score_field='chunk_text'
                    )
                    logger.info("✅ Legacy reranking completed")
                except Exception as e:
                    logger.error(f"Legacy reranking failed: {e}")
                    results = results[:limit]
            else:
                results = results[:limit]
            
            return results
            
        except Exception as e:
            logger.error(f"Legacy search error: {e}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """Get comprehensive collection statistics"""
        try:
            stats = self.qdrant_manager.get_collection_stats()
            
            # Add file system stats
            stats['download_dir_files'] = len(list(config.PDF_DOWNLOAD_DIR.glob("*.pdf")))
            stats['log_file_size_mb'] = round(config.LOG_FILE.stat().st_size / (1024*1024), 2) if config.LOG_FILE.exists() else 0
            
            # Add configuration
            stats['config'] = {
                'categories': config.ARXIV_CATEGORIES,
                'extended_categories': config.ARXIV_EXTENDED_CATEGORIES,
                'embedding_model': 'all-MiniLM-L6-v2',
                'embedding_dimension': self.embedding_dim,
                'checkpoint_interval': self.checkpoint_interval,
                'batch_size': self.batch_size,
                'reranking_enabled': self.reranking_enabled
            }
            
            # Add reranker statistics if available
            if self.reranker:
                stats['reranker'] = self.reranker.get_stats()
            
            # Add checkpoint info
            if self.progress_file.exists():
                with open(self.progress_file, 'r') as f:
                    checkpoint = json.load(f)
                    stats['last_checkpoint'] = checkpoint.get('timestamp')
                    stats['last_processed_count'] = len(checkpoint.get('processed_papers', []))
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {}
    
    def cleanup(self):
        """Clean up resources"""
        try:
            self.qdrant_manager.close()
            
            # Clean up reranker if available
            if self.reranker:
                self.reranker.cleanup()
            
            logger.info("Cleanup completed")
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")


def main():
    """Enhanced CLI interface"""
    parser = argparse.ArgumentParser(description="ArXiv Collector - Advanced Research Paper Collection Pipeline")
    
    # Main actions
    parser.add_argument('--test', action='store_true', help='Test mode: collect 100 papers')
    parser.add_argument('--full', action='store_true', help='Full collection mode')
    parser.add_argument('--days', type=int, help='Collect papers from last N days')
    parser.add_argument('--from-date', type=str, help='Start date (YYYY-MM-DD)')
    parser.add_argument('--to-date', type=str, help='End date (YYYY-MM-DD)')
    parser.add_argument('--categories', nargs='+', help='Specific categories to search')
    parser.add_argument('--keywords', type=str, help='Keywords to search for (e.g., "prompt engineering")')
    parser.add_argument('--resume', action='store_true', help='Resume from last checkpoint')
    parser.add_argument('--max-papers', type=int, help='Maximum number of papers to collect')
    parser.add_argument('--start-index', type=int, default=0, help='Start index for paper collection (for pagination)')
    
    # Pipeline options (Phase 10)
    parser.add_argument('--unified', action='store_true', help='Use unified pipeline (Phase 10 integration)')
    parser.add_argument('--legacy', action='store_true', help='Force legacy processing mode')
    parser.add_argument('--no-pipeline', action='store_true', help='Disable pipeline manager')
    parser.add_argument('--no-batch', action='store_true', help='Disable batch processing')
    parser.add_argument('--mode', choices=['production', 'development', 'test'], 
                       default='production', help='Operating mode')
    
    # Firecrawl options
    parser.add_argument('--use-firecrawl', action='store_true', help='Use Firecrawl for PDF to Markdown conversion')
    parser.add_argument('--no-firecrawl', action='store_true', help='Disable Firecrawl (use local PDF processor)')
    parser.add_argument('--max-pdf-pages', type=int, help='Maximum pages per PDF for Firecrawl (cost control)')
    
    # Utility actions
    parser.add_argument('--search', type=str, help='Search papers with query')
    parser.add_argument('--limit', type=int, default=10, help='Limit search results (default: 10)')
    parser.add_argument('--no-rerank', action='store_true', help='Disable reranking for search')
    parser.add_argument('--search-strategy', choices=['auto', 'hybrid', 'dense', 'semantic', 'advanced'],
                       default='auto', help='Search strategy to use')
    parser.add_argument('--stats', action='store_true', help='Show comprehensive statistics')
    parser.add_argument('--cleanup', action='store_true', help='Clean up old PDF files')
    parser.add_argument('--monitor', action='store_true', help='Show monitoring dashboard info')
    parser.add_argument('--validate-setup', action='store_true', help='Validate system setup and components')
    
    args = parser.parse_args()
    
    # Handle Firecrawl flags
    if args.use_firecrawl:
        os.environ['USE_FIRECRAWL'] = 'true'
        config.USE_FIRECRAWL = True
    elif args.no_firecrawl:
        os.environ['USE_FIRECRAWL'] = 'false'
        config.USE_FIRECRAWL = False
    
    if args.max_pdf_pages:
        os.environ['FIRECRAWL_MAX_PAGES'] = str(args.max_pdf_pages)
        config.FIRECRAWL_MAX_PAGES = args.max_pdf_pages
    
    # Validate configuration
    try:
        config.validate_config()
    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        return 1
    
    # Determine operating mode
    mode = args.mode
    if args.test:
        mode = 'test'
    
    # Initialize collector
    try:
        collector = ArxivCollector(mode=mode)
        logger.info(f"✅ Collector initialized in {mode} mode")
    except Exception as e:
        logger.error(f"Failed to initialize collector: {e}")
        return 1
    
    try:
        # Determine collection method
        use_unified = args.unified or not args.legacy
        use_pipeline = not args.no_pipeline and use_unified
        use_batch = not args.no_batch and use_unified
        
        collection_method = "unified" if use_unified else "legacy"
        logger.info(f"Using {collection_method} collection method "
                   f"(pipeline: {use_pipeline}, batch: {use_batch})")
        
        if args.test:
            print("🧪 Running test collection (100 papers)...")
            if use_unified:
                results = collector.collect_papers_unified(
                    test_mode=True, 
                    resume=args.resume,
                    use_pipeline=use_pipeline,
                    batch_processing=use_batch,
                    start_index=args.start_index
                )
            else:
                results = collector.collect_papers(test_mode=True, resume=args.resume, start_index=args.start_index)
            print_results_enhanced(results)
            
        elif args.full:
            print("📚 Running full collection...")
            if use_unified:
                results = collector.collect_papers_unified(
                    resume=args.resume,
                    use_pipeline=use_pipeline,
                    batch_processing=use_batch,
                    start_index=args.start_index
                )
            else:
                results = collector.collect_papers(resume=args.resume, start_index=args.start_index)
            print_results_enhanced(results)
            
        elif args.days and not args.keywords:  # Only if days specified without keywords
            print(f"📅 Collecting papers from last {args.days} days...")
            if use_unified:
                results = collector.collect_papers_unified(
                    days=args.days, 
                    resume=args.resume,
                    use_pipeline=use_pipeline,
                    batch_processing=use_batch,
                    max_papers=args.max_papers,
                    start_index=args.start_index
                )
            else:
                results = collector.collect_papers(days=args.days, resume=args.resume, max_papers=args.max_papers, start_index=args.start_index)
            print_results_enhanced(results)
            
        elif args.from_date and args.to_date:
            print(f"📅 Collecting papers from {args.from_date} to {args.to_date}...")
            if use_unified:
                results = collector.collect_papers_unified(
                    from_date=args.from_date,
                    to_date=args.to_date,
                    resume=args.resume,
                    use_pipeline=use_pipeline,
                    batch_processing=use_batch,
                    max_papers=args.max_papers,
                    start_index=args.start_index
                )
            else:
                results = collector.collect_papers(
                    from_date=args.from_date,
                    to_date=args.to_date,
                    resume=args.resume,
                    max_papers=args.max_papers
                )
            print_results_enhanced(results)
            
        elif args.keywords:
            print(f"🔍 Collecting papers with keywords: '{args.keywords}'...")
            if args.categories:
                print(f"   Limiting to categories: {args.categories}")
            if args.days:
                print(f"   From last {args.days} days")
            
            if use_unified:
                results = collector.collect_papers_unified(
                    keywords=args.keywords,
                    categories=args.categories,
                    days=args.days,
                    from_date=args.from_date,
                    to_date=args.to_date,
                    resume=args.resume,
                    use_pipeline=use_pipeline,
                    batch_processing=use_batch,
                    max_papers=args.max_papers,
                    start_index=args.start_index
                )
            else:
                print("❌ Keyword search requires --unified mode")
                sys.exit(1)
            print_results_enhanced(results)
            
        elif args.categories:
            print(f"🗂️ Collecting papers from categories: {args.categories}...")
            if use_unified:
                results = collector.collect_papers_unified(
                    categories=args.categories, 
                    resume=args.resume,
                    use_pipeline=use_pipeline,
                    batch_processing=use_batch,
                    start_index=args.start_index
                )
            else:
                results = collector.collect_papers(categories=args.categories, resume=args.resume, start_index=args.start_index)
            print_results_enhanced(results)
            
        elif args.search:
            print(f"🔍 Searching for: '{args.search}' (strategy: {args.search_strategy})")
            enable_reranking = not args.no_rerank
            results = collector.search_papers(
                query=args.search, 
                limit=args.limit, 
                enable_reranking=enable_reranking,
                search_strategy=args.search_strategy
            )
            print_search_results_enhanced(results)
            
        elif args.stats:
            print("📊 Collection Statistics:")
            stats = collector.get_stats()
            print_stats_enhanced(stats)
            
        elif args.monitor:
            print("📈 Monitoring Dashboard Info:")
            print_monitoring_info(collector)
            
        elif args.validate_setup:
            print("🔧 Validating system setup...")
            validate_system_setup(collector)
            
        elif args.cleanup:
            print("🗑️ Cleaning up old PDF files...")
            removed = collector.pdf_processor.cleanup_old_files(days=30)
            print(f"Removed {removed} old files")
            
        else:
            print("📖 ArXiv Collector - Phase 10 Unified Pipeline")
            print("\nAvailable commands:")
            print("  --test          : Test collection (100 papers)")
            print("  --full          : Full collection")  
            print("  --unified       : Use unified pipeline (default)")
            print("  --legacy        : Use legacy processing")
            print("  --search 'query': Search papers")
            print("  --stats         : Show statistics")
            print("  --validate-setup: Validate system setup")
            print("\nFor full help: python main.py --help")
            
    except KeyboardInterrupt:
        print("\n⏹️ Operation cancelled by user")
        
    except Exception as e:
        logger.error(f"Application error: {e}")
        return 1
        
    finally:
        collector.cleanup()
    
    return 0


def print_results(results: Dict[str, Any]):
    """Print collection results in a nice format"""
    print(f"\n📊 Collection Results:")
    print(f"  Total found: {results['total_found']}")
    print(f"  Processed: {results['processed']}")
    print(f"  New papers: {results['new_papers']}")
    print(f"  Existing papers: {results['existing_papers']}")
    print(f"  Failed papers: {results['failed_papers']}")
    print(f"  Skipped papers: {results['skipped_papers']}")
    
    if 'duration_seconds' in results:
        duration = results['duration_seconds']
        print(f"  Duration: {duration:.1f}s ({duration/60:.1f}min)")
    
    # Add Firecrawl statistics if available
    if 'firecrawl_stats' in results:
        stats = results['firecrawl_stats']
        print(f"\n🔥 Firecrawl Statistics:")
        print(f"  PDF processed: {stats.get('pdf_processed', 0)}")
        print(f"  HTML processed: {stats.get('html_processed', 0)}")
        print(f"  Abstract only: {stats.get('abstract_only', 0)}")
        if 'estimated_cost_usd' in stats:
            print(f"  Estimated cost: ${stats['estimated_cost_usd']:.4f}")
    
    if results['errors']:
        print(f"  Errors: {len(results['errors'])}")
        for error in results['errors'][:3]:  # Show first 3 errors
            print(f"    - {error}")
        if len(results['errors']) > 3:
            print(f"    ... and {len(results['errors']) - 3} more")

def print_results_enhanced(results: Dict[str, Any]):
    """Print enhanced collection results with Phase 10 metrics"""
    print(f"\n📊 Enhanced Collection Results:")
    print(f"  Total found: {results.get('total_found', 0)}")
    print(f"  Processed: {results.get('processed', 0)}")
    print(f"  New papers: {results.get('new_papers', 0)}")
    print(f"  Existing papers: {results.get('existing_papers', 0)}")
    print(f"  Failed papers: {results.get('failed_papers', 0)}")
    print(f"  Skipped papers: {results.get('skipped_papers', 0)}")
    
    # Success rate and processing rate
    if 'success_rate' in results:
        print(f"  Success rate: {results['success_rate']:.1%}")
    if 'processing_rate' in results:
        print(f"  Processing rate: {results['processing_rate']:.1f} papers/min")
    
    if 'duration_seconds' in results:
        duration = results['duration_seconds']
        print(f"  Duration: {duration:.1f}s ({duration/60:.1f}min)")
    
    # Phase 10 enhancements
    if results.get('pipeline_used'):
        print(f"\n🚀 Pipeline Information:")
        print(f"  Mode: {'Unified' if results.get('pipeline_used') else 'Legacy'}")
        print(f"  Batch processing: {'Yes' if results.get('batch_processing') else 'No'}")
        
        if 'batch_metrics' in results:
            bm = results['batch_metrics']
            print(f"  Batches: {bm.get('completed_batches', 0)}/{bm.get('total_batches', 0)} completed")
    
    # Processing time breakdown
    if 'processing_time_breakdown' in results:
        print(f"\n⏱️ Processing Time Breakdown:")
        ptb = results['processing_time_breakdown']
        for key, value in ptb.items():
            if isinstance(value, (int, float)):
                print(f"  {key.replace('_', ' ').title()}: {value:.1f}s")
    
    # Content sources statistics
    if 'content_sources' in results and results['content_sources']:
        print(f"\n🌐 Content Sources:")
        for source, count in results['content_sources'].items():
            print(f"  {source}: {count}")
    
    # Images extracted
    if results.get('images_extracted', 0) > 0:
        print(f"\n🖼️ Images extracted: {results['images_extracted']}")
    
    # Quality metrics
    if 'quality_metrics' in results and results['quality_metrics']:
        print(f"\n📈 Quality Metrics:")
        qm = results['quality_metrics']
        for key, value in qm.items():
            if isinstance(value, (int, float)):
                if 0 <= value <= 1:
                    print(f"  {key.replace('_', ' ').title()}: {value:.2%}")
                else:
                    print(f"  {key.replace('_', ' ').title()}: {value:.2f}")
    
    # Legacy results for compatibility
    print_results(results)



def print_search_results(results: List[Dict[str, Any]]):
    """Print search results with reranking information"""
    if results:
        print(f"\n📖 Found {len(results)} papers:")
        for i, paper in enumerate(results, 1):
            print(f"{i}. {paper['title']}")
            authors = paper.get('authors', [])
            if authors:
                author_str = ', '.join(authors[:3])
                if len(authors) > 3:
                    author_str += '...'
                print(f"   Authors: {author_str}")
            
            # Show both scores if reranking was used
            if 'rerank_score' in paper:
                print(f"   Rerank Score: {paper.get('rerank_score', 0):.3f}")
                print(f"   Original Score: {paper.get('original_score', 0):.3f}")
            else:
                print(f"   Score: {paper.get('score', 0):.3f}")
            
            print(f"   ArXiv: {paper.get('arxiv_id', 'N/A')}")
            
            # Show chunk info if available
            if paper.get('is_chunked') and paper.get('chunk_index') is not None:
                print(f"   Chunk: {paper['chunk_index'] + 1}")
            
            print()
    else:
        print("No papers found")


def print_stats(stats: Dict[str, Any]):
    """Print statistics in a nice format"""
    for key, value in stats.items():
        if isinstance(value, dict):
            print(f"{key}:")
            for sub_key, sub_value in value.items():
                print(f"  {sub_key}: {sub_value}")
        else:
            print(f"{key}: {value}")

def print_search_results_enhanced(results: List[Dict[str, Any]]):
    """Print enhanced search results with Phase 10 features"""
    if results:
        print(f"\n🔍 Search Results ({len(results)} papers):")
        for i, paper in enumerate(results, 1):
            print(f"\n{i}. {paper.get('title', 'N/A')}")
            
            authors = paper.get('authors', [])
            if authors:
                author_str = ', '.join(authors[:3])
                if len(authors) > 3:
                    author_str += '...'
                print(f"   👥 Authors: {author_str}")
            
            # Show enhanced scoring information
            if 'rerank_score' in paper:
                print(f"   🎯 Rerank Score: {paper.get('rerank_score', 0):.3f}")
                print(f"   📊 Original Score: {paper.get('original_score', 0):.3f}")
            else:
                print(f"   📊 Score: {paper.get('score', 0):.3f}")
            
            # Search strategy used
            if 'search_strategy' in paper:
                print(f"   🔧 Strategy: {paper['search_strategy']}")
            
            # Search time if available
            if 'search_time' in paper:
                print(f"   ⏱️ Search Time: {paper['search_time']:.2f}s")
            
            print(f"   🔗 ArXiv: {paper.get('arxiv_id', 'N/A')}")
            
            # Show chunk info if available
            if paper.get('chunk_index') is not None:
                print(f"   📄 Chunk: {paper['chunk_index'] + 1}")
    else:
        print("\n🔍 No papers found matching your search")

def print_stats_enhanced(stats: Dict[str, Any]):
    """Print enhanced statistics with Phase 10 metrics"""
    print("\n📈 System Statistics:")
    
    # Basic collection stats
    if 'points_count' in stats:
        print(f"  📚 Papers in database: {stats['points_count']:,}")
    if 'vectors_count' in stats:
        print(f"  🔢 Vector chunks: {stats['vectors_count']:,}")
    
    # Pipeline performance
    if 'config' in stats:
        config_info = stats['config']
        print(f"\n🚀 Pipeline Configuration:")
        print(f"  📏 Embedding dimension: {config_info.get('embedding_dimension', 'N/A')}")
        print(f"  🎯 Reranking: {'Enabled' if config_info.get('reranking_enabled') else 'Disabled'}")
        print(f"  📦 Batch size: {config_info.get('batch_size', 'N/A')}")
        print(f"  ⚙️ Checkpoint interval: {config_info.get('checkpoint_interval', 'N/A')}")
    
    # Reranker statistics
    if 'reranker' in stats:
        reranker_stats = stats['reranker']
        print(f"\n🎯 Reranker Statistics:")
        for key, value in reranker_stats.items():
            if isinstance(value, (int, float)):
                print(f"  {key.replace('_', ' ').title()}: {value}")
    
    # File system stats
    if 'download_dir_files' in stats:
        print(f"\n💾 File System:")
        print(f"  📁 Downloaded PDFs: {stats['download_dir_files']}")
        if 'log_file_size_mb' in stats:
            print(f"  📋 Log file size: {stats['log_file_size_mb']} MB")
    
    # Legacy stats display
    print_stats(stats)

def print_monitoring_info(collector):
    """Print monitoring dashboard information"""
    try:
        if collector.monitoring:
            print("✅ Monitoring system is enabled")
            status = collector.monitoring.get_status()
            print(f"  📊 Total searches monitored: {status.get('total_searches', 0)}")
            print(f"  🎯 Reranking operations: {status.get('total_reranks', 0)}")
        else:
            print("⚠️ Monitoring system is disabled")
            
        if collector.hybrid_search:
            print("✅ Advanced hybrid search available")
        else:
            print("⚠️ Advanced hybrid search not available")
            
        if collector.image_manager:
            print("✅ Image management system enabled")
        else:
            print("⚠️ Image management system not available")
            
    except Exception as e:
        print(f"❌ Error getting monitoring info: {e}")

def validate_system_setup(collector):
    """Validate and display system setup information"""
    print("\n🔧 System Setup Validation:")
    
    # Core components
    components = [
        ("ArXiv Client", collector.arxiv_client, True),
        ("Qdrant Manager", collector.qdrant_manager, True),
        ("BGE-M3 Embedder", collector.bge_m3_embedder, True),
        ("Topic Extractor", collector.topic_extractor, True),
        ("Contextual Embedder", collector.contextual_embedder, True),
        ("HTML Processor", collector.html_processor, False),
        ("Hybrid Search", collector.hybrid_search, False),
        ("Reranker", collector.reranker, False),
        ("Image Manager", collector.image_manager, False),
        ("Pipeline Manager", collector.pipeline_manager, False),
        ("Batch Processor", collector.batch_processor, False),
        ("Monitoring", collector.monitoring, False)
    ]
    
    print("\n📦 Component Status:")
    for name, component, required in components:
        if component is not None:
            status = "✅"
            info = "Available"
        elif required:
            status = "❌"
            info = "MISSING (Required)"
        else:
            status = "⚠️"
            info = "Not available (Optional)"
        
        print(f"  {status} {name}: {info}")
    
    # Configuration validation
    print("\n⚙️ Configuration:")
    try:
        config.validate_config()
        print("  ✅ Configuration is valid")
    except Exception as e:
        print(f"  ❌ Configuration error: {e}")
    
    # API Keys status
    print("\n🔑 API Keys:")
    api_keys = [
        ("Qdrant API Key", bool(config.QDRANT_API_KEY)),
        ("Gemini API Key", bool(config.GEMINI_API_KEY)),
        ("Firecrawl API Key", bool(config.FIRECRAWL_API_KEY) if config.USE_FIRECRAWL else None)
    ]
    
    for key_name, status in api_keys:
        if status is True:
            print(f"  ✅ {key_name}: Configured")
        elif status is False:
            print(f"  ❌ {key_name}: Missing")
        else:
            print(f"  ⚠️ {key_name}: Not needed")
    
    print(f"\n🎯 System Mode: {collector.mode}")
    print(f"📏 Embedding Dimension: {collector.embedding_dim}")
    print(f"🔄 Processing Mode: {'Pipeline' if collector.pipeline_manager else 'Direct'}")
    
    print("\n✅ System validation completed")


if __name__ == "__main__":
    exit(main())