"""
Image Management System for ArXiv Collector (PostgreSQL version)
Handles image storage, retrieval, deduplication, and metadata management
COMPLETELY REMOVED SQLite dependency - uses PostgreSQL only
"""

import os
import hashlib
import json
import logging
from typing import Dict, List, Optional, Any, Tuple, Set
from pathlib import Path
from datetime import datetime
import shutil
from PIL import Image, ImageOps
import requests
from urllib.parse import urljoin, urlparse
import mimetypes
from io import BytesIO
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import config
from postgres_manager import PostgresManager
from pdf_image_extractor import PDFImageExtractor
from enhanced_html_processor import EnhancedHTMLProcessor
from yandex_disk_storage import YandexDiskStorage

# Set up logging
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL))
logger = logging.getLogger(__name__)


class ImageStorage:
    """Handles physical image storage and retrieval with Yandex.Disk backup"""
    
    def __init__(self, base_path: Optional[Path] = None):
        """
        Initialize image storage
        
        Args:
            base_path: Base directory for image storage
        """
        self.base_path = base_path or config.BASE_DIR / "images"
        self.base_path.mkdir(exist_ok=True, parents=True)
        
        # Create subdirectories for organization
        self.subdirs = {
            'figures': self.base_path / "figures",
            'tables': self.base_path / "tables", 
            'equations': self.base_path / "equations",
            'diagrams': self.base_path / "diagrams",
            'plots': self.base_path / "plots",
            'other': self.base_path / "other"
        }
        
        for subdir in self.subdirs.values():
            subdir.mkdir(exist_ok=True, parents=True)
        
        # Initialize Yandex.Disk storage if enabled
        self.yandex_storage = None
        logger.info(f"🔍 YANDEX_DISK_ENABLED = {config.YANDEX_DISK_ENABLED}")
        logger.info(f"🔍 YANDEX_DISK_TOKEN exists = {bool(config.YANDEX_DISK_TOKEN)}")
        if config.YANDEX_DISK_ENABLED and config.YANDEX_DISK_TOKEN:
            try:
                self.yandex_storage = YandexDiskStorage(
                    access_token=config.YANDEX_DISK_TOKEN,
                    base_folder=config.YANDEX_DISK_FOLDER
                )
                logger.info("✅ Yandex.Disk storage enabled for image backup")
                logger.info(f"✅ Using folder: {config.YANDEX_DISK_FOLDER}")
            except Exception as e:
                logger.error(f"Failed to initialize Yandex.Disk storage: {e}")
                self.yandex_storage = None
        else:
            logger.warning(f"⚠️ Yandex.Disk NOT initialized: ENABLED={config.YANDEX_DISK_ENABLED}, TOKEN={bool(config.YANDEX_DISK_TOKEN)}")
    
    def get_storage_path(self, image_hash: str, image_type: str = 'other') -> Path:
        """
        Get storage path for image based on hash and type
        
        Args:
            image_hash: MD5/SHA256 hash of image content
            image_type: Type of image (figure, table, equation, etc.)
            
        Returns:
            Path where image should be stored
        """
        subdir = self.subdirs.get(image_type, self.subdirs['other'])
        
        # Use first two characters of hash for subdirectory organization
        hash_prefix = image_hash[:2]
        hash_dir = subdir / hash_prefix
        hash_dir.mkdir(exist_ok=True, parents=True)
        
        return hash_dir / f"{image_hash}.png"
    
    def store_image(self, image_data: bytes, image_hash: str, 
                   image_type: str = 'other', 
                   convert_to_png: bool = True,
                   arxiv_id: str = None) -> Optional[Path]:
        """
        Store image data to filesystem
        
        Args:
            image_data: Raw image bytes
            image_hash: Hash of the image content
            image_type: Type/category of image
            convert_to_png: Whether to convert to PNG format
            
        Returns:
            Path to stored image or None if failed
        """
        try:
            storage_path = self.get_storage_path(image_hash, image_type)
            
            # Check if already exists locally
            if storage_path.exists():
                logger.debug(f"Image already exists at {storage_path}")
                # Still need to check Yandex.Disk upload
                yandex_info = None
                if self.yandex_storage:
                    logger.info(f"🔄 Checking Yandex.Disk upload for existing image {image_hash}.png")
                    try:
                        remote_name = f"{image_hash}.png"
                        # Try to upload (it will overwrite if exists)
                        yandex_info = self.yandex_storage.upload_image_data(
                            image_data=image_data,
                            remote_name=remote_name,
                            category=image_type,
                            make_public=config.YANDEX_DISK_PUBLIC,
                            arxiv_id=arxiv_id
                        )
                        if yandex_info:
                            logger.info(f"☁️ Ensured image is on Yandex.Disk: {remote_name}")
                    except Exception as e:
                        logger.error(f"Failed to ensure Yandex.Disk upload: {e}")
                return storage_path, yandex_info
            
            if convert_to_png:
                # Convert to PNG for consistency
                try:
                    image = Image.open(BytesIO(image_data))
                    # Optimize image
                    image = ImageOps.exif_transpose(image)  # Fix orientation
                    
                    # Convert RGBA to RGB if needed for better compatibility
                    if image.mode in ('RGBA', 'LA'):
                        background = Image.new('RGB', image.size, (255, 255, 255))
                        background.paste(image, mask=image.split()[-1])
                        image = background
                    
                    # Save as PNG
                    image.save(storage_path, 'PNG', optimize=True)
                    logger.debug(f"Converted and stored image at {storage_path}")
                    
                except Exception as e:
                    logger.warning(f"Failed to convert image, storing raw: {e}")
                    # Fall back to raw storage
                    with open(storage_path, 'wb') as f:
                        f.write(image_data)
            else:
                # Store raw image data
                with open(storage_path, 'wb') as f:
                    f.write(image_data)
            
            # Upload to Yandex.Disk if enabled
            yandex_info = None
            if self.yandex_storage:
                logger.info(f"🚀 Starting Yandex.Disk upload for {image_hash}.png")
                try:
                    remote_name = f"{image_hash}.png"
                    logger.info(f"📤 Calling upload_image_data with: remote_name={remote_name}, category={image_type}")
                    # Используем upload_image_data с бинарными данными напрямую
                    yandex_info = self.yandex_storage.upload_image_data(
                        image_data=image_data,  # Передаем бинарные данные напрямую
                        remote_name=remote_name,
                        category=image_type,
                        make_public=config.YANDEX_DISK_PUBLIC,
                        arxiv_id=arxiv_id
                    )
                    logger.info(f"📥 Yandex upload returned: {yandex_info}")
                    if yandex_info:
                        logger.info(f"☁️ Image uploaded to Yandex.Disk: {remote_name}")
                    else:
                        logger.warning(f"⚠️ Yandex upload returned None for {remote_name}")
                except Exception as e:
                    logger.error(f"💥 Failed to upload to Yandex.Disk: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                logger.warning("⛔ Yandex storage is NOT enabled (self.yandex_storage is None)")
            
            # Return path with Yandex info attached if available
            return storage_path, yandex_info
            
        except Exception as e:
            logger.error(f"Failed to store image: {e}")
            return None, None
    
    def retrieve_image(self, image_hash: str, image_type: str = 'other') -> Optional[bytes]:
        """
        Retrieve image data by hash
        
        Args:
            image_hash: Hash of the image
            image_type: Type/category of image
            
        Returns:
            Image bytes or None if not found
        """
        try:
            storage_path = self.get_storage_path(image_hash, image_type)
            
            if storage_path.exists():
                with open(storage_path, 'rb') as f:
                    return f.read()
            else:
                logger.debug(f"Image not found at {storage_path}")
                return None
                
        except Exception as e:
            logger.error(f"Failed to retrieve image: {e}")
            return None
    
    def delete_image(self, image_hash: str, image_type: str = 'other') -> bool:
        """
        Delete stored image
        
        Args:
            image_hash: Hash of the image
            image_type: Type/category of image
            
        Returns:
            True if deleted successfully, False otherwise
        """
        try:
            storage_path = self.get_storage_path(image_hash, image_type)
            
            if storage_path.exists():
                storage_path.unlink()
                logger.debug(f"Deleted image at {storage_path}")
                return True
            else:
                logger.debug(f"Image not found for deletion at {storage_path}")
                return False
                
        except Exception as e:
            logger.error(f"Failed to delete image: {e}")
            return False
    
    def get_storage_stats(self) -> Dict[str, Any]:
        """Get storage statistics"""
        stats = {
            'total_images': 0,
            'by_type': {},
            'total_size_bytes': 0,
            'total_size_mb': 0
        }
        
        try:
            for image_type, subdir in self.subdirs.items():
                if subdir.exists():
                    images = list(subdir.rglob('*.png'))
                    stats['by_type'][image_type] = len(images)
                    stats['total_images'] += len(images)
                    
                    # Calculate size
                    for img_path in images:
                        if img_path.exists():
                            stats['total_size_bytes'] += img_path.stat().st_size
            
            stats['total_size_mb'] = round(stats['total_size_bytes'] / (1024 * 1024), 2)
            
        except Exception as e:
            logger.error(f"Failed to get storage stats: {e}")
        
        return stats


class ImageManager:
    """Main image management system using PostgreSQL"""
    
    def __init__(self, storage_path: Optional[Path] = None, 
                 postgres_manager: Optional[PostgresManager] = None):
        """
        Initialize Image Manager with PostgreSQL backend
        
        Args:
            storage_path: Path for image storage
            postgres_manager: PostgreSQL manager instance
        """
        self.storage = ImageStorage(storage_path)
        self.postgres = postgres_manager or PostgresManager()
        self.pdf_extractor = PDFImageExtractor()
        self.html_processor = EnhancedHTMLProcessor()
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'ArxivCollector/2.0 Image Manager'
        })
    
    def calculate_hash(self, data: bytes) -> str:
        """Calculate SHA256 hash of image data"""
        return hashlib.sha256(data).hexdigest()
    
    def download_image(self, url: str, timeout: int = 30) -> Optional[bytes]:
        """
        Download image from URL
        
        Args:
            url: Image URL
            timeout: Request timeout in seconds
            
        Returns:
            Image bytes or None if failed
        """
        logger.info(f"⬇️ Attempting to download image from: {url}")
        try:
            response = self.session.get(url, timeout=timeout, stream=True)
            response.raise_for_status()
            logger.debug(f"✅ Successfully connected to {url}")
            
            # Check content type (be more lenient for arxiv images)
            content_type = response.headers.get('content-type', '').lower()
            if content_type and not content_type.startswith('image/'):
                # For arxiv, sometimes content-type might be wrong, let's try anyway if it's a known image extension
                if not any(url.lower().endswith(ext) for ext in ['.png', '.jpg', '.jpeg', '.gif', '.webp', '.svg']):
                    logger.warning(f"URL does not appear to be an image (content-type: {content_type}): {url}")
                    return None
                else:
                    logger.info(f"Proceeding despite content-type '{content_type}' because URL has image extension")
            
            # Download with size limit (10MB)
            image_data = BytesIO()
            total_size = 0
            max_size = 10 * 1024 * 1024  # 10MB
            
            for chunk in response.iter_content(chunk_size=8192):
                total_size += len(chunk)
                if total_size > max_size:
                    logger.warning(f"Image too large, skipping: {url}")
                    return None
                image_data.write(chunk)
            
            return image_data.getvalue()
            
        except Exception as e:
            logger.error(f"Failed to download image from {url}: {e}")
            return None
    
    def assess_image_quality(self, image_data: bytes) -> float:
        """
        Assess image quality and return score 0-1
        
        Args:
            image_data: Raw image bytes
            
        Returns:
            Quality score (0.0 to 1.0)
        """
        try:
            image = Image.open(BytesIO(image_data))
            width, height = image.size
            
            # Basic quality assessment
            score = 0.0
            
            # Size-based scoring (lowered requirements for scientific diagrams)
            if width >= 150 and height >= 150:
                score += 0.4
            elif width >= 100 and height >= 100:
                score += 0.3
            elif width >= 50 and height >= 50:
                score += 0.1
            
            # Aspect ratio (prefer reasonable ratios)
            aspect_ratio = max(width, height) / min(width, height)
            if aspect_ratio <= 3.0:
                score += 0.2
            
            # Format preference (PNG > JPEG > others)
            if image.format == 'PNG':
                score += 0.2
            elif image.format == 'JPEG':
                score += 0.1
            
            # Color depth
            if image.mode in ('RGB', 'RGBA'):
                score += 0.2
            elif image.mode in ('L', 'LA'):
                score += 0.1
            
            return min(1.0, score)
            
        except Exception as e:
            logger.error(f"Failed to assess image quality: {e}")
            return 0.0
    
    def process_image(self, image_info: Dict[str, Any], 
                     paper_id: str = None, arxiv_id: str = None) -> Optional[str]:
        """
        Process and store an image with all metadata
        
        Args:
            image_info: Dictionary containing image information
            paper_id: Associated paper ID
            arxiv_id: Associated ArXiv ID
            
        Returns:
            Image hash if processed successfully, None otherwise
        """
        logger.info(f"🎯 Processing image with URL: {image_info.get('url', 'N/A')}")
        logger.info(f"🔍 ImageStorage has yandex_storage: {self.storage.yandex_storage is not None}")
        try:
            # Download image if URL provided
            image_data = None
            if 'url' in image_info and image_info['url']:
                if not image_info['url'].startswith('data:'):
                    image_data = self.download_image(image_info['url'])
                else:
                    # Handle base64 embedded images
                    if 'base64' in image_info['url']:
                        import base64
                        try:
                            # Extract base64 data
                            header, data = image_info['url'].split(',', 1)
                            image_data = base64.b64decode(data)
                        except Exception as e:
                            logger.error(f"Failed to decode base64 image: {e}")
                            return None
            elif 'data' in image_info:
                image_data = image_info['data']
            
            if not image_data:
                logger.warning(f"No image data available for processing")
                return None
            
            # Calculate hash
            image_hash = self.calculate_hash(image_data)
            
            # Assess quality
            quality_score = self.assess_image_quality(image_data)
            
            # Determine image type and format
            image_type = image_info.get('type', 'figure')
            try:
                image = Image.open(BytesIO(image_data))
                image_format = image.format or 'Unknown'
                width, height = image.size
            except Exception as e:
                logger.error(f"Failed to analyze image: {e}")
                image_format = 'Unknown'
                width = height = None
            
            # Store image physically with Yandex.Disk backup
            logger.info(f"📝 Calling storage.store_image with hash={image_hash}, type={image_type}, arxiv_id={arxiv_id}")
            storage_result = self.storage.store_image(
                image_data, image_hash, image_type, arxiv_id=arxiv_id
            )
            logger.info(f"📝 storage.store_image returned: {storage_result}")
            
            # Handle the tuple return (path, yandex_info)
            if isinstance(storage_result, tuple):
                storage_path, yandex_info = storage_result
                logger.debug(f"📦 Storage returned tuple: path={storage_path}, yandex_info={yandex_info}")
            else:
                storage_path = storage_result
                yandex_info = None
                logger.debug(f"📦 Storage returned single value: {storage_path}")
            
            if not storage_path:
                logger.error("Failed to store image data")
                return None
            
            # Store in PostgreSQL (images are stored in raw_images table)
            # The postgres_manager already handles this
            
            # Store the image data in the info dict for later use
            image_info['stored_data'] = image_data
            image_info['stored_path'] = str(storage_path)
            
            # Add Yandex.Disk info if available
            if yandex_info:
                image_info['yandex_disk_url'] = yandex_info.get('public_url', '')
                image_info['yandex_disk_path'] = yandex_info.get('remote_path', '')
                logger.info(f"🌐 Image available at: {yandex_info.get('public_url')}")
            else:
                logger.warning(f"⚠️ No Yandex.Disk info returned for {image_hash}")
            
            logger.info(f"Successfully processed image {image_hash}")
            return image_hash
            
        except Exception as e:
            logger.error(f"Failed to process image: {e}")
            return None
    
    def extract_images_from_pdf(self, pdf_path: str, paper_id: str = None, 
                               arxiv_id: str = None) -> List[Dict[str, Any]]:
        """
        Extract images from PDF and store them
        
        Args:
            pdf_path: Path to PDF file
            paper_id: Paper ID for association
            arxiv_id: ArXiv ID for association
            
        Returns:
            List of extracted and processed images
        """
        try:
            # Convert string path to Path object
            pdf_path = Path(pdf_path)
            
            # Extract images using PDFImageExtractor
            extracted_images = self.pdf_extractor.extract_images_from_pdf(pdf_path)
            
            logger.info(f"Extracted {len(extracted_images)} images from PDF {pdf_path}")
            
            # Process and store each image
            processed_images = []
            for img_info in extracted_images:
                try:
                    # Process the image
                    image_hash = self.process_image(img_info, paper_id, arxiv_id)
                    
                    if image_hash:
                        img_info['hash'] = image_hash
                        img_info['paper_id'] = paper_id
                        img_info['arxiv_id'] = arxiv_id
                        # The image data should be stored in img_info by process_image
                        if 'stored_data' in img_info:
                            img_info['data'] = img_info.pop('stored_data')
                        processed_images.append(img_info)
                        
                except Exception as e:
                    logger.error(f"Failed to process PDF image: {e}")
                    continue
            
            logger.info(f"Successfully processed {len(processed_images)}/{len(extracted_images)} PDF images")
            return processed_images
            
        except Exception as e:
            logger.error(f"Failed to extract images from PDF {pdf_path}: {e}")
            return []
    
    def extract_images_from_html(self, html_url: str = None, html_content: str = None,
                                paper_id: str = None, arxiv_id: str = None, full_text: str = None) -> List[Dict[str, Any]]:
        """
        Extract images from HTML content
        
        Args:
            html_url: URL to fetch HTML from (optional)
            html_content: HTML content string (optional)
            paper_id: Paper ID for association
            arxiv_id: ArXiv ID for association
            
        Returns:
            List of extracted and processed images
        """
        logger.info(f"🎯 extract_images_from_html called for paper {arxiv_id} with URL: {html_url}")
        try:
            # If URL provided but no content, fetch it
            if html_url and not html_content:
                logger.info(f"📥 Fetching HTML content from: {html_url}")
                try:
                    response = self.session.get(html_url, timeout=60)
                    response.raise_for_status()
                    html_content = response.text
                    logger.info(f"✅ Fetched HTML content: {len(html_content)} chars")
                except Exception as e:
                    logger.error(f"Failed to fetch HTML from {html_url}: {e}")
                    return []
            
            if not html_content:
                logger.warning("No HTML content provided for image extraction")
                return []
            
            # Extract images using EnhancedHTMLProcessor
            logger.info(f"🔎 Calling html_processor.extract_images for paper {paper_id}")
            extracted_images = self.html_processor.extract_images(html_content, paper_id, full_text)
            
            logger.info(f"📊 Extracted {len(extracted_images)} images from HTML for {arxiv_id}")
            
            # Process and store each image
            processed_images = []
            for img_info in extracted_images:
                try:
                    # If image has URL, it needs to be downloaded
                    if 'url' in img_info and img_info['url']:
                        # Make URL absolute if relative
                        if html_url and not img_info['url'].startswith(('http://', 'https://', 'data:')):
                            img_info['url'] = urljoin(html_url, img_info['url'])
                    
                    # Process the image
                    image_hash = self.process_image(img_info, paper_id, arxiv_id)
                    
                    if image_hash:
                        img_info['hash'] = image_hash
                        img_info['paper_id'] = paper_id
                        img_info['arxiv_id'] = arxiv_id
                        # The image data should be stored in img_info by process_image
                        if 'stored_data' in img_info:
                            img_info['data'] = img_info.pop('stored_data')
                        processed_images.append(img_info)
                        
                except Exception as e:
                    logger.error(f"Failed to process HTML image: {e}")
                    continue
            
            logger.info(f"Successfully processed {len(processed_images)}/{len(extracted_images)} HTML images")
            return processed_images
            
        except Exception as e:
            logger.error(f"Failed to extract images from HTML: {e}")
            return []
    
    def batch_process_images(self, images: List[Dict[str, Any]], 
                           paper_id: str = None, arxiv_id: str = None,
                           max_workers: int = 4) -> List[str]:
        """
        Process multiple images in parallel
        
        Args:
            images: List of image information dictionaries
            paper_id: Associated paper ID
            arxiv_id: Associated ArXiv ID
            max_workers: Number of parallel workers
            
        Returns:
            List of successfully processed image hashes
        """
        processed_hashes = []
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            futures = {
                executor.submit(self.process_image, img, paper_id, arxiv_id): img
                for img in images
            }
            
            # Collect results
            for future in as_completed(futures):
                try:
                    image_hash = future.result()
                    if image_hash:
                        processed_hashes.append(image_hash)
                except Exception as e:
                    logger.error(f"Error processing image in batch: {e}")
        
        logger.info(f"Batch processed {len(processed_hashes)}/{len(images)} images")
        return processed_hashes
    
    def get_comprehensive_stats(self) -> Dict[str, Any]:
        """Get comprehensive statistics about the image management system"""
        storage_stats = self.storage.get_storage_stats()
        
        # Get PostgreSQL stats
        db_stats = self.postgres.get_database_stats()
        
        return {
            'storage': storage_stats,
            'database': {
                'total_images': db_stats.get('total_images', 0)
            }
        }


# Example usage
if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Initialize image manager with PostgreSQL
    postgres = PostgresManager()
    manager = ImageManager(postgres_manager=postgres)
    
    # Test image processing
    test_images = [
        {
            'url': 'https://via.placeholder.com/400x300.png',
            'caption': 'Test Figure 1: Sample image',
            'type': 'figure',
            'position': 1,
            'section': 'Introduction',
            'extracted_from': 'html'
        }
    ]
    
    processed_hashes = manager.batch_process_images(
        test_images, 
        paper_id='test-paper-1',
        arxiv_id='2401.00001'
    )
    
    print(f"Processed {len(processed_hashes)} images")
    
    # Get statistics
    stats = manager.get_comprehensive_stats()
    print(f"Image management statistics: {json.dumps(stats, indent=2)}")