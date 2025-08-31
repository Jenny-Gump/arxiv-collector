"""
PDF Processor
Handles downloading and processing of PDF files from ArXiv papers
"""
import os
import requests
from pathlib import Path
from typing import Optional, Dict, Any, List
import logging
from PyPDF2 import PdfReader
import pdfplumber
import hashlib
import re
import time
from tqdm import tqdm

import config

# Set up logging
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL))
logger = logging.getLogger(__name__)

class PDFProcessor:
    """Handles PDF downloading and text extraction"""
    
    def __init__(self):
        self.download_dir = config.PDF_DOWNLOAD_DIR
        self.max_size_mb = config.PDF_MAX_SIZE_MB
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'ArxivCollector/1.0 (https://github.com/your-repo)'
        })
        
        # Retry configuration
        self.max_retries = 3
        self.retry_delay = 1.0
        
        # Ensure download directory exists
        config.ensure_directories()
    
    def download_pdf_with_category(self, pdf_url: str, categories: List[str] = None, save_path: Optional[str] = None) -> Optional[Path]:
        """
        Download PDF from URL and organize by category
        
        Args:
            pdf_url: URL to the PDF file
            categories: List of ArXiv categories for this paper
            save_path: Optional path to save the file (overrides category organization)
            
        Returns:
            Path to downloaded file or None if failed
        """
        if not pdf_url:
            logger.warning(f"No PDF URL provided")
            return None
        
        # Generate filename from URL
        arxiv_id = self._extract_arxiv_id_from_url(pdf_url)
        filename = f"{arxiv_id.replace('/', '_')}.pdf" if arxiv_id else "downloaded.pdf"
        
        # Determine save path based on categories
        if save_path:
            filepath = Path(save_path)
        elif categories:
            # Find first matching category and get its folder
            folder_name = None
            for category in categories:
                if category in config.CATEGORY_FOLDER_MAPPING:
                    folder_name = config.CATEGORY_FOLDER_MAPPING[category]
                    break
            
            # Use category folder or default
            if folder_name:
                category_dir = self.download_dir / folder_name
                category_dir.mkdir(parents=True, exist_ok=True)
                filepath = category_dir / filename
            else:
                # Unknown category - save to misc folder
                misc_dir = self.download_dir / "misc"
                misc_dir.mkdir(parents=True, exist_ok=True)
                filepath = misc_dir / filename
        else:
            # No categories provided - save to root downloads
            filepath = self.download_dir / filename
        
        # Check if already downloaded
        if filepath.exists():
            logger.info(f"PDF already exists: {filepath}")
            return filepath
        
        # Call original download method with prepared path
        return self._download_pdf_internal(pdf_url, filepath)
    
    def download_pdf(self, pdf_url: str, save_path: Optional[str] = None) -> Optional[Path]:
        """
        Legacy download method for backward compatibility
        """
        return self.download_pdf_with_category(pdf_url, categories=None, save_path=save_path)
    
    def _download_pdf_internal(self, pdf_url: str, filepath: Path) -> Optional[Path]:
        """
        Internal method to download PDF from URL with retry functionality
        
        Args:
            pdf_url: URL to the PDF file
            filepath: Path where the file should be saved
            
        Returns:
            Path to downloaded file or None if failed
        """
        
        # Ensure parent directory exists
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Retry loop
        for attempt in range(self.max_retries):
            try:
                if attempt > 0:
                    logger.info(f"Retry attempt {attempt + 1}/{self.max_retries}")
                    time.sleep(self.retry_delay * attempt)
                
                logger.info(f"Downloading PDF from {pdf_url}")
                
                # Stream download with progress bar
                response = self.session.get(pdf_url, stream=True, timeout=60)
                response.raise_for_status()
                
                # Check file size
                content_length = response.headers.get('content-length')
                if content_length:
                    size_mb = int(content_length) / (1024 * 1024)
                    if size_mb > self.max_size_mb:
                        logger.warning(f"PDF too large ({size_mb:.1f}MB > {self.max_size_mb}MB)")
                        return None
                
                # Download with progress bar
                total_size = int(content_length) if content_length else 0
                
                with open(filepath, 'wb') as f:
                    if total_size > 0:
                        with tqdm(total=total_size, unit='B', unit_scale=True, desc="Downloading") as pbar:
                            for chunk in response.iter_content(chunk_size=8192):
                                if chunk:
                                    f.write(chunk)
                                    pbar.update(len(chunk))
                    else:
                        for chunk in response.iter_content(chunk_size=8192):
                            if chunk:
                                f.write(chunk)
                
                logger.info(f"Successfully downloaded: {filepath}")
                return filepath
                
            except requests.RequestException as e:
                logger.error(f"Error downloading PDF (attempt {attempt + 1}): {e}")
                # Clean up partial download
                if filepath.exists():
                    filepath.unlink()
                
                if attempt == self.max_retries - 1:
                    logger.error(f"Failed to download after {self.max_retries} attempts")
                    return None
                    
            except Exception as e:
                logger.error(f"Unexpected error downloading PDF: {e}")
                if filepath.exists():
                    filepath.unlink()
                return None
        
        return None
    
    def _extract_arxiv_id_from_url(self, url: str) -> str:
        """Extract ArXiv ID from PDF URL"""
        # Pattern for ArXiv URLs: https://arxiv.org/pdf/2301.00001.pdf or https://arxiv.org/pdf/2301.00001v2.pdf
        match = re.search(r'arxiv\.org/pdf/([^/]+?)(?:\.pdf)?$', url)
        if match:
            arxiv_id = match.group(1)
            # Remove .pdf extension if present in the ID
            if arxiv_id.endswith('.pdf'):
                arxiv_id = arxiv_id[:-4]
            return arxiv_id
        return "unknown"
    
    def extract_text(self, pdf_path: Path) -> Optional[str]:
        """
        Extract text content from PDF file with fallback methods
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text or None if failed
        """
        if not pdf_path.exists():
            logger.error(f"PDF file not found: {pdf_path}")
            return None
        
        # Try PyPDF2 first
        try:
            logger.info(f"Extracting text from: {pdf_path} using PyPDF2")
            
            with open(pdf_path, 'rb') as file:
                pdf_reader = PdfReader(file)
                
                text_content = []
                total_pages = len(pdf_reader.pages)
                
                logger.info(f"Processing {total_pages} pages with PyPDF2")
                
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        page_text = page.extract_text()
                        if page_text.strip():
                            text_content.append(page_text)
                    except Exception as e:
                        logger.warning(f"Error extracting text from page {page_num + 1} with PyPDF2: {e}")
                        continue
                
                full_text = "\n\n".join(text_content)
                
                # If PyPDF2 produced good results, return it
                if full_text.strip() and len(full_text) > 100:
                    cleaned_text = self.clean_text(full_text)
                    logger.info(f"Successfully extracted {len(cleaned_text)} characters with PyPDF2")
                    return cleaned_text
                else:
                    logger.warning(f"PyPDF2 extracted insufficient text ({len(full_text)} chars), trying pdfplumber")
                    
        except Exception as e:
            logger.warning(f"PyPDF2 failed: {e}, trying pdfplumber")
        
        # Fallback to pdfplumber
        try:
            logger.info(f"Trying pdfplumber for: {pdf_path}")
            
            text_content = []
            with pdfplumber.open(pdf_path) as pdf:
                total_pages = len(pdf.pages)
                logger.info(f"Processing {total_pages} pages with pdfplumber")
                
                for page_num, page in enumerate(pdf.pages):
                    try:
                        page_text = page.extract_text()
                        if page_text and page_text.strip():
                            text_content.append(page_text)
                    except Exception as e:
                        logger.warning(f"Error extracting text from page {page_num + 1} with pdfplumber: {e}")
                        continue
            
            full_text = "\n\n".join(text_content)
            
            if full_text.strip():
                cleaned_text = self.clean_text(full_text)
                logger.info(f"Successfully extracted {len(cleaned_text)} characters with pdfplumber")
                return cleaned_text
            else:
                logger.error(f"Both extraction methods failed to extract meaningful text from: {pdf_path}")
                return None
                
        except Exception as e:
            logger.error(f"Both PyPDF2 and pdfplumber failed for {pdf_path}: {e}")
            return None
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize extracted text
        
        Args:
            text: Raw extracted text
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Fix common PDF extraction issues
        text = re.sub(r'(\w)-\s*\n(\w)', r'\1\2', text)  # Fix hyphenated words
        text = re.sub(r'\n+', '\n', text)  # Remove multiple newlines
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\xff]', '', text)  # Remove non-printable chars
        
        # Preserve paragraph structure
        paragraphs = text.split('\n')
        cleaned_paragraphs = []
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if paragraph and len(paragraph) > 10:  # Filter out very short lines
                cleaned_paragraphs.append(paragraph)
        
        return '\n\n'.join(cleaned_paragraphs)
    
    def process_local_pdf(self, pdf_path: str, arxiv_id: str) -> Dict[str, Any]:
        """
        Process a locally stored PDF file
        
        Args:
            pdf_path: Path to the local PDF file
            arxiv_id: ArXiv ID for identification
            
        Returns:
            Dictionary with processing results
        """
        result = {
            'success': False,
            'arxiv_id': arxiv_id,
            'text_content': None,
            'error': None,
            'pages': 0,
            'file_size_mb': 0
        }
        
        try:
            # Check if file exists
            pdf_path = Path(pdf_path)
            if not pdf_path.exists():
                result['error'] = f"File not found: {pdf_path}"
                logger.error(result['error'])
                return result
            
            # Check file size
            file_size_mb = pdf_path.stat().st_size / (1024 * 1024)
            result['file_size_mb'] = round(file_size_mb, 2)
            
            if file_size_mb > self.max_size_mb:
                result['error'] = f"File too large: {file_size_mb:.1f}MB > {self.max_size_mb}MB"
                logger.warning(result['error'])
                return result
            
            # Extract text
            logger.info(f"Processing local PDF: {pdf_path}")
            text_content = self.extract_text_from_pdf(str(pdf_path))
            
            if text_content:
                result['success'] = True
                result['text_content'] = text_content
                # Count pages (approximate)
                result['pages'] = text_content.count('\n\n') // 10 + 1  # Rough estimate
                logger.info(f"✅ Successfully processed local PDF: {arxiv_id}")
            else:
                result['error'] = "Failed to extract text from PDF"
                logger.error(f"Failed to extract text from {pdf_path}")
                
        except Exception as e:
            result['error'] = str(e)
            logger.error(f"Error processing local PDF {pdf_path}: {e}")
            
        return result
    
    def chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 100) -> List[str]:
        """
        Split text into chunks for embeddings
        
        Args:
            text: Text to chunk
            chunk_size: Maximum size of each chunk
            overlap: Number of characters to overlap between chunks
            
        Returns:
            List of text chunks
        """
        if not text:
            return []
        
        if len(text) <= chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            
            # Try to break at sentence boundaries
            if end < len(text):
                # Look for sentence endings near the chunk boundary
                sentence_ends = ['.', '!', '?', '\n']
                best_end = end
                
                for i in range(max(start + chunk_size // 2, end - 200), min(end + 200, len(text))):
                    if text[i] in sentence_ends and i > start:
                        best_end = i + 1
                        break
                
                end = best_end
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = end - overlap
            if start >= len(text):
                break
        
        return chunks
    
    def extract_from_url(self, url: str) -> Optional[str]:
        """
        Download PDF from URL and extract text in one operation
        
        Args:
            url: URL to the PDF file
            
        Returns:
            Extracted text or None if failed
        """
        pdf_path = self.download_pdf(url)
        if not pdf_path:
            return None
        
        return self.extract_text(pdf_path)
    
    def process_paper(self, pdf_url: str, arxiv_id: str, categories: List[str] = None) -> Optional[Dict[str, Any]]:
        """
        Download PDF and extract text in one operation
        
        Args:
            pdf_url: URL to the PDF file
            arxiv_id: ArXiv paper ID
            categories: List of ArXiv categories for organized storage
            
        Returns:
            Dictionary with processing results or None if failed
        """
        result = {
            'arxiv_id': arxiv_id,
            'pdf_path': None,
            'text_content': None,
            'success': False,
            'error': None
        }
        
        try:
            # Download PDF with category organization
            pdf_path = self.download_pdf_with_category(pdf_url, categories)
            if not pdf_path:
                result['error'] = 'Failed to download PDF'
                return result
            
            result['pdf_path'] = str(pdf_path)
            
            # Extract text
            text_content = self.extract_text(pdf_path)
            if not text_content:
                result['error'] = 'Failed to extract text from PDF'
                return result
            
            result['text_content'] = text_content
            result['success'] = True
            
            return result
            
        except Exception as e:
            result['error'] = str(e)
            logger.error(f"Error processing paper {arxiv_id}: {e}")
            return result
    
    def get_pdf_info(self, pdf_path: Path) -> Dict[str, Any]:
        """
        Get metadata information about a PDF file
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Dictionary with PDF metadata
        """
        info = {
            'filepath': str(pdf_path),
            'exists': pdf_path.exists(),
            'size_bytes': 0,
            'size_mb': 0,
            'pages': 0,
            'text_length': 0,
            'hash': None
        }
        
        if not pdf_path.exists():
            return info
        
        try:
            # File size
            info['size_bytes'] = pdf_path.stat().st_size
            info['size_mb'] = info['size_bytes'] / (1024 * 1024)
            
            # File hash
            with open(pdf_path, 'rb') as f:
                info['hash'] = hashlib.md5(f.read()).hexdigest()
            
            # PDF info
            with open(pdf_path, 'rb') as f:
                pdf_reader = PdfReader(f)
                info['pages'] = len(pdf_reader.pages)
                
                # Quick text length estimation
                if info['pages'] > 0:
                    sample_text = pdf_reader.pages[0].extract_text()
                    info['text_length'] = len(sample_text) * info['pages']  # Rough estimation
            
        except Exception as e:
            logger.error(f"Error getting PDF info for {pdf_path}: {e}")
        
        return info
    
    def cleanup_old_files(self, days: int = 30) -> int:
        """
        Remove PDF files older than specified days
        
        Args:
            days: Number of days to keep files
            
        Returns:
            Number of files removed
        """
        if not self.download_dir.exists():
            return 0
        
        import time
        from datetime import datetime, timedelta
        
        cutoff_time = time.time() - (days * 24 * 60 * 60)
        removed_count = 0
        
        try:
            for pdf_file in self.download_dir.glob("*.pdf"):
                if pdf_file.stat().st_mtime < cutoff_time:
                    pdf_file.unlink()
                    removed_count += 1
                    logger.info(f"Removed old PDF: {pdf_file}")
            
            logger.info(f"Cleaned up {removed_count} old PDF files")
            return removed_count
            
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")
            return removed_count
    
    def batch_process(self, pdf_urls: List[str]) -> List[Dict[str, Any]]:
        """
        Process multiple PDFs in batch
        
        Args:
            pdf_urls: List of PDF URLs to process
            
        Returns:
            List of processing results
        """
        results = []
        
        logger.info(f"Starting batch processing of {len(pdf_urls)} PDFs")
        
        for i, url in enumerate(pdf_urls, 1):
            logger.info(f"Processing PDF {i}/{len(pdf_urls)}: {url}")
            
            start_time = time.time()
            
            # Extract text from URL
            text = self.extract_from_url(url)
            
            processing_time = time.time() - start_time
            
            result = {
                'url': url,
                'arxiv_id': self._extract_arxiv_id_from_url(url),
                'success': text is not None,
                'text_length': len(text) if text else 0,
                'processing_time': processing_time,
                'error': None if text else "Failed to extract text"
            }
            
            if text:
                # Get chunks for embeddings
                chunks = self.chunk_text(text)
                result['chunks_count'] = len(chunks)
                result['text_preview'] = text[:200] + "..." if len(text) > 200 else text
            
            results.append(result)
            
            # Brief pause between downloads to be respectful
            if i < len(pdf_urls):
                time.sleep(1)
        
        success_count = sum(1 for r in results if r['success'])
        logger.info(f"Batch processing completed: {success_count}/{len(pdf_urls)} successful")
        
        return results

if __name__ == "__main__":
    # Test the PDF processor
    processor = PDFProcessor()
    
    # Test with a sample ArXiv PDF URL
    test_url = "https://arxiv.org/pdf/2301.00001.pdf"  # This might not exist
    test_id = "2301.00001"
    
    print(f"Testing PDF processor with {test_id}")
    result = processor.process_paper(test_url, test_id)
    
    if result['success']:
        print(f"✅ Successfully processed PDF")
        print(f"PDF saved to: {result['pdf_path']}")
        print(f"Text length: {len(result['text_content'])} characters")
        print(f"Text preview: {result['text_content'][:200]}...")
    else:
        print(f"❌ Failed to process PDF: {result['error']}")
    
    # Show download directory info
    if config.PDF_DOWNLOAD_DIR.exists():
        pdf_files = list(config.PDF_DOWNLOAD_DIR.glob("*.pdf"))
        print(f"\nDownload directory contains {len(pdf_files)} PDF files")