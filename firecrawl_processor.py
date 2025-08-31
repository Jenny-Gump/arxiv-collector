"""
Firecrawl Processor for PDF to Markdown conversion
Handles ArXiv PDF processing through Firecrawl API v2
"""

import os
import json
import time
import logging
import requests
import re
import tempfile
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime
import hashlib

import config

# Set up logging
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL, "INFO"))
logger = logging.getLogger(__name__)


class FirecrawlProcessor:
    """
    Handles PDF to Markdown conversion using Firecrawl API v2
    
    Features:
    - Single PDF scraping with markdown conversion
    - Batch PDF processing
    - Rate limit handling with exponential backoff
    - Credit usage tracking
    - Large response pagination
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Firecrawl processor
        
        Args:
            api_key: Firecrawl API key (defaults to config)
        """
        self.api_key = api_key or os.getenv("FIRECRAWL_API_KEY")
        if not self.api_key:
            raise ValueError("FIRECRAWL_API_KEY not found in environment")
        
        self.base_url = os.getenv("FIRECRAWL_BASE_URL", "https://api.firecrawl.dev/v2")
        self.max_pages = int(os.getenv("FIRECRAWL_MAX_PAGES", "100"))
        self.retry_attempts = int(os.getenv("FIRECRAWL_RETRY_ATTEMPTS", "3"))
        self.timeout = int(os.getenv("FIRECRAWL_TIMEOUT", "300"))
        
        # Session with headers
        self.session = requests.Session()
        self.session.headers.update({
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json',
            'User-Agent': 'ArxivCollector/2.0 (Firecrawl Integration)'
        })
        
        # Usage tracking
        self.usage_log_file = config.BASE_DIR / "logs" / "firecrawl_usage.jsonl"
        self.total_credits_used = 0
        self.processed_pdfs = 0
        
        logger.info(f"FirecrawlProcessor initialized with base URL: {self.base_url}")
        
        # Size limit for PDFs (10MB)
        self.pdf_size_limit = 10 * 1024 * 1024  # 10MB in bytes
        
        # Statistics tracking
        self.stats = {
            'pdf_processed': 0,
            'html_processed': 0,
            'abstract_only': 0,
            'total_processed': 0
        }
    
    def check_pdf_size(self, pdf_url: str) -> Tuple[bool, float]:
        """
        Check PDF file size via HEAD request
        
        Args:
            pdf_url: URL of the PDF
            
        Returns:
            Tuple of (is_within_limit, size_in_mb)
        """
        try:
            response = requests.head(pdf_url, allow_redirects=True, timeout=5)
            if 'content-length' in response.headers:
                size_bytes = int(response.headers['content-length'])
                size_mb = size_bytes / (1024 * 1024)
                return size_bytes < self.pdf_size_limit, size_mb
            else:
                # If no content-length header, assume it's ok
                return True, 0
        except Exception as e:
            logger.warning(f"Failed to check PDF size: {e}")
            return True, 0  # Assume it's ok if we can't check
    
    def get_html_url(self, arxiv_id: str) -> str:
        """
        Convert ArXiv ID to HTML URL
        
        Args:
            arxiv_id: ArXiv paper ID (e.g., "2401.00001")
            
        Returns:
            HTML URL for the paper
        """
        # Remove version if present
        if 'v' in arxiv_id:
            arxiv_id = arxiv_id.split('v')[0]
        return f"https://arxiv.org/html/{arxiv_id}v1"
    
    def check_html_availability(self, arxiv_id: str) -> bool:
        """
        Check if HTML version is available for ArXiv paper
        
        Args:
            arxiv_id: ArXiv paper ID
            
        Returns:
            True if HTML version exists
        """
        html_url = self.get_html_url(arxiv_id)
        try:
            response = requests.head(html_url, timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def clean_html_markdown(self, text: str) -> str:
        """
        Clean HTML artifacts from markdown
        
        Args:
            text: Raw markdown from HTML source
            
        Returns:
            Cleaned markdown text
        """
        # Remove "Report issue" messages
        text = re.sub(r'Report issue for preceding element\n?', '', text)
        text = re.sub(r'Report issue for.*?\n', '', text)
        text = re.sub(r'Report IssueReport Issue.*?\n', '', text)
        
        # Remove HTML conversion warnings
        text = re.sub(r'HTML conversions.*?best practices.*?\]\.\n\n', '', text, flags=re.DOTALL)
        text = re.sub(r'Authors: achieve.*?supported packages.*?\]\.\n\n', '', text, flags=re.DOTALL)
        text = re.sub(r'- failed:.*?\n', '', text)
        
        # Remove LaTeXML signatures
        text = re.sub(r'Generated by.*?LaTeXML.*?\n', '', text, flags=re.DOTALL)
        
        # Remove Base64 images
        text = re.sub(r'<Base64-Image-Removed>', '[IMAGE]', text)
        
        # Fix multiple newlines
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text.strip()
    
    def scrape_html_to_markdown(self, arxiv_id: str) -> Optional[Dict[str, Any]]:
        """
        Convert HTML version to Markdown using Firecrawl
        
        Args:
            arxiv_id: ArXiv paper ID
            
        Returns:
            Dict with markdown content and metadata, or None on failure
        """
        html_url = self.get_html_url(arxiv_id)
        logger.info(f"Processing HTML version: {html_url}")
        
        payload = {
            "url": html_url,
            "formats": ["markdown"],
            "onlyMainContent": True
        }
        
        for attempt in range(self.retry_attempts):
            try:
                response = self._make_request(
                    endpoint="/scrape",
                    method="POST",
                    json=payload,
                    timeout=self.timeout
                )
                
                if response.status_code == 200:
                    data = response.json()
                    
                    if data.get("success"):
                        markdown = data.get("data", {}).get("markdown", "")
                        
                        if not markdown:
                            logger.warning(f"No markdown content from HTML for {arxiv_id}")
                            return None
                        
                        # Clean HTML artifacts
                        cleaned_markdown = self.clean_html_markdown(markdown)
                        
                        # Log usage
                        self._log_usage(
                            pdf_url=html_url,
                            arxiv_id=arxiv_id,
                            pages=0,  # HTML doesn't have pages
                            credits=1,  # Assume 1 credit for HTML
                            markdown_size=len(cleaned_markdown),
                            success=True,
                            source_type="html"
                        )
                        
                        self.stats['html_processed'] += 1
                        
                        return {
                            "markdown": cleaned_markdown,
                            "metadata": data.get("data", {}).get("metadata", {}),
                            "source": "html",
                            "original_size": len(markdown),
                            "cleaned_size": len(cleaned_markdown),
                            "arxiv_id": arxiv_id,
                            "processed_at": datetime.now().isoformat()
                        }
                
                elif response.status_code == 429:
                    self._handle_rate_limit(response, attempt)
                    continue
                else:
                    logger.error(f"HTML scraping error: {response.status_code}")
                    
            except Exception as e:
                logger.error(f"Error processing HTML: {e}")
                if attempt < self.retry_attempts - 1:
                    time.sleep(2 ** attempt)
                    continue
        
        return None
    
    def smart_scrape(self, pdf_url: str, arxiv_id: str, prefer_html: bool = True) -> Optional[Dict[str, Any]]:
        """
        Intelligently choose between HTML and PDF sources
        Priority order: HTML (if available) → Firecrawl (<10MB) → PyPDF2 (≥10MB)
        
        Args:
            pdf_url: URL of the PDF
            arxiv_id: ArXiv paper ID
            prefer_html: If True, always try HTML sources first (default: True)
            
        Returns:
            Dict with markdown content, images, and metadata
        """
        # Import enhanced processor if available
        try:
            from enhanced_html_processor import EnhancedHTMLProcessor
            html_processor = EnhancedHTMLProcessor()
            has_enhanced = True
        except ImportError:
            html_processor = None
            has_enhanced = False
            logger.debug("Enhanced HTML processor not available, will use fallback methods")
        
        # PRIORITY 1: HTML sources (if available and preferred)
        if prefer_html:
            if has_enhanced:
                logger.info(f"Checking HTML sources for {arxiv_id} (PRIORITY 1)")
                html_result = html_processor.process_with_fallback(arxiv_id)
                if html_result and html_result.get('success'):
                    logger.info(f"✅ Successfully processed via HTML ({html_result['source']})")
                    self.stats['html_processed'] += 1
                    return {
                        'markdown': html_result['content'],
                        'images': html_result.get('images', []),
                        'structure': html_result.get('structure', {}),
                        'metadata': html_result.get('metadata', {}),
                        'source': html_result['source'],
                        'arxiv_id': arxiv_id,
                        'processed_at': datetime.now().isoformat()
                    }
            elif self.check_html_availability(arxiv_id):
                logger.info(f"Trying basic HTML for {arxiv_id} (PRIORITY 1 fallback)")
                result = self.scrape_html_to_markdown(arxiv_id)
                if result:
                    logger.info(f"✅ Successfully processed via basic HTML")
                    result['source'] = 'html_basic'
                    result['images'] = []
                    self.stats['html_processed'] += 1
                    return result
        
        # Check PDF size for prioritization
        within_limit, size_mb = self.check_pdf_size(pdf_url)
        logger.info(f"PDF size for {arxiv_id}: {size_mb:.1f}MB")
        
        # PRIORITY 2: Firecrawl for PDFs < 10MB
        if within_limit:
            logger.info(f"Using Firecrawl for {arxiv_id} (PRIORITY 2: {size_mb:.1f}MB < 10MB)")
            result = self.scrape_pdf_to_markdown(pdf_url, arxiv_id)
            if result:
                logger.info(f"✅ Successfully processed via Firecrawl")
                result['source'] = 'pdf_firecrawl'
                result['size_mb'] = size_mb
                result['images'] = []  # Firecrawl doesn't extract images from PDF
                self.stats['pdf_processed'] += 1
                return result
            else:
                logger.warning(f"Firecrawl failed for {arxiv_id}, trying next method")
        
        # PRIORITY 3: PyPDF2/pdfplumber for large PDFs (≥10MB) or as fallback
        logger.info(f"Using PyPDF2/pdfplumber for {arxiv_id} (PRIORITY 3: size={size_mb:.1f}MB)")
        result = self.process_large_pdf_locally(pdf_url, arxiv_id)
        if result:
            logger.info(f"✅ Successfully processed via PyPDF2/pdfplumber")
            result['source'] = 'pdf_pypdf2'
            result['size_mb'] = size_mb
            self.stats['pdf_processed'] += 1
            return result
        
        # All methods failed
        logger.error(f"❌ All processing methods failed for {arxiv_id}")
        self.stats['abstract_only'] += 1
        return None
    
    def process_large_pdf_locally(self, pdf_url: str, arxiv_id: str) -> Optional[Dict[str, Any]]:
        """
        Process large PDFs locally using PyPDF2 or pdfplumber
        
        Args:
            pdf_url: URL of the PDF
            arxiv_id: ArXiv paper ID
            
        Returns:
            Dict with extracted content
        """
        try:
            # Try PyPDF2 first
            import PyPDF2
            import tempfile
            
            logger.info(f"Downloading PDF for local processing: {pdf_url}")
            
            # Download PDF to temp file
            response = requests.get(pdf_url, timeout=60)
            response.raise_for_status()
            
            with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp_file:
                tmp_file.write(response.content)
                tmp_path = tmp_file.name
            
            # Extract text with PyPDF2
            text_content = []
            with open(tmp_path, 'rb') as pdf_file:
                pdf_reader = PyPDF2.PdfReader(pdf_file)
                num_pages = len(pdf_reader.pages)
                
                logger.info(f"Processing {num_pages} pages with PyPDF2")
                
                for page_num in range(num_pages):
                    page = pdf_reader.pages[page_num]
                    text = page.extract_text()
                    if text:
                        text_content.append(text)
            
            # Clean up temp file
            os.unlink(tmp_path)
            
            # Join text
            full_text = '\n\n'.join(text_content)
            
            if not full_text.strip():
                logger.warning("No text extracted from PDF")
                return None
            
            logger.info(f"Extracted {len(full_text)} characters from PDF")
            
            return {
                'markdown': full_text,
                'pages': num_pages,
                'arxiv_id': arxiv_id,
                'processed_at': datetime.now().isoformat(),
                'images': []  # TODO: Extract images with PyMuPDF
            }
            
        except ImportError:
            logger.error("PyPDF2 not installed. Install with: pip install PyPDF2")
            return None
        except Exception as e:
            logger.error(f"Failed to process PDF locally: {e}")
            return None
    
    def scrape_pdf_to_markdown(self, pdf_url: str, arxiv_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Convert single PDF to Markdown using Firecrawl
        
        Args:
            pdf_url: URL of the PDF to process
            arxiv_id: Optional ArXiv ID for tracking
            
        Returns:
            Dict with markdown content and metadata, or None on failure
        """
        logger.info(f"Processing PDF with Firecrawl: {pdf_url}")
        
        # Prepare request
        payload = {
            "url": pdf_url,
            "formats": ["markdown"],
            "onlyMainContent": True
        }
        
        # Make request with retries
        for attempt in range(self.retry_attempts):
            try:
                response = self._make_request(
                    endpoint="/scrape",
                    method="POST",
                    json=payload,
                    timeout=self.timeout
                )
                
                if response.status_code == 200:
                    data = response.json()
                    
                    # Handle pagination for large documents
                    full_content = self._handle_pagination(data)
                    
                    # Extract markdown
                    markdown = full_content.get("data", {}).get("markdown", "")
                    
                    if not markdown:
                        logger.warning(f"No markdown content extracted from {pdf_url}")
                        return None
                    
                    # Calculate credits used (1 per page approximately)
                    pages_count = self._estimate_pages(markdown)
                    credits_used = pages_count
                    
                    # Log usage
                    self._log_usage(
                        pdf_url=pdf_url,
                        arxiv_id=arxiv_id,
                        pages=pages_count,
                        credits=credits_used,
                        markdown_size=len(markdown),
                        success=True
                    )
                    
                    # Update counters
                    self.total_credits_used += credits_used
                    self.processed_pdfs += 1
                    
                    logger.info(f"Successfully converted PDF to Markdown: {len(markdown)} chars, ~{pages_count} pages")
                    
                    return {
                        "markdown": markdown,
                        "metadata": full_content.get("data", {}).get("metadata", {}),
                        "pages": pages_count,
                        "credits_used": credits_used,
                        "pdf_url": pdf_url,
                        "arxiv_id": arxiv_id,
                        "processed_at": datetime.now().isoformat()
                    }
                
                elif response.status_code == 429:
                    # Rate limit hit
                    self._handle_rate_limit(response, attempt)
                    continue
                    
                else:
                    logger.error(f"Firecrawl API error: {response.status_code} - {response.text}")
                    
            except requests.exceptions.Timeout:
                logger.warning(f"Timeout on attempt {attempt + 1}/{self.retry_attempts}")
                if attempt < self.retry_attempts - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                    continue
                    
            except Exception as e:
                logger.error(f"Error processing PDF with Firecrawl: {e}")
                if attempt < self.retry_attempts - 1:
                    time.sleep(2 ** attempt)
                    continue
        
        # Log failure
        self._log_usage(
            pdf_url=pdf_url,
            arxiv_id=arxiv_id,
            pages=0,
            credits=0,
            markdown_size=0,
            success=False,
            error="Failed after all retry attempts"
        )
        
        return None
    
    def batch_scrape_pdfs(self, pdf_urls: List[str]) -> List[Dict[str, Any]]:
        """
        Process multiple PDFs in batch
        
        Args:
            pdf_urls: List of PDF URLs to process
            
        Returns:
            List of results for each PDF
        """
        logger.info(f"Starting batch processing of {len(pdf_urls)} PDFs")
        
        # Prepare batch request
        payload = {
            "urls": pdf_urls,
            "formats": ["markdown"],
            "onlyMainContent": True
        }
        
        try:
            # Submit batch job
            response = self._make_request(
                endpoint="/batch/scrape",
                method="POST",
                json=payload,
                timeout=30  # Quick timeout for job submission
            )
            
            if response.status_code != 200:
                logger.error(f"Failed to submit batch job: {response.status_code} - {response.text}")
                return []
            
            job_data = response.json()
            job_id = job_data.get("id")
            
            if not job_id:
                logger.error("No job ID received from batch submission")
                return []
            
            logger.info(f"Batch job submitted with ID: {job_id}")
            
            # Poll for completion
            results = self._poll_batch_job(job_id)
            
            return results
            
        except Exception as e:
            logger.error(f"Error in batch processing: {e}")
            return []
    
    def _poll_batch_job(self, job_id: str, max_wait: int = 1800) -> List[Dict[str, Any]]:
        """
        Poll batch job status until completion
        
        Args:
            job_id: Batch job ID
            max_wait: Maximum seconds to wait
            
        Returns:
            List of processed results
        """
        start_time = time.time()
        poll_interval = 5  # Start with 5 seconds
        
        while time.time() - start_time < max_wait:
            try:
                response = self._make_request(
                    endpoint=f"/batch/scrape/{job_id}",
                    method="GET",
                    timeout=30
                )
                
                if response.status_code == 200:
                    data = response.json()
                    status = data.get("status")
                    
                    if status == "completed":
                        logger.info(f"Batch job {job_id} completed")
                        return self._process_batch_results(data)
                    
                    elif status == "failed":
                        logger.error(f"Batch job {job_id} failed")
                        return []
                    
                    else:
                        # Still processing
                        progress = data.get("completed", 0)
                        total = data.get("total", 0)
                        logger.debug(f"Batch job progress: {progress}/{total}")
                
            except Exception as e:
                logger.warning(f"Error polling batch job: {e}")
            
            time.sleep(min(poll_interval, 60))
            poll_interval *= 1.5  # Increase interval over time
        
        logger.error(f"Batch job {job_id} timed out after {max_wait} seconds")
        return []
    
    def _process_batch_results(self, batch_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Process results from completed batch job
        
        Args:
            batch_data: Response data from batch job
            
        Returns:
            List of processed results
        """
        results = []
        
        # Handle pagination if present
        full_data = self._handle_pagination(batch_data)
        
        # Extract individual results
        for item in full_data.get("data", []):
            if item.get("success"):
                markdown = item.get("markdown", "")
                if markdown:
                    pages = self._estimate_pages(markdown)
                    results.append({
                        "url": item.get("url"),
                        "markdown": markdown,
                        "metadata": item.get("metadata", {}),
                        "pages": pages,
                        "credits_used": pages
                    })
                    
                    # Log usage
                    self._log_usage(
                        pdf_url=item.get("url"),
                        pages=pages,
                        credits=pages,
                        markdown_size=len(markdown),
                        success=True
                    )
        
        logger.info(f"Processed {len(results)} PDFs from batch job")
        return results
    
    def _handle_pagination(self, response_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Handle paginated responses for large documents
        
        Args:
            response_data: Initial response data
            
        Returns:
            Complete data with all pages
        """
        if "next" not in response_data:
            return response_data
        
        logger.info("Handling paginated response")
        full_data = response_data.copy()
        
        while "next" in full_data:
            next_url = full_data["next"]
            
            try:
                response = self.session.get(next_url, timeout=self.timeout)
                if response.status_code == 200:
                    next_data = response.json()
                    
                    # Append markdown content
                    if "data" in full_data and "markdown" in full_data["data"]:
                        if "data" in next_data and "markdown" in next_data["data"]:
                            full_data["data"]["markdown"] += "\n\n" + next_data["data"]["markdown"]
                    
                    # Update next pointer
                    full_data["next"] = next_data.get("next")
                else:
                    logger.warning(f"Failed to fetch paginated data: {response.status_code}")
                    break
                    
            except Exception as e:
                logger.error(f"Error fetching paginated data: {e}")
                break
        
        # Remove next field from final data
        full_data.pop("next", None)
        return full_data
    
    def _handle_rate_limit(self, response: requests.Response, attempt: int):
        """
        Handle rate limit responses
        
        Args:
            response: HTTP response with 429 status
            attempt: Current retry attempt number
        """
        retry_after = response.headers.get("Retry-After")
        
        if retry_after:
            try:
                wait_time = int(retry_after)
            except ValueError:
                # Parse as date
                retry_date = datetime.strptime(retry_after, "%a, %d %b %Y %H:%M:%S GMT")
                wait_time = max(0, (retry_date - datetime.now()).total_seconds())
        else:
            # Exponential backoff
            wait_time = min(300, 2 ** attempt * 10)
        
        logger.warning(f"Rate limit hit, waiting {wait_time} seconds")
        time.sleep(wait_time)
    
    def _make_request(self, endpoint: str, method: str = "GET", **kwargs) -> requests.Response:
        """
        Make HTTP request to Firecrawl API
        
        Args:
            endpoint: API endpoint
            method: HTTP method
            **kwargs: Additional request parameters
            
        Returns:
            Response object
        """
        url = f"{self.base_url}{endpoint}"
        
        if method == "GET":
            response = self.session.get(url, **kwargs)
        elif method == "POST":
            response = self.session.post(url, **kwargs)
        else:
            raise ValueError(f"Unsupported method: {method}")
        
        return response
    
    def _estimate_pages(self, markdown: str) -> int:
        """
        Estimate number of PDF pages from markdown length
        
        Args:
            markdown: Markdown content
            
        Returns:
            Estimated page count
        """
        # Rough estimate: ~3000 characters per page
        return max(1, len(markdown) // 3000)
    
    def _log_usage(self, pdf_url: str, pages: int = 0, credits: int = 0, 
                   markdown_size: int = 0, success: bool = True,
                   arxiv_id: Optional[str] = None, error: Optional[str] = None,
                   source_type: str = "pdf"):
        """
        Log Firecrawl usage for auditing and cost tracking
        
        Args:
            pdf_url: URL of processed PDF
            pages: Number of pages processed
            credits: Credits consumed
            markdown_size: Size of extracted markdown
            success: Whether processing succeeded
            arxiv_id: Optional ArXiv ID
            error: Error message if failed
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "pdf_url": pdf_url,
            "arxiv_id": arxiv_id,
            "pages": pages,
            "credits": credits,
            "markdown_size": markdown_size,
            "success": success,
            "error": error,
            "source_type": source_type
        }
        
        try:
            # Ensure log directory exists
            self.usage_log_file.parent.mkdir(exist_ok=True)
            
            # Append to log file
            with open(self.usage_log_file, "a") as f:
                f.write(json.dumps(log_entry) + "\n")
                
        except Exception as e:
            logger.error(f"Failed to log usage: {e}")
    
    def get_usage_stats(self) -> Dict[str, Any]:
        """
        Get usage statistics
        
        Returns:
            Dict with usage stats
        """
        stats = {
            "total_pdfs_processed": self.processed_pdfs,
            "total_credits_used": self.total_credits_used,
            "average_credits_per_pdf": self.total_credits_used / max(1, self.processed_pdfs),
            "estimated_cost_usd": self.total_credits_used * 0.01,  # Assuming $0.01 per credit
            "format_breakdown": self.stats.copy()
        }
        
        # Read from log file for more detailed stats
        if self.usage_log_file.exists():
            try:
                with open(self.usage_log_file, "r") as f:
                    logs = [json.loads(line) for line in f]
                
                stats["total_logged_pdfs"] = len(logs)
                stats["successful_pdfs"] = sum(1 for log in logs if log.get("success"))
                stats["failed_pdfs"] = sum(1 for log in logs if not log.get("success"))
                stats["total_markdown_chars"] = sum(log.get("markdown_size", 0) for log in logs)
                
            except Exception as e:
                logger.error(f"Error reading usage logs: {e}")
        
        return stats
    
    def test_connection(self) -> bool:
        """
        Test Firecrawl API connection
        
        Returns:
            True if connection successful
        """
        try:
            # Try a simple scrape of a small page
            test_url = "https://example.com"
            response = self._make_request(
                endpoint="/scrape",
                method="POST",
                json={
                    "url": test_url,
                    "formats": ["markdown"],
                    "onlyMainContent": True
                },
                timeout=60  # Increased timeout for slow API response
            )
            
            if response.status_code == 200:
                logger.info("Firecrawl API connection successful")
                return True
            else:
                logger.error(f"Firecrawl API test failed: {response.status_code}")
                return False
                
        except Exception as e:
            logger.error(f"Firecrawl connection test error: {e}")
            return False


if __name__ == "__main__":
    # Test the processor
    processor = FirecrawlProcessor()
    
    # Test connection
    if processor.test_connection():
        print("✅ Firecrawl connection successful")
        
        # Test with a sample ArXiv PDF
        test_pdf_url = "https://arxiv.org/pdf/2401.00001.pdf"
        result = processor.scrape_pdf_to_markdown(test_pdf_url, arxiv_id="2401.00001")
        
        if result:
            print(f"✅ Successfully converted PDF to Markdown")
            print(f"   - Markdown size: {len(result['markdown'])} characters")
            print(f"   - Estimated pages: {result['pages']}")
            print(f"   - Credits used: {result['credits_used']}")
        else:
            print("❌ Failed to convert PDF")
        
        # Print usage stats
        stats = processor.get_usage_stats()
        print(f"\n📊 Usage Statistics:")
        for key, value in stats.items():
            print(f"   - {key}: {value}")
    else:
        print("❌ Firecrawl connection failed")