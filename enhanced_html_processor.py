"""
Enhanced HTML Processor for ArXiv Papers
Handles multiple HTML sources with image extraction and document structure parsing
"""

import re
import logging
import requests
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from bs4 import BeautifulSoup, NavigableString
import hashlib
from urllib.parse import urljoin, urlparse
import time
from requests.exceptions import Timeout, RequestException, ConnectionError

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EnhancedHTMLProcessor:
    """
    Enhanced HTML processor for ArXiv papers with prioritized source checking
    and comprehensive image extraction
    """
    
    # HTML source priorities (best to worst)
    HTML_SOURCES = [
        {
            'name': 'arxiv_html',
            'url_template': 'https://arxiv.org/html/{arxiv_id}v1',
            'priority': 1,  # CHANGED: Official source first for reliable images
            'features': ['official', 'good_quality', 'usually_has_images']
        },
        {
            'name': 'ar5iv',
            'url_template': 'https://ar5iv.org/html/{arxiv_id}',
            'priority': 2,  # CHANGED: Fallback when arxiv.org HTML not available
            'features': ['best_quality', 'always_has_images', 'latex_rendering']
        },
        {
            'name': 'arxiv_vanity',
            'url_template': 'https://www.arxiv-vanity.com/papers/{arxiv_id}/',
            'priority': 3,
            'features': ['alternative', 'clean_rendering', 'sometimes_missing_content']
        }
    ]
    
    # Image type detection patterns
    IMAGE_TYPE_PATTERNS = {
        'figure': r'(figure|fig\.?)\s*\d+',
        'table': r'table\s*\d+',
        'equation': r'(equation|eq\.?)\s*\d+',
        'algorithm': r'algorithm\s*\d+',
        'diagram': r'(diagram|chart|graph)\s*\d+',
        'architecture': r'(architecture|model|network)\s*(diagram)?',
        'plot': r'(plot|result|experiment)\s*\d+',
    }
    
    def __init__(self, timeout: int = 30, cache_checks: bool = True, max_retries: int = 3):
        """
        Initialize Enhanced HTML Processor
        
        Args:
            timeout: Request timeout in seconds
            cache_checks: Whether to cache source availability checks
            max_retries: Maximum number of retry attempts
        """
        self.timeout = timeout
        self.cache_checks = cache_checks
        self.max_retries = max_retries
        self.availability_cache = {}
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'ArxivCollector/2.0 Enhanced HTML Processor'
        })
        # Set both connect and read timeouts
        self.request_timeout = (5, timeout)  # (connect_timeout, read_timeout)
        
    def check_all_html_sources(self, arxiv_id: str) -> Dict[str, Dict]:
        """
        Check availability of all HTML sources for a paper
        
        Args:
            arxiv_id: ArXiv paper ID (e.g., "2401.00001")
            
        Returns:
            Dict with source availability and metadata
        """
        # Clean arxiv_id (remove version if present)
        clean_id = arxiv_id.split('v')[0] if 'v' in arxiv_id else arxiv_id
        
        results = {}
        
        for source in self.HTML_SOURCES:
            source_name = source['name']
            
            # Check cache first
            cache_key = f"{source_name}:{clean_id}"
            if self.cache_checks and cache_key in self.availability_cache:
                results[source_name] = self.availability_cache[cache_key]
                continue
            
            # Build URL
            url = source['url_template'].format(arxiv_id=clean_id)
            
            # Check availability with retry logic
            try:
                response = self.session.head(url, timeout=self.request_timeout, allow_redirects=True)
                is_available = response.status_code == 200
                
                # For ar5iv, also check if it's not a "processing" page
                if source_name == 'ar5iv' and is_available:
                    try:
                        # Use streaming to read only first part to avoid hanging
                        check_response = self.session.get(url, timeout=(3, 5), stream=True)
                        
                        # Read only first 5KB to check for processing message
                        first_chunk = b''
                        for chunk in check_response.iter_content(chunk_size=5120):
                            first_chunk = chunk
                            break  # Read ONLY first chunk!
                        
                        check_response.close()  # Important: close the stream
                        
                        # Check if processing
                        text_sample = first_chunk.decode('utf-8', errors='ignore')
                        is_available = 'This paper is currently being processed' not in text_sample
                        
                    except (Timeout, RequestException) as e:
                        logger.warning(f"ar5iv availability check timeout for {clean_id}: {e}")
                        is_available = False  # Mark as unavailable on any error
                
                result = {
                    'available': is_available,
                    'url': url,
                    'priority': source['priority'],
                    'features': source['features'],
                    'checked_at': datetime.now().isoformat()
                }
                
            except (Timeout, ConnectionError) as e:
                logger.warning(f"Timeout/Connection error checking {source_name} for {clean_id}: {e}")
                result = {
                    'available': False,
                    'url': url,
                    'priority': source['priority'],
                    'error': f'Timeout: {str(e)}',
                    'checked_at': datetime.now().isoformat()
                }
            except Exception as e:
                logger.debug(f"Failed to check {source_name} for {clean_id}: {e}")
                result = {
                    'available': False,
                    'url': url,
                    'priority': source['priority'],
                    'error': str(e),
                    'checked_at': datetime.now().isoformat()
                }
            
            results[source_name] = result
            
            # Cache result
            if self.cache_checks:
                self.availability_cache[cache_key] = result
        
        return results
    
    def extract_images(self, html_content: str, paper_id: str = None, full_text: str = None) -> List[Dict[str, Any]]:
        """
        Extract ALL images from HTML content with full context and metadata
        
        Args:
            html_content: Raw HTML content
            paper_id: Optional paper ID for reference
            
        Returns:
            List of comprehensive image dictionaries with all metadata
        """
        logger.info(f"🔍 Starting image extraction for paper {paper_id}")
        soup = BeautifulSoup(html_content, 'lxml')
        images = []
        processed_urls = set()  # Избегаем дубликатов
        
        # Use provided full_text for position calculation, or extract from HTML
        if full_text:
            full_document_text = full_text
            logger.info(f"📄 Using provided full_text: {len(full_document_text)} chars")
        else:
            full_document_text = soup.get_text(separator=' ', strip=True)
            logger.info(f"📄 Extracted full document text from HTML: {len(full_document_text)} chars")
        
        # Skip patterns for navigation/UI images
        skip_patterns = [
            'static/browse',  # ArXiv navigation images
            'icons/',         # Icon images
            'social/',        # Social media icons
            'logo',           # Logo images
            'arxiv-logo',     # ArXiv logos
            'cornell',        # Cornell logos
            'bibsonomy',      # Bibliography icons
            'reddit',         # Social icons
            '.svg'            # Skip SVG icons (usually UI elements)
        ]
        
        # Find ALL possible image elements
        img_elements = soup.find_all(['img', 'figure', 'picture'])  # Removed 'svg' as they're usually UI
        logger.info(f"📸 Found {len(img_elements)} potential image elements (img/figure/picture)")
        
        # Also find elements with background images
        style_elements = soup.find_all(style=lambda value: value and 'background-image' in value)
        logger.info(f"🎨 Found {len(style_elements)} elements with background images")
        
        for idx, element in enumerate(img_elements):
            image_data = {
                'position': idx,
                'paper_id': paper_id,
                'type': 'figure'  # Default type
            }
            
            # Extract context and find position in full document
            text_position = 0
            context_before = ''
            context_after = ''
            
            # Strategy: Find unique text patterns around the image
            # 1. Try to find text that appears BEFORE the image (like "Figure X" references)
            # 2. Try to find text that appears AFTER the image (like captions)
            
            # Get surrounding text elements for better context
            prev_sibling_text = ''
            next_sibling_text = ''
            
            # Get previous text sibling
            prev_elem = element.find_previous_sibling()
            while prev_elem and not prev_elem.get_text(strip=True):
                prev_elem = prev_elem.find_previous_sibling()
            if prev_elem:
                prev_sibling_text = prev_elem.get_text(separator=' ', strip=True)
                prev_sibling_text = ' '.join(prev_sibling_text.split())[:200]  # Normalize whitespace
            
            # Get next text sibling (often the caption)
            next_elem = element.find_next_sibling()
            while next_elem and not next_elem.get_text(strip=True):
                next_elem = next_elem.find_next_sibling()
            if next_elem:
                next_sibling_text = next_elem.get_text(separator=' ', strip=True)
                next_sibling_text = ' '.join(next_sibling_text.split())[:200]  # Normalize whitespace
            
            # Also check for figcaption
            caption_elem = element.find('figcaption') or element.find_next('figcaption')
            caption_text = ''
            if caption_elem:
                caption_text = caption_elem.get_text(separator=' ', strip=True)
                caption_text = ' '.join(caption_text.split())  # Normalize whitespace
            
            # Try different search strategies
            position_found = False
            
            # Strategy 1: Search for caption text (most reliable)
            if caption_text and len(caption_text) > 10:
                # For Figure/Table/Algorithm captions, search for the full caption
                if caption_text.startswith(('Figure ', 'Table ', 'Algorithm ')):
                    # Extract figure number (e.g., "Figure 5.2")
                    figure_parts = caption_text.split(':')
                    figure_number = figure_parts[0]  # "Figure 5.2" without colon
                    
                    # Try multiple search patterns to handle spacing variations
                    search_patterns = [
                        figure_number + ':',   # "Figure 5.2:" (no space after colon - from HTML)
                        figure_number + ': ',  # "Figure 5.2: " (with space - common in text)
                        figure_number + ' :',  # "Figure 5.2 :" (space before colon)
                        figure_number,         # "Figure 5.2" (just the number as fallback)
                    ]
                    
                    for pattern in search_patterns:
                        search_position = full_document_text.find(pattern)
                        if search_position != -1:
                            text_position = search_position
                            position_found = True
                            logger.debug(f"  ✅ Found Figure position using pattern '{pattern}': {text_position}")
                            
                            # Optional: Try to verify caption text matches (but don't require it)
                            if len(figure_parts) > 1 and ':' in caption_text:
                                caption_after_colon = figure_parts[1].strip()
                                # Check if text after figure number roughly matches
                                text_window = full_document_text[search_position:search_position+200]
                                if caption_after_colon[:20] in text_window:
                                    logger.debug(f"    Caption text verified at position")
                                else:
                                    logger.debug(f"    Using figure number position (caption text differs)")
                            break
                    
                    # If still not found, log warning
                    if not position_found:
                        logger.warning(f"  ⚠️ Could not find '{figure_number}' in document")
                else:
                    # For non-Figure captions, use normalized search
                    normalized_full_text = ' '.join(full_document_text.split())  # Normalize whitespace in full text
                    normalized_caption = ' '.join(caption_text.split())
                    if normalized_caption in normalized_full_text:
                        text_position = normalized_full_text.find(normalized_caption)
                        position_found = True
                        logger.debug(f"  ✅ Found image position using caption: {text_position}")
            
            # Strategy 2: Search for unique text pattern before image
            if not position_found and prev_sibling_text and len(prev_sibling_text) > 20:
                normalized_full_text = ' '.join(full_document_text.split())
                if prev_sibling_text in normalized_full_text:
                    # Position is AFTER this text
                    text_position = normalized_full_text.find(prev_sibling_text) + len(prev_sibling_text)
                    position_found = True
                    logger.debug(f"  ✅ Found image position using previous text: {text_position}")
            
            # Strategy 3: Search for text pattern after image
            if not position_found and next_sibling_text and len(next_sibling_text) > 20:
                normalized_full_text = ' '.join(full_document_text.split())
                if next_sibling_text in normalized_full_text:
                    # Position is BEFORE this text
                    text_position = normalized_full_text.find(next_sibling_text)
                    position_found = True
                    logger.debug(f"  ✅ Found image position using next text: {text_position}")
            
            # Strategy 4: Try parent text as last resort
            if not position_found:
                parent = element.parent
                if parent:
                    parent_text = parent.get_text(separator=' ', strip=True)
                    parent_text = ' '.join(parent_text.split())[:100]  # Normalize and limit
                    normalized_full_text = ' '.join(full_document_text.split())
                    if parent_text and len(parent_text) > 30 and parent_text in normalized_full_text:
                        text_position = normalized_full_text.find(parent_text)
                        position_found = True
                        logger.debug(f"  ⚠️ Found image position using parent text (less accurate): {text_position}")
            
            # Get section title for the image (if available)
            section_title = None
            current = element
            for _ in range(10):  # Limit search depth
                if current and hasattr(current, 'find_previous'):
                    current = current.find_previous(['h1', 'h2', 'h3', 'h4', 'h5', 'h6'])
                    if current:
                        section_title = current.get_text(strip=True)
                        break
                else:
                    break
            
            # Strategy 5: Search by section title (for images in appendices/sections)
            if not position_found and section_title:
                # Try to find the section title in the document
                normalized_full_text = ' '.join(full_document_text.split())
                normalized_section = ' '.join(section_title.split())
                
                # Try different section title formats
                section_patterns = [
                    normalized_section,  # Exact title
                    f"Appendix {normalized_section}",  # With Appendix prefix
                    f"{normalized_section}:",  # With colon
                    f"# {normalized_section}",  # Markdown style
                ]
                
                for pattern in section_patterns:
                    if pattern in normalized_full_text:
                        text_position = normalized_full_text.find(pattern)
                        # Move position to after the section title
                        text_position = text_position + len(pattern)
                        position_found = True
                        logger.debug(f"  ✅ Found image position using section title '{pattern}': {text_position}")
                        break
            
            # Strategy 6: For very small contexts, use them anyway with surrounding search
            if not position_found:
                # Check if we have ANY context at all
                if prev_sibling_text and len(prev_sibling_text) >= 3:  # Reduced from 20 to 3
                    # For short text, look for it with surrounding context
                    normalized_full_text = ' '.join(full_document_text.split())
                    # Create a search window: look for short text within specific sections
                    if section_title and section_title in full_document_text:
                        # Search within the section
                        section_start = full_document_text.find(section_title)
                        section_text = full_document_text[section_start:section_start+5000]  # 5000 char window
                        if prev_sibling_text in section_text:
                            text_position = section_start + section_text.find(prev_sibling_text) + len(prev_sibling_text)
                            position_found = True
                            logger.debug(f"  ✅ Found image position using short previous text in section: {text_position}")
            
            # Validate position
            if text_position < 0:
                text_position = 0
                logger.warning(f"  ❌ Could not find image position in full_text, using 0")
            elif text_position > len(full_document_text):
                logger.warning(f"  ⚠️ Position {text_position} exceeds document length {len(full_document_text)}")
                text_position = min(text_position, len(full_document_text) - 1)
            
            # Extract context from around the found position
            if text_position > 0:
                context_before = full_document_text[max(0, text_position-200):text_position].strip()[-200:]
                context_after = full_document_text[text_position:min(text_position+200, len(full_document_text))].strip()[:200]
            else:
                # Fallback context from HTML structure
                context_before = prev_sibling_text[:200] if prev_sibling_text else ''
                context_after = next_sibling_text[:200] if next_sibling_text else caption_text[:200]
            
            image_data['context_before'] = context_before
            image_data['context_after'] = context_after
            image_data['text_position'] = text_position
            
            # Find paragraph number
            paragraphs = soup.find_all('p')
            paragraph_num = 0
            for idx, p in enumerate(paragraphs):
                if element in p.descendants or p == element.parent:
                    paragraph_num = idx + 1
                    break
            image_data['paragraph_number'] = paragraph_num
            
            # Find section heading
            section = None
            current = element
            for _ in range(10):  # Limit search depth
                if current and hasattr(current, 'find_previous'):
                    current = current.find_previous(['h1', 'h2', 'h3', 'h4', 'h5', 'h6'])
                    if current:
                        section = current.get_text(strip=True)
                        break
                else:
                    break
            image_data['section'] = section
            
            # Handle different element types
            if element.name == 'svg':
                # For SVG, save entire content
                image_data['type'] = 'svg'
                image_data['svg_content'] = str(element)[:5000]  # Limit size
                # Try to extract title
                title_elem = element.find('title')
                if title_elem:
                    image_data['caption'] = title_elem.get_text(strip=True)
                images.append(image_data)
                continue
            
            # Get the actual img tag
            if element.name == 'figure':
                img_tags = element.find_all('img')
                figure_tag = element
                
                # Handle multiple images in one figure
                for img_idx, img_tag in enumerate(img_tags):
                    if img_idx > 0:
                        # Clone data for additional images
                        image_data = image_data.copy()
                        image_data['position'] = idx + img_idx/10  # Fractional position
                    
                    self._extract_img_data(img_tag, image_data, figure_tag, html_content, soup)
                    
                    # Skip navigation/UI images
                    if image_data.get('url'):
                        should_skip = False
                        for pattern in skip_patterns:
                            if pattern in image_data['url']:
                                should_skip = True
                                logger.debug(f"  ⏭️ Skipping UI/navigation image: {image_data['url'][:60]}...")
                                break
                        
                        if not should_skip and image_data['url'] not in processed_urls:
                            processed_urls.add(image_data['url'])
                            images.append(image_data.copy())
                        
            elif element.name == 'picture':
                # Handle responsive images
                sources = element.find_all('source')
                img_tag = element.find('img')
                figure_tag = element.find_parent('figure')
                
                image_data['type'] = 'responsive'
                image_data['sources'] = []
                
                for source in sources:
                    srcset = source.get('srcset', '')
                    media_type = source.get('type', '')
                    if srcset:
                        image_data['sources'].append({'srcset': srcset, 'type': media_type})
                
                if img_tag:
                    self._extract_img_data(img_tag, image_data, figure_tag, html_content, soup)
                    
                # Skip navigation/UI images
                if image_data.get('url'):
                    should_skip = False
                    for pattern in skip_patterns:
                        if pattern in image_data['url']:
                            should_skip = True
                            break
                    
                    if not should_skip and image_data['url'] not in processed_urls:
                        processed_urls.add(image_data['url'])
                        images.append(image_data)
                    
            else:  # Regular img tag
                img_tag = element
                figure_tag = element.find_parent('figure')
                self._extract_img_data(img_tag, image_data, figure_tag, html_content, soup)
                
                # Skip navigation/UI images
                if image_data.get('url'):
                    should_skip = False
                    for pattern in skip_patterns:
                        if pattern in image_data['url']:
                            should_skip = True
                            break
                    
                    if not should_skip and image_data['url'] not in processed_urls:
                        processed_urls.add(image_data['url'])
                        images.append(image_data)
        
        # Process background images
        for elem in style_elements:
            style = elem.get('style', '')
            import re
            urls = re.findall(r'background-image:\s*url\(["\']?([^"\']+)["\']?\)', style)
            for url in urls:
                if url not in processed_urls:
                    image_data = {
                        'position': len(images),
                        'paper_id': paper_id,
                        'type': 'background',
                        'url': url,
                        'context_before': elem.get_text(strip=True)[:200]
                    }
                    
                    # Make URL absolute
                    if not url.startswith('http'):
                        if 'ar5iv.org' in html_content[:2000] or 'ar5iv' in html_content[:2000].lower():
                            # For ar5iv, use the full HTML URL as base
                            if paper_id:
                                base_url = f'https://ar5iv.org/html/{paper_id}'
                            else:
                                base_url = 'https://ar5iv.org'
                            image_data['url'] = urljoin(base_url, url)
                        elif 'arxiv.org/html' in html_content[:2000]:
                            # For arxiv HTML
                            if paper_id:
                                base_url = f'https://arxiv.org/html/{paper_id}v1'
                            else:
                                base_url = 'https://arxiv.org'
                            image_data['url'] = urljoin(base_url, url)
                    
                    processed_urls.add(url)
                    images.append(image_data)
        
        logger.info(f"Extracted {len(images)} unique images from HTML")
        return images
    
    def _extract_img_data(self, img_tag, image_data, figure_tag, html_content, soup):
        """Helper to extract data from img tag"""
        if not img_tag:
            return
            
        # Extract image URL (check multiple attributes)
        image_data['url'] = img_tag.get('src', '') or img_tag.get('data-src', '') or img_tag.get('data-original', '')
        
        if image_data['url']:
            logger.debug(f"  📎 Found image URL: {image_data['url'][:100]}")
            # Store original URL for database
            image_data['original_url'] = image_data['url']
        
        # Handle base64 embedded images
        if image_data['url'].startswith('data:image'):
            image_data['type'] = 'embedded'
            image_data['embedded'] = True
            # Store only metadata, not the full base64 string
            image_data['url'] = image_data['url'][:100] + '...[base64]'
        
        # Make URL absolute if needed
        if image_data['url'] and not image_data['url'].startswith(('http', 'data:')):
            # Determine base URL from content
            base_url = None
            
            # Check arxiv.org/html FIRST (higher priority)
            if 'arxiv.org/html' in html_content[:2000]:
                # For arxiv HTML view - images are in the same directory as HTML
                if image_data.get('paper_id'):
                    # ArXiv HTML serves images from the same directory as the HTML file
                    # Include version number if available
                    paper_id_with_version = image_data["paper_id"]
                    if 'v' not in paper_id_with_version:
                        paper_id_with_version += 'v1'
                    base_url = f'https://arxiv.org/html/{paper_id_with_version}/'
                else:
                    base_url = 'https://arxiv.org/html/'
                image_data['url'] = urljoin(base_url, image_data['url'])
                image_data['original_url'] = image_data['url']  # Update original_url with absolute path
                logger.debug(f"  🔗 Made arxiv URL absolute: {image_data['url']}")
            # Check if ar5iv content (lower priority)
            elif 'ar5iv.org' in html_content[:2000] or 'ar5iv' in html_content[:2000].lower():
                # For ar5iv, use the full HTML URL as base
                # ar5iv URLs need proper path to the HTML page
                if image_data.get('paper_id'):
                    # For ar5iv, images are served from /html/paper_id/ directory
                    base_url = f'https://ar5iv.org/html/{image_data["paper_id"]}/'
                else:
                    base_url = 'https://ar5iv.org/html/'
                image_data['url'] = urljoin(base_url, image_data['url'])
                image_data['original_url'] = image_data['url']  # Update original_url with absolute path
                logger.debug(f"  🔗 Made ar5iv URL absolute: {image_data['url']}")
        
        # Extract all attributes
        image_data['alt_text'] = img_tag.get('alt', '')
        image_data['title'] = img_tag.get('title', '')
        image_data['width'] = img_tag.get('width')
        image_data['height'] = img_tag.get('height')
        
        # Extract caption from figure if available
        if figure_tag:
            caption_elem = figure_tag.find('figcaption')
            if caption_elem:
                image_data['caption'] = caption_elem.get_text(strip=True)
                # Also save HTML version
                image_data['caption_html'] = str(caption_elem)
        
        # If no caption, try to find it from nearby text
        if not image_data.get('caption'):
            caption = self._extract_caption(figure_tag if figure_tag else img_tag, soup)
            if caption:
                image_data['caption'] = caption
        
        # Detect and classify image type based on caption/context
        if image_data.get('caption'):
            caption_lower = image_data['caption'].lower()
            if 'table' in caption_lower:
                image_data['type'] = 'table'
            elif 'equation' in caption_lower or 'eq.' in caption_lower:
                image_data['type'] = 'equation'
            elif 'algorithm' in caption_lower:
                image_data['type'] = 'algorithm'
            elif 'diagram' in caption_lower or 'architecture' in caption_lower:
                image_data['type'] = 'diagram'
            elif 'plot' in caption_lower or 'graph' in caption_lower or 'chart' in caption_lower:
                image_data['type'] = 'plot'
            else:
                image_data['type'] = self._detect_image_type(image_data.get('caption', ''), image_data.get('alt_text', ''))
            
        # Complete the image_data extraction
    
    def _extract_caption(self, element, soup) -> str:
        """Extract caption for an image element"""
        caption = ""
        
        # Look for figcaption
        figcaption = None
        if element.name == 'figure':
            figcaption = element.find('figcaption')
        else:
            parent_figure = element.find_parent('figure')
            if parent_figure:
                figcaption = parent_figure.find('figcaption')
        
        if figcaption:
            caption = figcaption.get_text(strip=True)
            return caption
        
        # Look for caption class
        caption_elem = element.find_next_sibling(class_=re.compile(r'caption|fig-caption|image-caption'))
        if caption_elem:
            caption = caption_elem.get_text(strip=True)
            return caption
        
        # Look for nearby text that looks like a caption
        next_elem = element.find_next_sibling(['p', 'div', 'span'])
        if next_elem:
            text = next_elem.get_text(strip=True)
            if len(text) < 500 and re.search(r'^(Figure|Fig\.?|Table)\s+\d+', text, re.I):
                caption = text
        
        return caption
    
    def _detect_image_type(self, caption: str, alt_text: str) -> str:
        """Detect the type of image based on caption and alt text"""
        combined_text = f"{caption} {alt_text}".lower()
        
        for img_type, pattern in self.IMAGE_TYPE_PATTERNS.items():
            if re.search(pattern, combined_text, re.I):
                return img_type
        
        # Default fallback based on keywords
        if 'equation' in combined_text or 'formula' in combined_text:
            return 'equation'
        elif 'table' in combined_text:
            return 'table'
        elif 'algorithm' in combined_text:
            return 'algorithm'
        elif 'architecture' in combined_text or 'model' in combined_text:
            return 'architecture'
        elif 'plot' in combined_text or 'graph' in combined_text:
            return 'plot'
        
        return 'figure'  # default
    
    def _extract_context(self, element, soup, context_size: int = 500) -> Dict[str, str]:
        """Extract surrounding context for an image"""
        context = {
            'before': '',
            'after': '',
            'section': ''
        }
        
        # Find section heading
        section_heading = None
        if element and hasattr(element, 'parents'):
            for parent in element.parents:
                if parent and hasattr(parent, 'find_previous_sibling'):
                    heading = parent.find_previous_sibling(re.compile(r'h[1-6]'))
                    if heading:
                        section_heading = heading.get_text(strip=True)
                        break
        
        context['section'] = section_heading or ''
        
        # Get previous text context
        prev_text = []
        prev_elem = element.find_previous_sibling() if element else None
        total_chars = 0
        
        while prev_elem and total_chars < context_size:
            if prev_elem.name in ['p', 'div', 'span']:
                text = prev_elem.get_text(strip=True)
                if text:
                    prev_text.insert(0, text)
                    total_chars += len(text)
            prev_elem = prev_elem.find_previous_sibling() if prev_elem else None
        
        context['before'] = ' '.join(prev_text)[-context_size:]
        
        # Get next text context
        next_text = []
        next_elem = element.find_next_sibling()
        total_chars = 0
        
        while next_elem and total_chars < context_size:
            if next_elem.name in ['p', 'div', 'span']:
                text = next_elem.get_text(strip=True)
                if text:
                    next_text.append(text)
                    total_chars += len(text)
            next_elem = next_elem.find_next_sibling()
        
        context['after'] = ' '.join(next_text)[:context_size]
        
        return context
    
    def extract_document_structure(self, html_content: str) -> Dict[str, List]:
        """
        Extract document structure including sections, equations, and references
        
        Args:
            html_content: Raw HTML content
            
        Returns:
            Dictionary with document structure
        """
        soup = BeautifulSoup(html_content, 'lxml')
        structure = {
            'sections': [],
            'equations': [],
            'references': [],
            'tables': [],
            'algorithms': []
        }
        
        # Extract sections hierarchy
        headings = soup.find_all(re.compile(r'h[1-6]'))
        for heading in headings:
            level = int(heading.name[1])
            text = heading.get_text(strip=True)
            section_id = heading.get('id', '')
            
            structure['sections'].append({
                'level': level,
                'title': text,
                'id': section_id,
                'position': len(structure['sections'])
            })
        
        # Extract equations
        # Look for MathJax, KaTeX, or equation environments
        equation_selectors = [
            '.MathJax',
            '.katex',
            '.equation',
            'div[class*="equation"]',
            'span[class*="math"]'
        ]
        
        for selector in equation_selectors:
            equations = soup.select(selector)
            for eq in equations:
                eq_text = eq.get_text(strip=True)
                if eq_text and len(eq_text) > 3:  # Filter out very short matches
                    structure['equations'].append({
                        'text': eq_text,
                        'html': str(eq),
                        'position': len(structure['equations'])
                    })
        
        # Extract references/citations
        # Look for bibliography section
        bib_section = soup.find(['div', 'section'], id=re.compile(r'references|bibliography', re.I))
        if not bib_section:
            bib_section = soup.find(['div', 'section'], class_=re.compile(r'references|bibliography', re.I))
        
        if bib_section:
            ref_items = bib_section.find_all(['li', 'p', 'div'], class_=re.compile(r'bib|ref|citation'))
            for ref in ref_items:
                ref_text = ref.get_text(strip=True)
                if ref_text:
                    structure['references'].append({
                        'text': ref_text,
                        'id': ref.get('id', ''),
                        'position': len(structure['references'])
                    })
        
        # Extract tables
        tables = soup.find_all('table')
        for table in tables:
            caption = ''
            caption_elem = table.find_previous_sibling(re.compile(r'caption|p'), text=re.compile(r'Table\s+\d+', re.I))
            if caption_elem:
                caption = caption_elem.get_text(strip=True)
            
            structure['tables'].append({
                'caption': caption,
                'rows': len(table.find_all('tr')),
                'position': len(structure['tables'])
            })
        
        # Extract algorithms
        algo_blocks = soup.find_all(['div', 'pre'], class_=re.compile(r'algorithm|pseudocode'))
        for algo in algo_blocks:
            structure['algorithms'].append({
                'text': algo.get_text(strip=True),
                'position': len(structure['algorithms'])
            })
        
        return structure
    
    def clean_enhanced_markdown(self, text: str) -> str:
        """
        Enhanced cleaning of HTML artifacts from markdown
        
        Args:
            text: Raw markdown text
            
        Returns:
            Cleaned markdown text
        """
        # Remove common HTML conversion artifacts
        patterns_to_remove = [
            r'Report issue for preceding element\n?',
            r'Report issue for.*?\n',
            r'Report IssueReport Issue.*?\n',
            r'HTML conversions.*?best practices.*?\]\.\n\n',
            r'Authors: achieve.*?supported packages.*?\]\.\n\n',
            r'- failed:.*?\n',
            r'Generated by.*?LaTeXML.*?\n',
            r'<Base64-Image-Removed>',
            r'Loading\.\.\.',
            r'Click to expand.*?\n',
            r'\[MISSING_PAGE_EMPTY:.*?\]',
            r'<!--.*?-->',  # HTML comments
            r'^\s*\n',  # Empty lines at start
        ]
        
        for pattern in patterns_to_remove:
            text = re.sub(pattern, '', text, flags=re.DOTALL | re.MULTILINE)
        
        # Fix multiple newlines
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Fix broken references
        text = re.sub(r'\[(\d+)\]\(\)', r'[\1]', text)
        
        # Clean up math delimiters
        text = re.sub(r'\\\\\[', r'$$', text)
        text = re.sub(r'\\\\\]', r'$$', text)
        text = re.sub(r'\\\\\(', r'$', text)
        text = re.sub(r'\\\\\)', r'$', text)
        
        # Remove excessive whitespace
        text = re.sub(r' {2,}', ' ', text)
        text = re.sub(r'\t+', ' ', text)
        
        return text.strip()
    
    def process_html(self, url: str, arxiv_id: str, full_text: str = None) -> Optional[Dict[str, Any]]:
        """
        Main method to process HTML from a given URL with retry logic
        
        Args:
            url: HTML page URL
            arxiv_id: ArXiv paper ID
            
        Returns:
            Structured data with content, images, and metadata
        """
        logger.info(f"Processing HTML from {url}")
        
        html_content = None
        last_error = None
        
        # Retry logic with exponential backoff
        for attempt in range(self.max_retries):
            try:
                logger.debug(f"Attempt {attempt + 1}/{self.max_retries} for {url}")
                
                # Fetch HTML content with proper timeout and streaming
                response = self.session.get(url, timeout=self.request_timeout, stream=True)
                response.raise_for_status()
                
                # Read content in chunks to avoid hanging on large responses
                max_size = 10 * 1024 * 1024  # 10MB max
                content_chunks = []
                size_read = 0
                
                for chunk in response.iter_content(chunk_size=8192, decode_unicode=True):
                    content_chunks.append(chunk)
                    size_read += len(chunk)
                    if size_read > max_size:
                        logger.warning(f"HTML content too large (>10MB), truncating")
                        break
                
                html_content = ''.join(content_chunks)
                response.close()  # Close the stream
                
                # Success - break out of retry loop
                logger.debug(f"Successfully fetched HTML on attempt {attempt + 1}")
                break
                
            except Timeout as e:
                last_error = e
                logger.warning(f"Timeout on attempt {attempt + 1}/{self.max_retries} for {url}: {e}")
                
                if attempt < self.max_retries - 1:
                    # Exponential backoff: 2^attempt seconds (1s, 2s, 4s...)
                    wait_time = min(2 ** attempt, 10)  # Cap at 10 seconds
                    logger.info(f"Waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Failed after {self.max_retries} attempts due to timeout")
                    return {
                        'content': '',
                        'images': [],
                        'structure': {},
                        'source': 'error',
                        'metadata': {'error': f'Timeout after {self.max_retries} attempts: {str(e)}'},
                        'url': url,
                        'success': False
                    }
                    
            except ConnectionError as e:
                last_error = e
                logger.warning(f"Connection error on attempt {attempt + 1}/{self.max_retries}: {e}")
                
                if attempt < self.max_retries - 1:
                    wait_time = min(2 ** attempt, 10)
                    logger.info(f"Waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Connection failed after {self.max_retries} attempts")
                    return {
                        'content': '',
                        'images': [],
                        'structure': {},
                        'source': 'error',
                        'metadata': {'error': f'Connection error after {self.max_retries} attempts: {str(e)}'},
                        'url': url,
                        'success': False
                    }
                    
            except RequestException as e:
                last_error = e
                logger.error(f"Request error on attempt {attempt + 1}: {e}")
                
                # For non-timeout/connection errors, don't retry if it's a 4xx error
                if hasattr(e, 'response') and e.response and 400 <= e.response.status_code < 500:
                    logger.error(f"Client error {e.response.status_code}, not retrying")
                    return {
                        'content': '',
                        'images': [],
                        'structure': {},
                        'source': 'error',
                        'metadata': {'error': f'HTTP {e.response.status_code}: {str(e)}'},
                        'url': url,
                        'success': False
                    }
                    
                # For other errors, retry
                if attempt < self.max_retries - 1:
                    wait_time = min(2 ** attempt, 10)
                    logger.info(f"Waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Request failed after {self.max_retries} attempts")
                    return {
                        'content': '',
                        'images': [],
                        'structure': {},
                        'source': 'error',
                        'metadata': {'error': f'Request error after {self.max_retries} attempts: {str(e)}'},
                        'url': url,
                        'success': False
                    }
        
        # If we didn't get content, return error
        if not html_content:
            return {
                'content': '',
                'images': [],
                'structure': {},
                'source': 'error',
                'metadata': {'error': f'No content retrieved: {str(last_error) if last_error else "Unknown error"}'},
                'url': url,
                'success': False
            }
        
        # Now process the successfully fetched HTML
        try:
            
            # Parse with BeautifulSoup
            soup = BeautifulSoup(html_content, 'lxml')
            
            # Extract main content
            # Try different content containers
            content_selectors = [
                'article',
                'main',
                '#main-content',
                '.ltx_document',
                '.paper-content',
                'body'
            ]
            
            main_content = None
            for selector in content_selectors:
                main_content = soup.select_one(selector)
                if main_content:
                    break
            
            if not main_content:
                main_content = soup.body
            
            # Convert to markdown-like text
            markdown_content = self._html_to_markdown(main_content)
            
            # Clean the markdown
            markdown_content = self.clean_enhanced_markdown(markdown_content)
            
            # Extract images
            images = self.extract_images(html_content, arxiv_id, full_text)
            
            # Extract document structure
            structure = self.extract_document_structure(html_content)
            
            # Determine source
            source = 'unknown'
            if 'ar5iv.org' in url:
                source = 'ar5iv'
            elif 'arxiv.org' in url:
                source = 'arxiv_html'
            elif 'arxiv-vanity.com' in url:
                source = 'arxiv_vanity'
            
            # Extract metadata
            metadata = {
                'title': soup.find('title').get_text(strip=True) if soup.find('title') else '',
                'authors': self._extract_authors(soup),
                'abstract': self._extract_abstract(soup),
                'processed_at': datetime.now().isoformat(),
                'content_length': len(markdown_content),
                'image_count': len(images),
                'section_count': len(structure['sections']),
                'equation_count': len(structure['equations']),
                'reference_count': len(structure['references'])
            }
            
            return {
                'content': markdown_content,
                'images': images,
                'structure': structure,
                'source': source,
                'metadata': metadata,
                'url': url,
                'success': True
            }
            
        except Exception as e:
            logger.error(f"Failed to process HTML content from {url}: {e}")
            return {
                'content': '',
                'images': [],
                'structure': {},
                'source': 'error',
                'metadata': {'error': f'Processing error: {str(e)}'},
                'url': url,
                'success': False
            }
    
    def _html_to_markdown(self, element) -> str:
        """Convert HTML element to markdown-like text"""
        if element is None:
            return ''
        
        text_parts = []
        
        for child in element.descendants:
            if isinstance(child, NavigableString):
                text = str(child)
                if text.strip():
                    text_parts.append(text)
            elif child.name in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
                level = int(child.name[1])
                text_parts.append('\n' + '#' * level + ' ' + child.get_text(strip=True) + '\n')
            elif child.name == 'p':
                text_parts.append('\n' + child.get_text(strip=True) + '\n')
            elif child.name in ['ul', 'ol']:
                items = child.find_all('li', recursive=False)
                for item in items:
                    text_parts.append('- ' + item.get_text(strip=True) + '\n')
            elif child.name == 'code':
                text_parts.append('`' + child.get_text(strip=True) + '`')
            elif child.name == 'pre':
                text_parts.append('\n```\n' + child.get_text(strip=True) + '\n```\n')
            elif child.name == 'em' or child.name == 'i':
                text_parts.append('*' + child.get_text(strip=True) + '*')
            elif child.name == 'strong' or child.name == 'b':
                text_parts.append('**' + child.get_text(strip=True) + '**')
        
        return ''.join(text_parts)
    
    def _extract_authors(self, soup) -> List[str]:
        """Extract author names from HTML"""
        authors = []
        
        # Try different author selectors
        author_selectors = [
            '.authors',
            '.author',
            '[class*="author"]',
            'meta[name="author"]',
            'meta[name="citation_author"]'
        ]
        
        for selector in author_selectors:
            elements = soup.select(selector)
            for elem in elements:
                if elem.name == 'meta':
                    author = elem.get('content', '')
                else:
                    author = elem.get_text(strip=True)
                
                if author and len(author) < 100:  # Sanity check
                    authors.append(author)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_authors = []
        for author in authors:
            if author not in seen:
                seen.add(author)
                unique_authors.append(author)
        
        return unique_authors
    
    def _extract_abstract(self, soup) -> str:
        """Extract abstract from HTML"""
        # Try different abstract selectors
        abstract_selectors = [
            '.abstract',
            '#abstract',
            '[class*="abstract"]',
            'meta[name="description"]',
            'meta[name="citation_abstract"]'
        ]
        
        for selector in abstract_selectors:
            elem = soup.select_one(selector)
            if elem:
                if elem.name == 'meta':
                    return elem.get('content', '')
                else:
                    return elem.get_text(strip=True)
        
        return ''
    
    def extract_content_from_source(self, arxiv_id: str, source_name: str, extract_images: bool = True) -> Optional[Dict[str, Any]]:
        """
        Extract content from a specific HTML source
        
        Args:
            arxiv_id: ArXiv paper ID (e.g., "2401.00001")
            source_name: Name of the source ('ar5iv', 'arxiv_html', 'arxiv_vanity')
            extract_images: Whether to extract images
            
        Returns:
            Structured data with content, images, and metadata or None if failed
        """
        # Clean arxiv_id (remove version if present)
        clean_id = arxiv_id.split('v')[0] if 'v' in arxiv_id else arxiv_id
        
        # Find the source configuration
        source_config = None
        for source in self.HTML_SOURCES:
            if source['name'] == source_name:
                source_config = source
                break
        
        if not source_config:
            logger.error(f"Unknown HTML source: {source_name}")
            return {
                'content': '',
                'images': [],
                'structure': {},
                'source': 'error',
                'metadata': {'error': f'Unknown source: {source_name}'},
                'success': False
            }
        
        # Generate URL from template
        url = source_config['url_template'].format(arxiv_id=clean_id)
        
        # Process the HTML content
        logger.info(f"Extracting content from {source_name}: {url}")
        
        try:
            result = self.process_html(url, arxiv_id)
            if result and result.get('success'):
                # Add source name to metadata
                result['source_name'] = source_name
                result['source_priority'] = source_config['priority']
                result['source_features'] = source_config['features']
            return result
        except Exception as e:
            logger.error(f"Failed to extract content from {source_name}: {e}")
            return {
                'content': '',
                'images': [],
                'structure': {},
                'source': 'error',
                'metadata': {'error': str(e)},
                'success': False
            }

    def process_with_fallback(self, arxiv_id: str, full_text: str = None) -> Optional[Dict[str, Any]]:
        """
        Process paper with automatic fallback to different HTML sources
        
        Args:
            arxiv_id: ArXiv paper ID
            
        Returns:
            Processed data from the best available source
        """
        # Check all sources
        sources = self.check_all_html_sources(arxiv_id)
        
        # Sort by priority
        available_sources = [
            (name, info) for name, info in sources.items() 
            if info.get('available', False)
        ]
        available_sources.sort(key=lambda x: x[1]['priority'])
        
        # Try each available source
        for source_name, source_info in available_sources:
            logger.info(f"Trying HTML source: {source_name}")
            result = self.process_html(source_info['url'], arxiv_id, full_text=full_text)
            
            if result and result.get('success'):
                logger.info(f"Successfully processed with {source_name}")
                return result
            
            # Small delay between attempts
            time.sleep(1)
        
        logger.warning(f"No HTML sources available for {arxiv_id}")
        return None


# Example usage
if __name__ == "__main__":
    processor = EnhancedHTMLProcessor()
    
    # Test with a sample paper
    test_arxiv_id = "2401.00001"
    
    # Check all sources
    print(f"\nChecking HTML sources for {test_arxiv_id}:")
    sources = processor.check_all_html_sources(test_arxiv_id)
    for name, info in sources.items():
        status = "✅" if info['available'] else "❌"
        print(f"  {status} {name}: {info['url']}")
    
    # Process with automatic fallback
    print(f"\nProcessing with fallback:")
    result = processor.process_with_fallback(test_arxiv_id)
    
    if result:
        print(f"  Source: {result['source']}")
        print(f"  Content length: {len(result['content'])} chars")
        print(f"  Images found: {len(result['images'])}")
        print(f"  Sections: {len(result['structure']['sections'])}")
        
        # Show first image if found
        if result['images']:
            first_img = result['images'][0]
            print(f"\n  First image:")
            print(f"    URL: {first_img['url']}")
            print(f"    Caption: {first_img['caption'][:100]}...")
            print(f"    Type: {first_img['type']}")