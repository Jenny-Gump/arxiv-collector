"""
PDF Image Extractor for ArXiv Collector
Extracts images from PDF files using PyMuPDF with caption detection
"""

import fitz  # PyMuPDF
import logging
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import re
import json
from io import BytesIO
from PIL import Image
import numpy as np
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed

import config

# Set up logging
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL))
logger = logging.getLogger(__name__)


class PDFImageExtractor:
    """Extracts images from PDF files with context and metadata"""
    
    def __init__(self, min_width: int = 100, min_height: int = 100,
                 extract_vector_graphics: bool = True):
        """
        Initialize PDF Image Extractor
        
        Args:
            min_width: Minimum image width to extract
            min_height: Minimum image height to extract  
            extract_vector_graphics: Whether to extract vector graphics as images
        """
        self.min_width = min_width
        self.min_height = min_height
        self.extract_vector_graphics = extract_vector_graphics
        
        # Caption detection patterns
        self.caption_patterns = [
            r'(Figure|Fig\.?)\s+(\d+[\.\w]*)[:\-\s]*([^\.]+\.)',
            r'(Table)\s+(\d+[\.\w]*)[:\-\s]*([^\.]+\.)',
            r'(Algorithm)\s+(\d+[\.\w]*)[:\-\s]*([^\.]+\.)',
            r'(Equation|Eq\.?)\s+(\d+[\.\w]*)',
            r'(Diagram|Plot|Chart|Graph)\s+(\d+[\.\w]*)[:\-\s]*([^\.]+\.)'
        ]
        
        # Compile patterns for efficiency
        self.compiled_patterns = [re.compile(pattern, re.IGNORECASE | re.MULTILINE) 
                                 for pattern in self.caption_patterns]
    
    def extract_images_from_pdf(self, pdf_path: Path) -> List[Dict[str, Any]]:
        """
        Extract all images from a PDF file
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            List of dictionaries containing image data and metadata
        """
        if not pdf_path.exists():
            logger.error(f"PDF file not found: {pdf_path}")
            return []
        
        images = []
        
        try:
            # Open PDF document
            doc = fitz.open(str(pdf_path))
            logger.info(f"Extracting images from {pdf_path} ({len(doc)} pages)")
            
            # Process each page
            for page_num in range(len(doc)):
                page = doc[page_num]
                page_images = self._extract_page_images(page, page_num, doc)
                images.extend(page_images)
            
            doc.close()
            
            # Post-process to add captions and context
            images = self._add_captions_and_context(images, pdf_path)
            
            logger.info(f"Extracted {len(images)} images from {pdf_path}")
            return images
            
        except Exception as e:
            logger.error(f"Failed to extract images from {pdf_path}: {e}")
            return []
    
    def _extract_page_images(self, page: fitz.Page, page_num: int, doc: fitz.Document) -> List[Dict[str, Any]]:
        """Extract images from a single page"""
        page_images = []
        
        try:
            # Get image list from page
            image_list = page.get_images(full=True)
            
            # Get page text for context
            page_text = page.get_text()
            
            # Get page dimensions
            page_rect = page.rect
            
            for img_index, img_item in enumerate(image_list):
                try:
                    # Extract image metadata
                    xref = img_item[0]  # xref number
                    
                    # Get image dictionary
                    img_dict = doc.extract_image(xref)
                    
                    # Get image data
                    image_data = img_dict["image"]
                    image_ext = img_dict["ext"]
                    width = img_dict.get("width", 0)
                    height = img_dict.get("height", 0)
                    
                    # Skip small images
                    if width < self.min_width or height < self.min_height:
                        logger.debug(f"Skipping small image: {width}x{height}")
                        continue
                    
                    # Get image position on page
                    image_rects = self._find_image_positions(page, xref)
                    
                    # Calculate hash for deduplication
                    image_hash = hashlib.md5(image_data).hexdigest()
                    
                    # Assess image quality
                    quality_score = self._assess_pdf_image_quality(
                        image_data, width, height, image_ext
                    )
                    
                    # Extract surrounding context
                    context = self._extract_image_context(
                        page_text, image_rects, page_rect
                    )
                    
                    # Determine image type from context
                    image_type = self._determine_image_type(context)
                    
                    # Create image metadata
                    image_info = {
                        'data': image_data,
                        'hash': image_hash,
                        'format': image_ext.upper(),
                        'width': width,
                        'height': height,
                        'file_size': len(image_data),
                        'page_number': page_num + 1,  # 1-based page numbering
                        'position_on_page': img_index + 1,
                        'coordinates': image_rects,
                        'type': image_type,
                        'quality_score': quality_score,
                        'extracted_from': 'pdf',
                        'source_page': page_num + 1,
                        'context_before': context.get('before', ''),
                        'context_after': context.get('after', ''),
                        'section': context.get('section', ''),
                        'caption': context.get('caption', ''),
                        'metadata': {
                            'xref': xref,
                            'page_width': page_rect.width,
                            'page_height': page_rect.height,
                            'image_index': img_index
                        }
                    }
                    
                    page_images.append(image_info)
                    
                except Exception as e:
                    logger.error(f"Failed to extract image {img_index} from page {page_num}: {e}")
                    continue
            
            # Extract vector graphics if enabled
            if self.extract_vector_graphics:
                vector_images = self._extract_vector_graphics(page, page_num)
                page_images.extend(vector_images)
            
        except Exception as e:
            logger.error(f"Failed to process page {page_num}: {e}")
        
        return page_images
    
    def _find_image_positions(self, page: fitz.Page, xref: int) -> List[Dict[str, float]]:
        """Find positions/rectangles of an image on the page"""
        positions = []
        
        try:
            # Get all image instances on the page
            for item in page.get_image_rects():
                if item.xref == xref:
                    rect = item.rect
                    positions.append({
                        'x0': rect.x0,
                        'y0': rect.y0, 
                        'x1': rect.x1,
                        'y1': rect.y1,
                        'width': rect.width,
                        'height': rect.height
                    })
        except Exception as e:
            logger.debug(f"Could not find image positions for xref {xref}: {e}")
        
        return positions
    
    def _extract_image_context(self, page_text: str, image_rects: List[Dict], 
                             page_rect: fitz.Rect) -> Dict[str, str]:
        """Extract text context around an image"""
        context = {
            'before': '',
            'after': '',
            'section': '',
            'caption': ''
        }
        
        try:
            # If we have image position, try to extract context based on position
            if image_rects and page_text:
                # For now, use simple approach - split text and find relevant parts
                # More sophisticated approach would use text blocks and positions
                
                text_lines = page_text.split('\n')
                text_lines = [line.strip() for line in text_lines if line.strip()]
                
                # Look for captions in the text
                caption = self._find_caption_in_text('\n'.join(text_lines))
                if caption:
                    context['caption'] = caption
                
                # Extract context (simplified approach)
                if len(text_lines) > 10:
                    mid_point = len(text_lines) // 2
                    context['before'] = ' '.join(text_lines[:mid_point])[-500:]
                    context['after'] = ' '.join(text_lines[mid_point:])[:500]
                else:
                    context['before'] = ' '.join(text_lines)[:500]
                
                # Try to find section heading
                section = self._find_section_heading(text_lines)
                if section:
                    context['section'] = section
            
        except Exception as e:
            logger.debug(f"Failed to extract image context: {e}")
        
        return context
    
    def _find_caption_in_text(self, text: str) -> Optional[str]:
        """Find figure/table caption in text"""
        for pattern in self.compiled_patterns:
            match = pattern.search(text)
            if match:
                # Return the full matched caption
                return match.group(0).strip()
        
        return None
    
    def _find_section_heading(self, text_lines: List[str]) -> Optional[str]:
        """Find section heading in text lines"""
        for line in text_lines:
            # Look for typical section patterns
            if re.match(r'^\d+[\.\s]', line) and len(line) < 100:
                return line.strip()
            elif line.isupper() and len(line) < 50 and len(line) > 5:
                return line.strip()
        
        return None
    
    def _determine_image_type(self, context: Dict[str, str]) -> str:
        """Determine image type from context"""
        text_to_analyze = f"{context.get('caption', '')} {context.get('before', '')}".lower()
        
        # Check for specific types
        if re.search(r'\btable\b', text_to_analyze):
            return 'table'
        elif re.search(r'\bequation|eq\.|formula\b', text_to_analyze):
            return 'equation'
        elif re.search(r'\balgorithm\b', text_to_analyze):
            return 'algorithm'
        elif re.search(r'\bdiagram|architecture|model\b', text_to_analyze):
            return 'diagram'
        elif re.search(r'\bplot|graph|chart|result\b', text_to_analyze):
            return 'plot'
        else:
            return 'figure'
    
    def _assess_pdf_image_quality(self, image_data: bytes, width: int, 
                                height: int, image_format: str) -> float:
        """Assess quality of PDF-extracted image"""
        score = 0.0
        
        try:
            # Size-based scoring
            if width >= 400 and height >= 300:
                score += 0.4
            elif width >= 200 and height >= 150:
                score += 0.2
            
            # Resolution estimate (rough)
            total_pixels = width * height
            if total_pixels >= 300000:  # ~500x600
                score += 0.3
            elif total_pixels >= 90000:   # ~300x300
                score += 0.2
            
            # Format scoring
            if image_format.lower() in ['png']:
                score += 0.2
            elif image_format.lower() in ['jpg', 'jpeg']:
                score += 0.15
            
            # File size consideration (not too small, not too large)
            file_size = len(image_data)
            if 10000 <= file_size <= 2000000:  # 10KB to 2MB
                score += 0.1
            
            return min(1.0, score)
            
        except Exception as e:
            logger.debug(f"Failed to assess image quality: {e}")
            return 0.5  # Default score
    
    def _extract_vector_graphics(self, page: fitz.Page, page_num: int) -> List[Dict[str, Any]]:
        """Extract vector graphics as rasterized images"""
        vector_images = []
        
        try:
            # Look for drawings/vector graphics
            drawings = page.get_drawings()
            
            if not drawings:
                return vector_images
            
            # Group nearby drawings together
            drawing_groups = self._group_drawings(drawings)
            
            for group_idx, drawing_group in enumerate(drawing_groups):
                try:
                    # Calculate bounding box for the group
                    bbox = self._calculate_drawings_bbox(drawing_group)
                    
                    # Skip if too small
                    if bbox.width < self.min_width or bbox.height < self.min_height:
                        continue
                    
                    # Rasterize the drawing area
                    clip_rect = bbox
                    mat = fitz.Matrix(2, 2)  # 2x scaling for better quality
                    pix = page.get_pixmap(matrix=mat, clip=clip_rect)
                    
                    if pix.n - pix.alpha < 4:  # Valid pixmap
                        # Convert to PNG
                        img_data = pix.tobytes("png")
                        
                        # Calculate hash
                        image_hash = hashlib.md5(img_data).hexdigest()
                        
                        # Get page text for context
                        page_text = page.get_text()
                        context = self._extract_vector_context(page_text, bbox)
                        
                        vector_info = {
                            'data': img_data,
                            'hash': image_hash,
                            'format': 'PNG',
                            'width': int(bbox.width * 2),  # Account for 2x scaling
                            'height': int(bbox.height * 2),
                            'file_size': len(img_data),
                            'page_number': page_num + 1,
                            'position_on_page': f"vector_{group_idx}",
                            'coordinates': [{
                                'x0': bbox.x0,
                                'y0': bbox.y0,
                                'x1': bbox.x1,
                                'y1': bbox.y1,
                                'width': bbox.width,
                                'height': bbox.height
                            }],
                            'type': self._determine_image_type(context),
                            'quality_score': 0.7,  # Vector graphics typically high quality
                            'extracted_from': 'pdf_vector',
                            'source_page': page_num + 1,
                            'context_before': context.get('before', ''),
                            'context_after': context.get('after', ''),
                            'section': context.get('section', ''),
                            'caption': context.get('caption', ''),
                            'metadata': {
                                'drawing_count': len(drawing_group),
                                'is_vector': True,
                                'scaling_factor': 2
                            }
                        }
                        
                        vector_images.append(vector_info)
                    
                    pix = None  # Free memory
                    
                except Exception as e:
                    logger.error(f"Failed to extract vector graphic {group_idx}: {e}")
                    continue
            
        except Exception as e:
            logger.debug(f"Failed to extract vector graphics from page {page_num}: {e}")
        
        return vector_images
    
    def _group_drawings(self, drawings: List) -> List[List]:
        """Group nearby drawings together"""
        if not drawings:
            return []
        
        groups = []
        used = set()
        
        for i, drawing in enumerate(drawings):
            if i in used:
                continue
            
            group = [drawing]
            used.add(i)
            rect1 = drawing.get('rect', fitz.Rect())
            
            # Find nearby drawings
            for j, other_drawing in enumerate(drawings[i+1:], i+1):
                if j in used:
                    continue
                
                rect2 = other_drawing.get('rect', fitz.Rect())
                
                # Check if drawings are close enough to group
                if self._are_drawings_close(rect1, rect2):
                    group.append(other_drawing)
                    used.add(j)
            
            if group:
                groups.append(group)
        
        return groups
    
    def _are_drawings_close(self, rect1: fitz.Rect, rect2: fitz.Rect, 
                          threshold: float = 50.0) -> bool:
        """Check if two drawing rectangles are close enough to group"""
        # Calculate distance between centers
        center1_x = (rect1.x0 + rect1.x1) / 2
        center1_y = (rect1.y0 + rect1.y1) / 2
        center2_x = (rect2.x0 + rect2.x1) / 2
        center2_y = (rect2.y0 + rect2.y1) / 2
        
        distance = ((center2_x - center1_x) ** 2 + (center2_y - center1_y) ** 2) ** 0.5
        
        return distance <= threshold
    
    def _calculate_drawings_bbox(self, drawings: List) -> fitz.Rect:
        """Calculate bounding box for a group of drawings"""
        if not drawings:
            return fitz.Rect()
        
        min_x = min_y = float('inf')
        max_x = max_y = float('-inf')
        
        for drawing in drawings:
            rect = drawing.get('rect', fitz.Rect())
            min_x = min(min_x, rect.x0)
            min_y = min(min_y, rect.y0)
            max_x = max(max_x, rect.x1)
            max_y = max(max_y, rect.y1)
        
        return fitz.Rect(min_x, min_y, max_x, max_y)
    
    def _extract_vector_context(self, page_text: str, bbox: fitz.Rect) -> Dict[str, str]:
        """Extract context for vector graphics"""
        # Simplified context extraction for vector graphics
        context = {
            'before': '',
            'after': '',
            'section': '',
            'caption': ''
        }
        
        if page_text:
            # Look for captions
            caption = self._find_caption_in_text(page_text)
            if caption:
                context['caption'] = caption
            
            # Get surrounding text (simplified)
            text_lines = [line.strip() for line in page_text.split('\n') if line.strip()]
            if text_lines:
                context['before'] = ' '.join(text_lines[:len(text_lines)//2])[-300:]
                context['after'] = ' '.join(text_lines[len(text_lines)//2:])[:300]
        
        return context
    
    def _add_captions_and_context(self, images: List[Dict[str, Any]], 
                                pdf_path: Path) -> List[Dict[str, Any]]:
        """Post-process images to improve captions and context"""
        try:
            # Re-open PDF to extract text more comprehensively
            doc = fitz.open(str(pdf_path))
            
            # Extract all text from PDF
            full_text = []
            for page_num in range(len(doc)):
                page = doc[page_num]
                page_text = page.get_text()
                full_text.append((page_num, page_text))
            
            doc.close()
            
            # Improve captions for each image
            for img in images:
                page_num = img.get('source_page', 1) - 1
                
                # Get text from current page and surrounding pages
                text_context = ""
                for i in range(max(0, page_num - 1), min(len(full_text), page_num + 2)):
                    text_context += full_text[i][1] + "\n"
                
                # Try to find better caption
                better_caption = self._find_detailed_caption(
                    text_context, img.get('type', 'figure')
                )
                
                if better_caption and len(better_caption) > len(img.get('caption', '')):
                    img['caption'] = better_caption
                
                # Improve context
                if not img.get('context_before') and not img.get('context_after'):
                    lines = [line.strip() for line in text_context.split('\n') if line.strip()]
                    if lines:
                        mid = len(lines) // 2
                        img['context_before'] = ' '.join(lines[:mid])[-500:]
                        img['context_after'] = ' '.join(lines[mid:])[:500]
            
        except Exception as e:
            logger.error(f"Failed to add captions and context: {e}")
        
        return images
    
    def _find_detailed_caption(self, text: str, image_type: str) -> Optional[str]:
        """Find detailed caption based on image type"""
        # Look for more specific patterns based on image type
        type_patterns = {
            'figure': [
                r'(Figure|Fig\.?)\s+(\d+[\.\w]*)[:\-\s]*([^\.]+(?:\.[^\.]+)*\.)',
                r'(Fig\.?)\s+(\d+[\.\w]*)[:\s]*(.{10,200}?)[\.\n]'
            ],
            'table': [
                r'(Table)\s+(\d+[\.\w]*)[:\-\s]*([^\.]+(?:\.[^\.]+)*\.)',
                r'(Table)\s+(\d+[\.\w]*)[:\s]*(.{10,200}?)[\.\n]'
            ],
            'algorithm': [
                r'(Algorithm)\s+(\d+[\.\w]*)[:\-\s]*([^\.]+(?:\.[^\.]+)*\.)'
            ]
        }
        
        patterns = type_patterns.get(image_type, type_patterns['figure'])
        
        for pattern in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE | re.DOTALL)
            for match in matches:
                caption = match.group(0).strip()
                if len(caption) > 10:  # Meaningful caption
                    return caption
        
        return None
    
    def extract_images_batch(self, pdf_paths: List[Path], 
                           max_workers: int = 2) -> Dict[str, List[Dict[str, Any]]]:
        """
        Extract images from multiple PDF files in parallel
        
        Args:
            pdf_paths: List of PDF file paths
            max_workers: Number of parallel workers
            
        Returns:
            Dictionary mapping PDF path to list of extracted images
        """
        results = {}
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all extraction tasks
            future_to_path = {
                executor.submit(self.extract_images_from_pdf, pdf_path): pdf_path
                for pdf_path in pdf_paths
            }
            
            # Collect results
            for future in as_completed(future_to_path):
                pdf_path = future_to_path[future]
                try:
                    images = future.result()
                    results[str(pdf_path)] = images
                    logger.info(f"Extracted {len(images)} images from {pdf_path}")
                except Exception as e:
                    logger.error(f"Failed to extract images from {pdf_path}: {e}")
                    results[str(pdf_path)] = []
        
        total_images = sum(len(images) for images in results.values())
        logger.info(f"Batch extracted {total_images} images from {len(pdf_paths)} PDFs")
        
        return results
    
    def get_pdf_image_stats(self, pdf_path: Path) -> Dict[str, Any]:
        """Get statistics about images in a PDF without extracting them"""
        if not pdf_path.exists():
            return {}
        
        try:
            doc = fitz.open(str(pdf_path))
            
            stats = {
                'total_pages': len(doc),
                'images_per_page': [],
                'total_images': 0,
                'vector_graphics_pages': 0,
                'image_formats': set(),
                'image_sizes': []
            }
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Count raster images
                image_list = page.get_images(full=True)
                page_image_count = len(image_list)
                stats['images_per_page'].append(page_image_count)
                stats['total_images'] += page_image_count
                
                # Check formats and sizes
                for img_item in image_list:
                    try:
                        xref = img_item[0]
                        img_dict = doc.extract_image(xref)
                        stats['image_formats'].add(img_dict["ext"])
                        stats['image_sizes'].append({
                            'width': img_dict.get("width", 0),
                            'height': img_dict.get("height", 0)
                        })
                    except:
                        pass
                
                # Check for vector graphics
                drawings = page.get_drawings()
                if drawings:
                    stats['vector_graphics_pages'] += 1
            
            doc.close()
            
            # Convert set to list for JSON serialization
            stats['image_formats'] = list(stats['image_formats'])
            
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get PDF image stats: {e}")
            return {}


# Example usage
if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Initialize extractor
    extractor = PDFImageExtractor(min_width=150, min_height=150)
    
    # Test with a sample PDF
    test_pdfs = list(Path("downloads").rglob("*.pdf"))[:3]  # First 3 PDFs
    
    if test_pdfs:
        # Extract from single PDF
        print(f"Testing single PDF extraction: {test_pdfs[0]}")
        images = extractor.extract_images_from_pdf(test_pdfs[0])
        print(f"Extracted {len(images)} images")
        
        # Show first image info
        if images:
            first_img = images[0]
            print(f"First image: {first_img['width']}x{first_img['height']} "
                  f"{first_img['format']} on page {first_img['page_number']}")
            print(f"Caption: {first_img.get('caption', 'No caption')[:100]}")
        
        # Get stats
        stats = extractor.get_pdf_image_stats(test_pdfs[0])
        print(f"PDF stats: {json.dumps(stats, indent=2)}")
        
        # Test batch processing
        if len(test_pdfs) > 1:
            print(f"\nTesting batch extraction with {len(test_pdfs)} PDFs")
            batch_results = extractor.extract_images_batch(test_pdfs)
            for pdf_path, pdf_images in batch_results.items():
                print(f"{Path(pdf_path).name}: {len(pdf_images)} images")
    else:
        print("No PDF files found in downloads directory for testing")