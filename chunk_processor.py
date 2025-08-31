#!/usr/bin/env python3
"""
Chunk Processor - Smart chunking with section boundaries and image context
Phase 8 Implementation: Advanced chunking with document structure awareness
"""

import logging
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class ChunkType(Enum):
    """Types of chunks based on content"""
    TEXT = "text"
    SECTION_HEADER = "section_header"
    ABSTRACT = "abstract"
    INTRODUCTION = "introduction"
    METHODOLOGY = "methodology"
    RESULTS = "results"
    CONCLUSION = "conclusion"
    REFERENCES = "references"
    EQUATION = "equation"
    TABLE = "table"
    FIGURE_CAPTION = "figure_caption"


@dataclass
class ChunkMetadata:
    """Metadata for each chunk"""
    chunk_type: ChunkType
    section_title: Optional[str] = None
    section_level: int = 0
    position_in_section: int = 0
    contains_equations: bool = False
    contains_tables: bool = False
    contains_figures: bool = False
    image_refs: List[Dict[str, Any]] = None
    equation_count: int = 0
    table_count: int = 0
    citation_count: int = 0
    word_count: int = 0
    
    def __post_init__(self):
        if self.image_refs is None:
            self.image_refs = []


@dataclass 
class ProcessedChunk:
    """A processed chunk with metadata"""
    text: str
    metadata: ChunkMetadata
    chunk_id: str
    start_position: int
    end_position: int


class ChunkProcessor:
    """
    Advanced chunk processor that maintains document structure and context
    """
    
    def __init__(self, 
                 chunk_size: int = 1000,
                 overlap: int = 150,
                 respect_boundaries: bool = True):
        """
        Initialize the chunk processor
        
        Args:
            chunk_size: Target size for chunks (in characters)
            overlap: Overlap between consecutive chunks
            respect_boundaries: Whether to respect section boundaries
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.respect_boundaries = respect_boundaries
        
        # Patterns for detecting different content types
        self.section_patterns = [
            r'^#{1,6}\s+(.+)$',  # Markdown headers
            r'^(\d+\.?\s+[A-Z][^.!?]*(?:[.!?]\s*)?)',  # Numbered sections
            r'^([A-Z][A-Z\s]+)$',  # ALL CAPS headers
        ]
        
        self.equation_patterns = [
            r'\$\$[\s\S]*?\$\$',  # Display math
            r'\$[^$]*\$',  # Inline math
            r'\\begin\{equation\}[\s\S]*?\\end\{equation\}',  # LaTeX equations
            r'\\begin\{align\}[\s\S]*?\\end\{align\}',  # LaTeX align
        ]
        
        self.figure_patterns = [
            r'[Ff]ig(?:ure)?\s*\d+[.:]?',
            r'[Tt]able\s*\d+[.:]?',
            r'[Pp]lot\s*\d+[.:]?',
        ]
        
        self.citation_patterns = [
            r'\[[0-9,\s-]+\]',  # [1], [1,2,3], [1-5]
            r'\([A-Za-z]+\s*(?:et\s+al\.)?,?\s*\d{4}\)',  # (Author, 2024)
        ]
        
        # Section type detection
        self.section_type_keywords = {
            ChunkType.ABSTRACT: ['abstract', 'summary'],
            ChunkType.INTRODUCTION: ['introduction', 'intro', 'background'],
            ChunkType.METHODOLOGY: ['method', 'approach', 'algorithm', 'implementation'],
            ChunkType.RESULTS: ['results', 'experiments', 'evaluation', 'findings'],
            ChunkType.CONCLUSION: ['conclusion', 'discussion', 'future work'],
            ChunkType.REFERENCES: ['references', 'bibliography', 'citations']
        }
    
    def process_document(self, 
                        text: str,
                        document_structure: Optional[Dict[str, Any]] = None,
                        images: Optional[List[Dict[str, Any]]] = None) -> List[ProcessedChunk]:
        """
        Process entire document into smart chunks
        
        Args:
            text: Full document text
            document_structure: Document structure from enhanced HTML processor
            images: List of images with metadata
            
        Returns:
            List of processed chunks with metadata
        """
        logger.info(f"Processing document of {len(text)} characters")
        
        if not text.strip():
            return []
        
        # Extract sections if available
        sections = self._extract_sections(text, document_structure)
        
        # Process each section separately if boundary respect is enabled
        if self.respect_boundaries and sections:
            return self._process_with_sections(text, sections, images)
        else:
            return self._process_without_sections(text, images)
    
    def _extract_sections(self, text: str, document_structure: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract section boundaries from text and structure"""
        sections = []
        
        # Use document structure if available
        if document_structure and document_structure.get('sections'):
            for section in document_structure['sections']:
                sections.append({
                    'title': section.get('title', ''),
                    'level': section.get('level', 1),
                    'position': section.get('position', 0),
                    'start_pos': self._find_section_start(text, section.get('title', '')),
                    'type': self._detect_section_type(section.get('title', ''))
                })
        else:
            # Fallback: detect sections from text patterns
            sections = self._detect_sections_from_text(text)
        
        # Sort by start position and fill in end positions
        sections.sort(key=lambda x: x.get('start_pos', 0))
        for i, section in enumerate(sections):
            if i < len(sections) - 1:
                section['end_pos'] = sections[i + 1]['start_pos']
            else:
                section['end_pos'] = len(text)
        
        return sections
    
    def _find_section_start(self, text: str, section_title: str) -> int:
        """Find the start position of a section in the text"""
        if not section_title:
            return 0
        
        # Look for the section title in the text
        pattern = re.escape(section_title.strip())
        match = re.search(pattern, text, re.IGNORECASE)
        
        if match:
            return match.start()
        return 0
    
    def _detect_section_type(self, title: str) -> ChunkType:
        """Detect section type based on title"""
        title_lower = title.lower().strip()
        
        for section_type, keywords in self.section_type_keywords.items():
            for keyword in keywords:
                if keyword in title_lower:
                    return section_type
        
        return ChunkType.TEXT
    
    def _detect_sections_from_text(self, text: str) -> List[Dict[str, Any]]:
        """Detect sections directly from text patterns"""
        sections = []
        lines = text.split('\n')
        
        for i, line in enumerate(lines):
            line_stripped = line.strip()
            if not line_stripped:
                continue
            
            # Check each section pattern
            for pattern in self.section_patterns:
                match = re.match(pattern, line_stripped)
                if match:
                    section_title = match.group(1) if match.groups() else line_stripped
                    start_pos = text.find(line, sum(len(l) + 1 for l in lines[:i]))
                    
                    sections.append({
                        'title': section_title,
                        'level': self._get_header_level(line_stripped),
                        'position': len(sections),
                        'start_pos': max(0, start_pos),
                        'type': self._detect_section_type(section_title)
                    })
                    break
        
        return sections
    
    def _get_header_level(self, line: str) -> int:
        """Determine header level from line format"""
        # Markdown headers
        if line.startswith('#'):
            return len(line) - len(line.lstrip('#'))
        
        # Numbered headers
        if re.match(r'^\d+\.', line):
            dots = line.count('.')
            return min(dots, 6)
        
        # All caps likely a main header
        if line.isupper():
            return 1
        
        return 2  # Default
    
    def _process_with_sections(self, 
                              text: str, 
                              sections: List[Dict[str, Any]], 
                              images: Optional[List[Dict[str, Any]]]) -> List[ProcessedChunk]:
        """Process text while respecting section boundaries"""
        chunks = []
        
        for section in sections:
            start_pos = section.get('start_pos', 0)
            end_pos = section.get('end_pos', len(text))
            section_text = text[start_pos:end_pos].strip()
            
            if not section_text:
                continue
            
            # Process this section
            section_chunks = self._chunk_section(
                section_text, 
                section, 
                images, 
                global_start_pos=start_pos
            )
            chunks.extend(section_chunks)
        
        return chunks
    
    def _process_without_sections(self, 
                                 text: str, 
                                 images: Optional[List[Dict[str, Any]]]) -> List[ProcessedChunk]:
        """Process text without section boundaries"""
        chunks = []
        current_pos = 0
        chunk_id = 0
        
        while current_pos < len(text):
            # Find next chunk boundary
            end_pos = min(current_pos + self.chunk_size, len(text))
            
            # Try to find a good break point
            if end_pos < len(text):
                end_pos = self._find_break_point(text, current_pos, end_pos)
            
            chunk_text = text[current_pos:end_pos].strip()
            
            if chunk_text:
                metadata = self._analyze_chunk_content(chunk_text, images)
                
                chunk = ProcessedChunk(
                    text=chunk_text,
                    metadata=metadata,
                    chunk_id=f"chunk_{chunk_id}",
                    start_position=current_pos,
                    end_position=end_pos
                )
                chunks.append(chunk)
                chunk_id += 1
            
            # Move to next chunk with overlap
            current_pos = max(current_pos + 1, end_pos - self.overlap)
        
        return chunks
    
    def _chunk_section(self, 
                      section_text: str, 
                      section: Dict[str, Any], 
                      images: Optional[List[Dict[str, Any]]],
                      global_start_pos: int = 0) -> List[ProcessedChunk]:
        """Chunk a single section while preserving context"""
        chunks = []
        
        if len(section_text) <= self.chunk_size:
            # Section fits in one chunk
            metadata = self._analyze_chunk_content(section_text, images)
            metadata.section_title = section.get('title')
            metadata.section_level = section.get('level', 0)
            metadata.chunk_type = section.get('type', ChunkType.TEXT)
            metadata.position_in_section = 0
            
            chunk = ProcessedChunk(
                text=section_text,
                metadata=metadata,
                chunk_id=f"section_{section.get('position', 0)}_chunk_0",
                start_position=global_start_pos,
                end_position=global_start_pos + len(section_text)
            )
            chunks.append(chunk)
        else:
            # Split section into multiple chunks
            current_pos = 0
            chunk_in_section = 0
            
            while current_pos < len(section_text):
                end_pos = min(current_pos + self.chunk_size, len(section_text))
                
                # Find good break point
                if end_pos < len(section_text):
                    end_pos = self._find_break_point(section_text, current_pos, end_pos)
                
                chunk_text = section_text[current_pos:end_pos].strip()
                
                if chunk_text:
                    metadata = self._analyze_chunk_content(chunk_text, images)
                    metadata.section_title = section.get('title')
                    metadata.section_level = section.get('level', 0)
                    metadata.chunk_type = section.get('type', ChunkType.TEXT)
                    metadata.position_in_section = chunk_in_section
                    
                    chunk = ProcessedChunk(
                        text=chunk_text,
                        metadata=metadata,
                        chunk_id=f"section_{section.get('position', 0)}_chunk_{chunk_in_section}",
                        start_position=global_start_pos + current_pos,
                        end_position=global_start_pos + end_pos
                    )
                    chunks.append(chunk)
                    chunk_in_section += 1
                
                current_pos = max(current_pos + 1, end_pos - self.overlap)
        
        return chunks
    
    def _find_break_point(self, text: str, start: int, target_end: int) -> int:
        """Find the best break point for chunking"""
        # Look for sentence endings first
        sentence_endings = ['. ', '! ', '? ', '.\n', '!\n', '?\n']
        
        # Search backwards from target_end for sentence boundaries
        search_start = max(start, target_end - 200)
        
        for i in range(target_end - 1, search_start - 1, -1):
            if i + 2 < len(text):
                two_char = text[i:i+2]
                if two_char in sentence_endings:
                    return i + 1
        
        # Look for paragraph breaks
        for i in range(target_end - 1, search_start - 1, -1):
            if text[i] == '\n' and i + 1 < len(text) and text[i + 1] == '\n':
                return i
        
        # Look for single newlines
        for i in range(target_end - 1, search_start - 1, -1):
            if text[i] == '\n':
                return i
        
        # Fallback to word boundaries
        for i in range(target_end - 1, search_start - 1, -1):
            if text[i].isspace():
                return i
        
        return target_end
    
    def _analyze_chunk_content(self, chunk_text: str, images: Optional[List[Dict[str, Any]]]) -> ChunkMetadata:
        """Analyze chunk content to extract metadata"""
        
        # Count equations
        equation_count = 0
        for pattern in self.equation_patterns:
            equation_count += len(re.findall(pattern, chunk_text))
        
        # Count figure/table references  
        figure_refs = []
        for pattern in self.figure_patterns:
            matches = re.finditer(pattern, chunk_text, re.IGNORECASE)
            for match in matches:
                figure_refs.append({
                    'text': match.group(0),
                    'position': match.start(),
                    'type': 'figure' if 'fig' in match.group(0).lower() else 'table'
                })
        
        # Count citations
        citation_count = 0
        for pattern in self.citation_patterns:
            citation_count += len(re.findall(pattern, chunk_text))
        
        # Link to relevant images
        linked_images = []
        if images and figure_refs:
            for ref in figure_refs:
                ref_text = ref['text'].lower()
                for img in images:
                    if img.get('caption'):
                        caption_lower = img['caption'].lower()
                        # Simple matching - could be made more sophisticated
                        if any(word in caption_lower for word in ref_text.split()):
                            linked_images.append({
                                'reference': ref,
                                'image': img
                            })
        
        # Determine chunk type based on content
        chunk_type = ChunkType.TEXT
        text_lower = chunk_text.lower()
        
        if equation_count > 2:
            chunk_type = ChunkType.EQUATION
        elif len(figure_refs) > 1:
            chunk_type = ChunkType.FIGURE_CAPTION
        elif any(keyword in text_lower for keyword in ['abstract', 'summary']):
            chunk_type = ChunkType.ABSTRACT
        
        metadata = ChunkMetadata(
            chunk_type=chunk_type,
            contains_equations=equation_count > 0,
            contains_tables='table' in text_lower,
            contains_figures='figure' in text_lower or 'fig.' in text_lower,
            image_refs=linked_images,
            equation_count=equation_count,
            citation_count=citation_count,
            word_count=len(chunk_text.split())
        )
        
        return metadata
    
    def get_chunk_relationships(self, chunks: List[ProcessedChunk]) -> Dict[str, Dict[str, List[str]]]:
        """
        Build relationships between chunks (predecessors, successors, related chunks)
        
        Args:
            chunks: List of processed chunks
            
        Returns:
            Dictionary mapping chunk IDs to their relationships
        """
        relationships = {}
        
        for i, chunk in enumerate(chunks):
            chunk_id = chunk.chunk_id
            relationships[chunk_id] = {
                'predecessors': [],
                'successors': [],
                'same_section': [],
                'image_related': []
            }
            
            # Direct predecessors/successors
            if i > 0:
                relationships[chunk_id]['predecessors'].append(chunks[i-1].chunk_id)
            if i < len(chunks) - 1:
                relationships[chunk_id]['successors'].append(chunks[i+1].chunk_id)
            
            # Same section chunks
            for other_chunk in chunks:
                if (other_chunk.chunk_id != chunk_id and
                    other_chunk.metadata.section_title == chunk.metadata.section_title and
                    chunk.metadata.section_title is not None):
                    relationships[chunk_id]['same_section'].append(other_chunk.chunk_id)
            
            # Image-related chunks
            if chunk.metadata.image_refs:
                chunk_images = {img['image']['url'] for img in chunk.metadata.image_refs if 'image' in img}
                for other_chunk in chunks:
                    if other_chunk.chunk_id != chunk_id and other_chunk.metadata.image_refs:
                        other_images = {img['image']['url'] for img in other_chunk.metadata.image_refs if 'image' in img}
                        if chunk_images & other_images:  # Intersection
                            relationships[chunk_id]['image_related'].append(other_chunk.chunk_id)
        
        return relationships
    
    def get_processing_stats(self, chunks: List[ProcessedChunk]) -> Dict[str, Any]:
        """Get statistics about the chunking process"""
        
        if not chunks:
            return {}
        
        total_chunks = len(chunks)
        total_chars = sum(len(chunk.text) for chunk in chunks)
        
        # Count by type
        type_counts = {}
        for chunk in chunks:
            chunk_type = chunk.metadata.chunk_type.value
            type_counts[chunk_type] = type_counts.get(chunk_type, 0) + 1
        
        # Count chunks with special content
        chunks_with_equations = sum(1 for c in chunks if c.metadata.contains_equations)
        chunks_with_figures = sum(1 for c in chunks if c.metadata.contains_figures)
        chunks_with_tables = sum(1 for c in chunks if c.metadata.contains_tables)
        chunks_with_images = sum(1 for c in chunks if c.metadata.image_refs)
        
        # Section statistics
        sections = set(c.metadata.section_title for c in chunks if c.metadata.section_title)
        
        stats = {
            'total_chunks': total_chunks,
            'total_characters': total_chars,
            'avg_chunk_length': round(total_chars / total_chunks, 2) if total_chunks > 0 else 0,
            'chunk_types': type_counts,
            'chunks_with_equations': chunks_with_equations,
            'chunks_with_figures': chunks_with_figures,
            'chunks_with_tables': chunks_with_tables,
            'chunks_with_images': chunks_with_images,
            'unique_sections': len(sections),
            'section_titles': list(sections)
        }
        
        return stats


# Example usage and testing
if __name__ == "__main__":
    # Simple test
    processor = ChunkProcessor(chunk_size=500, overlap=50)
    
    sample_text = """
    # Introduction
    
    This paper presents a novel approach to machine learning. The method builds on previous work
    by Smith et al. (2023) and extends it with new techniques.
    
    ## Methodology
    
    Our approach consists of three main steps. First, we collect data using the protocol described
    in Figure 1. The data collection process follows standard procedures.
    
    The mathematical formulation is given by:
    $$E = mc^2$$
    
    This equation shows the relationship between energy and mass.
    
    ## Results
    
    Table 1 shows our experimental results. The performance improvements are significant compared
    to baseline methods [1, 2, 3].
    
    Figure 2 illustrates the learning curves obtained during training.
    """
    
    # Mock document structure
    document_structure = {
        'sections': [
            {'title': 'Introduction', 'level': 1, 'position': 0},
            {'title': 'Methodology', 'level': 2, 'position': 1},
            {'title': 'Results', 'level': 2, 'position': 2}
        ]
    }
    
    # Mock images
    images = [
        {
            'url': 'figure1.png',
            'caption': 'Figure 1: Data collection protocol',
            'type': 'figure'
        },
        {
            'url': 'figure2.png', 
            'caption': 'Figure 2: Learning curves during training',
            'type': 'plot'
        }
    ]
    
    chunks = processor.process_document(sample_text, document_structure, images)
    
    print(f"Generated {len(chunks)} chunks:")
    for chunk in chunks:
        print(f"\nChunk ID: {chunk.chunk_id}")
        print(f"Type: {chunk.metadata.chunk_type.value}")
        print(f"Section: {chunk.metadata.section_title}")
        print(f"Length: {len(chunk.text)} chars")
        print(f"Equations: {chunk.metadata.equation_count}")
        print(f"Image refs: {len(chunk.metadata.image_refs)}")
        print(f"Text preview: {chunk.text[:100]}...")
    
    # Get processing stats
    stats = processor.get_processing_stats(chunks)
    print(f"\nProcessing stats: {stats}")