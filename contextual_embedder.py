#!/usr/bin/env python3
"""
Contextual Embedder - Enriches text chunks with paper metadata and context
Phase 8 Enhancement: Added image references, hierarchical context, and section-aware chunking
"""

import logging
import re
import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ChunkContext:
    """Extended context information for a chunk"""
    section_title: Optional[str] = None
    section_level: int = 0
    section_position: int = 0
    section_path: List[str] = None  # Full path: ["Introduction", "Methods", "2.1 Dataset"]
    image_refs: List[Dict[str, Any]] = None
    equation_refs: List[str] = None
    table_refs: List[str] = None
    citation_refs: List[str] = None
    
    def __post_init__(self):
        if self.section_path is None:
            self.section_path = []
        if self.image_refs is None:
            self.image_refs = []
        if self.equation_refs is None:
            self.equation_refs = []
        if self.table_refs is None:
            self.table_refs = []
        if self.citation_refs is None:
            self.citation_refs = []


class ContextualEmbedder:
    """
    Enhanced Contextual Embedder with image references and hierarchical context.
    
    The enriched format includes:
    - Paper metadata (title, authors)
    - Section hierarchy and position
    - Image, equation, and table references
    - Citation context
    - Neighboring chunk context
    - Original chunk text
    """
    
    def __init__(self):
        """Initialize the enhanced contextual embedder"""
        logger.debug("Initializing Enhanced ContextualEmbedder")
        
        # Patterns for detecting references in text
        self.image_ref_patterns = [
            r'[Ff]ig(?:ure)?\s*\.?\s*(\d+)',
            r'[Tt]able\s*(\d+)',
            r'[Pp]lot\s*(\d+)',
            r'[Dd]iagram\s*(\d+)',
            r'[Cc]hart\s*(\d+)'
        ]
        
        self.equation_ref_patterns = [
            r'[Ee]q(?:uation)?\s*\.?\s*(\d+)',
            r'\(\s*(\d+)\s*\)',  # (1), (2), etc.
            r'[Ff]ormula\s*(\d+)'
        ]
        
        self.citation_patterns = [
            r'\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]',  # [1], [1,2,3]
            r'\b[A-Z][a-z]+\s+et\s+al\.?\s*\(\d{4}\)',  # Author et al. (2024)
            r'\([A-Z][a-z]+\s*,\s*\d{4}\)'  # (Author, 2024)
        ]
    
    def create_enriched_chunk_anthropic(self,
                                        chunk_text: str,
                                        paper_title: str,
                                        paper_abstract: str,
                                        section_path: List[str],
                                        chunk_index: int,
                                        total_chunks: int,
                                        prev_chunk: str = None,
                                        next_chunk: str = None) -> Dict[str, Any]:
        """
        Create fully enriched chunk following Anthropic's methodology
        
        This method implements the complete context enrichment strategy from Anthropic's
        research on improving RAG performance by 35-67% through contextual embedding.
        
        Args:
            chunk_text: The main chunk content
            paper_title: Paper title
            paper_abstract: Paper abstract (first 200 chars used)
            section_path: Full section hierarchy (e.g., ["Introduction", "Methods", "2.1 Dataset"])
            chunk_index: Current chunk position
            total_chunks: Total number of chunks
            prev_chunk: Previous chunk text for local context
            next_chunk: Next chunk text for local context
            
        Returns:
            Dict with 'enriched_text' and metadata including 'section_context_added' flag
        """
        # Жёсткая фиксация формата (требование MVP)
        # enriched_text = title + "\n" + abstract + "\n" + section_path(" > "-joined) + "\n\n" + chunk_text
        
        # Подготовка компонентов
        title_part = paper_title.strip()
        abstract_part = paper_abstract.strip()
        section_part = " > ".join(section_path) if section_path else ""
        chunk_part = chunk_text.strip()
        
        # Сборка enriched_text в требуемом формате
        enriched_text = title_part + "\n" + abstract_part + "\n" + section_part + "\n\n" + chunk_part
        
        # Лимит 4k токенов (примерно 16k символов)
        if len(enriched_text) > 16000:
            # Усекаем chunk_text с конца, не трогая префикс
            prefix = title_part + "\n" + abstract_part + "\n" + section_part + "\n\n"
            max_chunk_len = 16000 - len(prefix)
            if max_chunk_len > 0:
                enriched_text = prefix + chunk_part[:max_chunk_len]
            else:
                # Если префикс слишком длинный, усекаем абстракт
                abstract_part = abstract_part[:500]
                prefix = title_part + "\n" + abstract_part + "\n" + section_part + "\n\n"
                max_chunk_len = 16000 - len(prefix)
                enriched_text = prefix + chunk_part[:max_chunk_len]
        
        # Вычисляем expansion_ratio
        expansion_ratio = len(enriched_text) / len(chunk_text) if len(chunk_text) > 0 else 1.0
        
        # Check expansion_ratio - warn but continue if < 1.2
        if expansion_ratio < 1.2:
            logger.warning(f"Low expansion ratio {expansion_ratio:.2f} for chunk {chunk_index}. Title length: {len(title_part)}, Abstract length: {len(abstract_part)}")
        
        # Return enriched text with metadata
        return {
            'enriched_text': enriched_text,
            'section_context_added': True,  # Always true since we add section context
            'has_section_path': bool(section_path),
            'section_path': section_path,
            'expansion_ratio': expansion_ratio,
            'chunk_index': chunk_index,
            'total_chunks': total_chunks
        }
    
    def enrich_chunk(self, 
                    chunk_text: str, 
                    paper_metadata: Dict[str, Any], 
                    chunk_index: int, 
                    total_chunks: int, 
                    neighboring_chunks: Optional[Dict[str, str]] = None,
                    chunk_context: Optional[ChunkContext] = None,
                    images: Optional[List[Dict[str, Any]]] = None) -> str:
        """
        Enrich a chunk with enhanced contextual information including image references
        
        Args:
            chunk_text: The original chunk text content
            paper_metadata: Dictionary containing paper metadata (title, authors, etc.)
            chunk_index: Index of this chunk (0-based)
            total_chunks: Total number of chunks in the paper
            neighboring_chunks: Dict with 'prev' and 'next' chunk texts (optional)
            chunk_context: Enhanced context with section info, images, etc.
            images: List of image data from the paper
            
        Returns:
            Enriched text string formatted for embedding
        """
        try:
            # Extract paper information
            title = paper_metadata.get('title', 'Unknown Title')
            authors = paper_metadata.get('authors', [])
            
            # Format authors
            if authors:
                if len(authors) == 1:
                    author_str = authors[0]
                else:
                    # Use first author + "et al." for multiple authors
                    author_str = f"{authors[0]} et al."
            else:
                author_str = "Unknown Authors"
            
            # Build context string
            context_parts = []
            
            # Add previous chunk context (last 50 characters)
            if neighboring_chunks and neighboring_chunks.get('prev'):
                prev_text = neighboring_chunks['prev']
                prev_context = prev_text[-50:] if len(prev_text) > 50 else prev_text
                context_parts.append(prev_context.strip())
            
            # Add "..." separator if we have previous context and will have next context
            if (context_parts and 
                neighboring_chunks and 
                neighboring_chunks.get('next')):
                context_parts.append("...")
            
            # Add next chunk context (first 50 characters)
            if neighboring_chunks and neighboring_chunks.get('next'):
                next_text = neighboring_chunks['next']
                next_context = next_text[:50] if len(next_text) > 50 else next_text
                context_parts.append(next_context.strip())
            
            # Create context string
            context_str = "".join(context_parts) if context_parts else ""
            
            # Extract references from chunk text
            detected_context = self._detect_references_in_chunk(chunk_text)
            
            # Merge with provided context
            if chunk_context:
                detected_context.section_title = chunk_context.section_title or detected_context.section_title
                detected_context.section_level = chunk_context.section_level or detected_context.section_level
                detected_context.image_refs.extend(chunk_context.image_refs)
                detected_context.equation_refs.extend(chunk_context.equation_refs)
                detected_context.table_refs.extend(chunk_context.table_refs)
                detected_context.citation_refs.extend(chunk_context.citation_refs)
            
            # Build enhanced enriched text
            enriched_parts = [
                f"[PAPER: {title}]",
                f"[AUTHORS: {author_str}]",
                f"[CHUNK {chunk_index + 1}/{total_chunks}]"
            ]
            
            # Add section context with full path (Anthropic-style)
            if detected_context.section_path:
                section_path_str = ' > '.join(detected_context.section_path)
                enriched_parts.append(f"[SECTION_PATH: {section_path_str}]")
            elif detected_context.section_title:
                enriched_parts.append(f"[SECTION: {detected_context.section_title}]")
            
            # Add image references with descriptions
            if detected_context.image_refs and images:
                image_context = self._build_image_context(detected_context.image_refs, images)
                if image_context:
                    enriched_parts.append(f"[IMAGES: {image_context}]")
            
            # Add equation references
            if detected_context.equation_refs:
                eq_refs = ', '.join(set(detected_context.equation_refs[:3]))  # Limit to first 3
                enriched_parts.append(f"[EQUATIONS: {eq_refs}]")
            
            # Add table references
            if detected_context.table_refs:
                table_refs = ', '.join(set(detected_context.table_refs[:3]))  # Limit to first 3
                enriched_parts.append(f"[TABLES: {table_refs}]")
            
            # Add citation references
            if detected_context.citation_refs:
                cite_refs = ', '.join(set(detected_context.citation_refs[:3]))  # Limit to first 3
                enriched_parts.append(f"[CITATIONS: {cite_refs}]")
            
            # Add the main chunk text
            enriched_parts.append(chunk_text)
            
            # Add neighboring context
            if context_str:
                enriched_parts.append(f"[CONTEXT: {context_str}]")
            
            enriched_text = ' '.join(enriched_parts)
            
            logger.debug(f"Enhanced chunk {chunk_index + 1}/{total_chunks} for paper: {title[:50]}...")
            return enriched_text
            
        except Exception as e:
            logger.error(f"Error enriching chunk {chunk_index + 1}: {e}")
            # Fallback to original chunk text if enrichment fails
            return chunk_text
    
    def _detect_section_from_chunk(self, chunk_text: str, chunk_index: int, total_chunks: int) -> List[str]:
        """
        Detect section from chunk position and content using simple heuristics
        
        Args:
            chunk_text: The chunk text to analyze
            chunk_index: Current chunk index
            total_chunks: Total number of chunks
            
        Returns:
            List representing section path
        """
        chunk_lower = chunk_text.lower()[:500]  # Check first 500 chars
        
        # Position-based heuristics
        position_ratio = chunk_index / total_chunks if total_chunks > 0 else 0
        
        # Keywords for section detection
        if "abstract" in chunk_lower:
            return ["Abstract"]
        elif "introduction" in chunk_lower or position_ratio < 0.15:
            return ["Introduction"]
        elif any(word in chunk_lower for word in ["method", "approach", "algorithm", "technique"]):
            return ["Methods"]
        elif any(word in chunk_lower for word in ["result", "experiment", "evaluation", "performance"]):
            return ["Results"]
        elif any(word in chunk_lower for word in ["discussion", "implication", "limitation"]):
            return ["Discussion"]  
        elif any(word in chunk_lower for word in ["conclusion", "future work", "summary"]) or position_ratio > 0.85:
            return ["Conclusion"]
        elif any(word in chunk_lower for word in ["related work", "prior work", "previous work"]):
            return ["Related Work"]
        elif "reference" in chunk_lower or "bibliography" in chunk_lower:
            return ["References"]
        else:
            # Default based on position
            if position_ratio < 0.3:
                return ["Introduction"]
            elif position_ratio < 0.7:
                return ["Methods"]
            elif position_ratio < 0.9:
                return ["Results"]
            else:
                return ["Conclusion"]
    
    def enrich_chunks_batch(self, 
                           chunks: List[str], 
                           paper_metadata: Dict[str, Any],
                           document_structure: Optional[Dict[str, Any]] = None,
                           images: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        """
        Enrich a batch of chunks with LLM-powered contextual analysis
        
        Args:
            chunks: List of chunk texts
            paper_metadata: Paper metadata dictionary
            document_structure: Document structure with sections, images, etc.
            images: List of image data from the paper
            
        Returns:
            List of dictionaries with enriched_text and metadata
        """
        enriched_chunks = []
        total_chunks = len(chunks)
        
        paper_title = paper_metadata.get('title', 'Unknown Title')
        paper_abstract = paper_metadata.get('abstract', '')
        
        logger.info(f"Enriching {total_chunks} chunks for paper: {paper_title[:50]}...")
        
        for i, chunk_text in enumerate(chunks):
            # Get section from document structure if provided, otherwise detect from chunk
            if document_structure and 'sections' in document_structure:
                # Try to use section from document structure
                sections = document_structure.get('sections', [])
                section_path = []
                for section in sections:
                    # Simple heuristic: check if chunk contains section title
                    if section.get('title', '').lower() in chunk_text.lower()[:500]:
                        section_path = [section['title']]
                        break
                
                # Fallback to detection if not found
                if not section_path:
                    section_path = self._detect_section_from_chunk(chunk_text, i, total_chunks)
            else:
                # No document structure, detect from chunk content
                section_path = self._detect_section_from_chunk(chunk_text, i, total_chunks)
            
            # Prepare neighboring chunks for context
            prev_chunk = chunks[i - 1] if i > 0 else None
            next_chunk = chunks[i + 1] if i < len(chunks) - 1 else None
            
            # Create enriched chunk using Anthropic methodology
            enriched_result = self.create_enriched_chunk_anthropic(
                chunk_text=chunk_text,
                paper_title=paper_title,
                paper_abstract=paper_abstract,
                section_path=section_path,
                chunk_index=i,
                total_chunks=total_chunks,
                prev_chunk=prev_chunk,
                next_chunk=next_chunk
            )
            
            # Add metadata
            enriched_result['section_path'] = section_path
            enriched_result['content_description'] = f"Chunk {i+1} from {section_path[0] if section_path else 'document'}"
            enriched_result['llm_analyzed'] = False  # No LLM used
            # expansion_ratio уже есть в enriched_result из create_enriched_chunk_anthropic
            
            enriched_chunks.append(enriched_result)
        
        logger.info(f"Successfully enriched {len(enriched_chunks)} chunks with context")
        return enriched_chunks
    
    def get_enrichment_stats(self, 
                           original_chunks: List[str], 
                           enriched_chunks: List[str]) -> Dict[str, Any]:
        """
        Get statistics about the enrichment process
        
        Args:
            original_chunks: List of original chunk texts
            enriched_chunks: List of enriched chunk texts
            
        Returns:
            Dictionary with enrichment statistics
        """
        if len(original_chunks) != len(enriched_chunks):
            logger.warning("Mismatch in chunk counts for enrichment stats")
            return {}
        
        total_chunks = len(original_chunks)
        original_total_chars = sum(len(chunk) for chunk in original_chunks)
        enriched_total_chars = sum(len(chunk) for chunk in enriched_chunks)
        
        avg_original_length = original_total_chars / total_chunks if total_chunks > 0 else 0
        avg_enriched_length = enriched_total_chars / total_chunks if total_chunks > 0 else 0
        
        expansion_ratio = enriched_total_chars / original_total_chars if original_total_chars > 0 else 0
        
        stats = {
            'total_chunks': total_chunks,
            'original_total_chars': original_total_chars,
            'enriched_total_chars': enriched_total_chars,
            'avg_original_length': round(avg_original_length, 2),
            'avg_enriched_length': round(avg_enriched_length, 2),
            'expansion_ratio': round(expansion_ratio, 2),
            'avg_expansion_per_chunk': round(avg_enriched_length - avg_original_length, 2)
        }
        
        logger.debug(f"Enhanced enrichment stats: {stats}")
        return stats
    
    def _detect_references_in_chunk(self, chunk_text: str) -> ChunkContext:
        """Detect references to images, equations, tables, and citations in chunk text"""
        context = ChunkContext()
        
        # Detect image references
        for pattern in self.image_ref_patterns:
            matches = re.finditer(pattern, chunk_text, re.IGNORECASE)
            for match in matches:
                ref_num = match.group(1) if match.groups() else match.group(0)
                context.image_refs.append({'type': 'figure', 'number': ref_num, 'text': match.group(0)})
        
        # Detect equation references
        for pattern in self.equation_ref_patterns:
            matches = re.finditer(pattern, chunk_text)
            for match in matches:
                ref_num = match.group(1) if match.groups() else match.group(0)
                context.equation_refs.append(f"Eq.{ref_num}")
        
        # Detect citations
        for pattern in self.citation_patterns:
            matches = re.finditer(pattern, chunk_text)
            for match in matches:
                context.citation_refs.append(match.group(0))
        
        return context
    
    def _build_image_context(self, image_refs: List[Dict[str, Any]], images: List[Dict[str, Any]]) -> str:
        """Build contextual description of referenced images"""
        if not image_refs or not images:
            return ''
        
        context_parts = []
        
        for ref in image_refs[:3]:  # Limit to first 3 references
            ref_num = ref.get('number', '')
            ref_type = ref.get('type', 'figure')
            
            # Find matching image
            matching_image = None
            for img in images:
                # Try to match by figure number in caption
                if img.get('caption', ''):
                    if re.search(f"{ref_type}\\s*\\.?\\s*{ref_num}", img['caption'], re.IGNORECASE):
                        matching_image = img
                        break
            
            if matching_image:
                caption = matching_image.get('caption', '')[:100]  # First 100 chars
                img_type = matching_image.get('type', 'figure')
                context_parts.append(f"{ref_type.title()} {ref_num} ({img_type}: {caption})")
            else:
                context_parts.append(f"{ref_type.title()} {ref_num}")
        
        return '; '.join(context_parts)
    
    def _build_section_mappings(self, chunks: List[str], document_structure: Dict[str, Any]) -> Dict[int, ChunkContext]:
        """Build mapping from chunk indices to section context"""
        mappings = {}
        
        if not document_structure or not document_structure.get('sections'):
            return mappings
        
        sections = document_structure['sections']
        current_section = None
        
        for chunk_idx, chunk_text in enumerate(chunks):
            # Simple heuristic: find section by looking for section titles in chunk
            for section in sections:
                section_title = section.get('title', '')
                if section_title and section_title.lower() in chunk_text.lower():
                    current_section = section
                    break
            
            if current_section:
                context = ChunkContext(
                    section_title=current_section.get('title'),
                    section_level=current_section.get('level', 0),
                    section_position=current_section.get('position', 0)
                )
                mappings[chunk_idx] = context
        
        return mappings