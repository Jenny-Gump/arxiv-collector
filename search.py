#!/usr/bin/env python3
"""
ArXiv Collector - Advanced Search Module
Full-featured search using all Qdrant capabilities: hybrid search, reranking, filters
"""

import os
import sys
import argparse
import json
import logging
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np
from pathlib import Path
import time
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich.progress import Progress, SpinnerColumn, TextColumn

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Rich console for beautiful output
console = Console()

@dataclass
class SearchConfig:
    """Configuration for advanced search parameters"""
    # Basic parameters
    query: str
    limit: int = 10
    
    # Hybrid search parameters
    use_hybrid: bool = False
    dense_weight: float = 0.7
    sparse_weight: float = 0.3
    hybrid_mode: str = "weighted"  # "weighted" or "rrf"
    
    # Filters
    categories: List[str] = field(default_factory=list)
    authors: List[str] = field(default_factory=list)
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    score_threshold: float = 0.0
    
    # Reranking
    use_rerank: bool = False
    rerank_top_k: int = 50
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    
    # Image display
    show_images: bool = True
    max_images_per_chunk: int = 5
    image_display: str = "links"  # "links" or "inline"
    
    # Export options
    export_format: Optional[str] = None  # "json", "markdown", "html"
    export_file: Optional[str] = None
    
    # Debug options
    explain: bool = False
    debug: bool = False
    benchmark: bool = False


@dataclass
class SearchResult:
    """Enhanced search result with all metadata"""
    arxiv_id: str
    chunk_text: str
    chunk_index: int
    score: float
    rerank_score: Optional[float] = None
    title: Optional[str] = None
    authors: List[str] = field(default_factory=list)
    categories: List[str] = field(default_factory=list)
    published_date: Optional[str] = None
    images: List[Dict[str, Any]] = field(default_factory=list)
    debug_info: Dict[str, Any] = field(default_factory=dict)


class AdvancedSearcher:
    """Advanced search engine using all Qdrant capabilities"""
    
    def __init__(self):
        """Initialize the advanced searcher with all components"""
        try:
            # Import required components
            from qdrant_manager import QdrantManager
            from postgres_manager import PostgresManager
            from image_search_system import ImageSearchSystem
            
            # Initialize components
            self.qdrant = QdrantManager()
            self.postgres = PostgresManager()
            self.image_system = ImageSearchSystem(self.postgres, self.qdrant)
            
            # BGE-M3 model for embeddings
            self.bge_model = None
            self.reranker = None
            self.use_flag_embedding = False
            
            logger.info("✅ Advanced Searcher initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Advanced Searcher: {e}")
            raise
    
    def _load_bge_model(self):
        """Lazy load BGE-M3 model"""
        if self.bge_model is None:
            console.print("[yellow]Loading BGE-M3 model...[/yellow]")
            try:
                from FlagEmbedding import BGEM3FlagModel
                self.bge_model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
                self.use_flag_embedding = True
                console.print("[green]✅ BGE-M3 model loaded (FlagEmbedding)[/green]")
            except ImportError:
                # Fallback to sentence-transformers
                from sentence_transformers import SentenceTransformer
                self.bge_model = SentenceTransformer('BAAI/bge-m3')
                self.use_flag_embedding = False
                console.print("[yellow]⚠️  Using sentence-transformers (no sparse vectors)[/yellow]")
    
    def _load_reranker(self, model_name: str):
        """Lazy load reranker model"""
        if self.reranker is None:
            console.print(f"[yellow]Loading reranker: {model_name}...[/yellow]")
            try:
                from reranker import BGEReranker
                self.reranker = BGEReranker(model_name=model_name)
                console.print("[green]✅ Reranker loaded successfully[/green]")
                logger.info(f"Reranker {model_name} initialized")
                
                # Test reranker with a simple example
                try:
                    test_pairs = [("test query", "test document")]
                    test_scores = self.reranker.rerank(test_pairs)
                    if test_scores and len(test_scores) > 0:
                        logger.info(f"Reranker test successful, score: {test_scores[0]}")
                    else:
                        logger.warning("Reranker test returned no scores")
                except Exception as test_e:
                    logger.error(f"Reranker test failed: {test_e}")
                    
            except Exception as e:
                logger.error(f"Failed to load reranker: {e}", exc_info=True)
                console.print(f"[red]⚠️  Reranker not available: {e}[/red]")
                self.reranker = None
    
    def generate_vectors(self, query: str, config: SearchConfig) -> Tuple[List[float], Optional[Dict]]:
        """
        Generate dense and sparse vectors for the query
        
        Returns:
            Tuple of (dense_vector, sparse_vector_dict)
        """
        self._load_bge_model()
        
        if config.use_hybrid and hasattr(self, 'use_flag_embedding') and self.use_flag_embedding:
            # Try to get both dense and sparse vectors with FlagEmbedding
            try:
                # FlagEmbedding requires list input for proper processing
                embeddings = self.bge_model.encode(
                    [query],  # Must be a list
                    batch_size=1,
                    max_length=512,
                    return_dense=True,
                    return_sparse=True,
                    return_colbert_vecs=False
                )
                
                # Extract dense vector
                dense_vector = None
                if 'dense_vecs' in embeddings:
                    dense_array = embeddings['dense_vecs']
                    # Handle both (1024,) and (1, 1024) shapes
                    if len(dense_array.shape) == 1:
                        dense_vector = dense_array.tolist()
                    else:
                        dense_vector = dense_array[0].flatten().tolist()
                
                # Convert sparse to Qdrant format
                sparse_dict = None
                if 'lexical_weights' in embeddings:
                    lexical = embeddings['lexical_weights']
                    # Handle both single dict and list of dicts
                    if isinstance(lexical, list) and len(lexical) > 0:
                        sparse_data = lexical[0]
                    else:
                        sparse_data = lexical
                    
                    if sparse_data and hasattr(sparse_data, 'items'):
                        # Convert numpy types to Python types
                        indices = []
                        values = []
                        for idx, val in sparse_data.items():
                            indices.append(int(idx))  # Convert string index to int
                            values.append(float(val))  # Convert numpy float to Python float
                        
                        if indices:  # Only create sparse dict if we have data
                            sparse_dict = {
                                'indices': indices,
                                'values': values
                            }
                            logger.debug(f"Generated sparse vector with {len(indices)} non-zero elements")
                
                if dense_vector:
                    logger.debug(f"Generated dense vector with {len(dense_vector)} dimensions")
                    return dense_vector, sparse_dict
                else:
                    logger.warning("Failed to extract dense vector from FlagEmbedding")
                    # Fall through to sentence-transformers
                    
            except Exception as e:
                logger.warning(f"FlagEmbedding failed: {e}, falling back to sentence-transformers")
                # Fall through to dense-only
        
        # Fallback: dense only with sentence-transformers
        try:
            if hasattr(self.bge_model, 'encode'):
                # FlagEmbedding model but using for dense only
                if self.use_flag_embedding:
                    embeddings = self.bge_model.encode(
                        [query],
                        return_dense=True,
                        return_sparse=False,
                        return_colbert_vecs=False
                    )
                    if 'dense_vecs' in embeddings:
                        dense_array = embeddings['dense_vecs']
                        if len(dense_array.shape) == 1:
                            dense_vector = dense_array.tolist()
                        else:
                            dense_vector = dense_array[0].flatten().tolist()
                        return dense_vector, None
                else:
                    # Regular sentence-transformers
                    embeddings = self.bge_model.encode(query, convert_to_tensor=False)
                    if isinstance(embeddings, np.ndarray):
                        dense_vector = embeddings.tolist()
                    else:
                        dense_vector = embeddings
                    return dense_vector, None
        except Exception as e:
            logger.error(f"Failed to generate any vectors: {e}")
            raise ValueError(f"Cannot generate vectors for query: {e}")
    
    def build_filters(self, config: SearchConfig) -> Dict[str, Any]:
        """Build filter conditions for Qdrant search"""
        filters = {}
        
        # Note: qdrant_manager expects 'topics' not 'categories'
        if config.categories:
            filters['topics'] = config.categories
        
        if config.authors:
            filters['authors'] = config.authors
        
        if config.date_from:
            filters['published_after'] = config.date_from
        
        if config.date_to:
            filters['published_before'] = config.date_to
        
        return filters if filters else None
    
    def search(self, config: SearchConfig) -> List[SearchResult]:
        """
        Perform advanced search with all features
        
        Args:
            config: Search configuration
            
        Returns:
            List of SearchResult objects
        """
        start_time = time.time()
        
        # Generate vectors with error handling
        dense_vector = None
        sparse_vector = None
        
        try:
            with console.status("[bold green]Generating query vectors..."):
                dense_vector, sparse_vector = self.generate_vectors(config.query, config)
        except Exception as e:
            console.print(f"[red]Error generating vectors: {e}[/red]")
            raise
        
        # Build filters with error handling
        filters = None
        try:
            filters = self.build_filters(config)
        except Exception as e:
            logger.warning(f"Failed to build filters: {e}")
            console.print("[yellow]Warning: Filters could not be applied[/yellow]")
        
        # Perform search with graceful degradation
        search_results = []
        search_mode = "unknown"
        
        with console.status("[bold green]Searching Qdrant..."):
            # Try hybrid search first if requested
            if config.use_hybrid and sparse_vector:
                try:
                    search_mode = "hybrid"
                    search_results = self.qdrant.search_similar(
                        dense_vector=dense_vector,
                        sparse_vector=sparse_vector,
                        limit=config.rerank_top_k if config.use_rerank else config.limit,
                        score_threshold=config.score_threshold,
                        filter_conditions=filters,
                        hybrid_mode=config.hybrid_mode,
                        dense_weight=config.dense_weight,
                        sparse_weight=config.sparse_weight
                    )
                except Exception as e:
                    logger.warning(f"Hybrid search failed: {e}")
                    console.print("[yellow]Hybrid search failed, falling back to dense-only[/yellow]")
                    search_results = []
            
            # Fallback to dense-only search
            if not search_results and dense_vector:
                try:
                    search_mode = "dense"
                    search_results = self.qdrant.search_similar(
                        query_vector=dense_vector,
                        limit=config.rerank_top_k if config.use_rerank else config.limit,
                        score_threshold=config.score_threshold,
                        filter_conditions=filters
                    )
                except Exception as e:
                    logger.error(f"Dense search also failed: {e}")
                    console.print(f"[red]Search failed: {e}[/red]")
                    return []
        
        # Convert to SearchResult objects
        results = []
        for item in search_results:
            # Get images for chunk if available
            images = []
            if config.show_images and 'postgres_chunk_id' in item:
                chunk_images = self.image_system.get_images_for_chunk(item['postgres_chunk_id'])
                for img in chunk_images[:config.max_images_per_chunk]:
                    images.append({
                        'caption': img.caption,
                        'url': img.yandex_disk_url,
                        'type': img.image_type,
                        'position': img.position
                    })
            
            # Apply quality score weighting if available
            raw_score = item.get('score', 0.0)
            quality_score = item.get('quality_score', 1.0)  # Default to 1.0 if not present
            
            # Penalize bibliography chunks heavily
            chunk_text = item.get('chunk_text', '')
            if chunk_text:
                # Quick check for bibliography patterns
                ref_patterns = [
                    r'\([A-Z][a-z]+(?:\s+et\s+al\.?)?,\s*\d{4}',  # (Author, 2024)
                    r'arXiv:\d{4}\.\d{4,5}',  # arXiv IDs
                    r'doi:\s*10\.\d+/',  # DOIs
                ]
                ref_count = 0
                for pattern in ref_patterns:
                    matches = re.findall(pattern, chunk_text[:500])  # Check first 500 chars
                    ref_count += len(matches)
                
                # If high density of references, heavily penalize
                if ref_count > 3:
                    quality_score *= 0.2
                    logger.debug(f"Penalizing chunk {item.get('chunk_index')} for {ref_count} references")
            
            # Apply quality-weighted scoring
            adjusted_score = raw_score * quality_score
            
            result = SearchResult(
                arxiv_id=item.get('arxiv_id', ''),
                chunk_text=chunk_text,
                chunk_index=item.get('chunk_index', 0),
                score=adjusted_score,  # Use adjusted score
                title=item.get('title'),
                authors=item.get('authors', []),
                categories=item.get('categories', []),
                published_date=item.get('published_date'),
                images=images
            )
            results.append(result)
        
        # Rerank if enabled
        if config.use_rerank and self.reranker is not None:
            with console.status("[bold green]Reranking results..."):
                results = self.rerank_results(config.query, results, config.limit)
        
        # Limit final results
        results = results[:config.limit]
        
        # Export results if requested
        if config.export_format and config.export_file:
            self.export_results(results, config)
        
        # Add benchmark info
        if config.benchmark:
            total_time = time.time() - start_time
            console.print(f"\n[cyan]Search completed in {total_time:.2f} seconds[/cyan]")
        
        return results
    
    def rerank_results(self, query: str, results: List[SearchResult], top_k: int) -> List[SearchResult]:
        """
        Rerank search results using BGE-Reranker
        
        Args:
            query: Original search query
            results: Initial search results
            top_k: Number of top results to return
            
        Returns:
            Reranked list of SearchResult objects
        """
        if not results:
            return results
        
        try:
            # Prepare query-document pairs
            pairs = [(query, r.chunk_text) for r in results]
            
            logger.info(f"Reranking {len(pairs)} results with BGE-Reranker")
            
            # Get reranking scores
            rerank_scores = self.reranker.rerank(pairs)
            
            # Check if we got valid scores
            if rerank_scores is None or len(rerank_scores) == 0:
                logger.warning("Reranker returned no scores, using original ordering")
                return results[:top_k]
            
            # Add rerank scores and sort
            for result, score in zip(results, rerank_scores):
                if score is not None:
                    result.rerank_score = float(score)
                    logger.debug(f"Rerank score for chunk {result.chunk_index}: {score:.4f}")
                else:
                    logger.warning(f"Null rerank score for chunk {result.chunk_index}")
                    result.rerank_score = 0.0
            
            # Sort by rerank score
            results.sort(key=lambda x: x.rerank_score or 0, reverse=True)
            logger.info(f"Reranking complete, returning top {top_k} results")
            
        except Exception as e:
            logger.error(f"Reranking failed: {e}", exc_info=True)
            console.print(f"[yellow]Warning: Reranking failed, using original scores[/yellow]")
            # Return original results if reranking fails
            return results[:top_k]
        
        return results[:top_k]
    
    def format_output(self, results: List[SearchResult], config: SearchConfig):
        """
        Format and display search results
        
        Args:
            results: Search results to display
            config: Search configuration
        """
        if not results:
            console.print("[red]No results found[/red]")
            return
        
        # Header
        console.print("\n" + "="*80)
        console.print(f"[bold cyan]🔍 ADVANCED SEARCH RESULTS[/bold cyan]")
        console.print(f"[dim]Query: {config.query}[/dim]")
        
        if config.use_hybrid:
            console.print(f"[dim]Mode: Hybrid (Dense: {config.dense_weight*100:.0f}%, Sparse: {config.sparse_weight*100:.0f}%)[/dim]")
        else:
            console.print("[dim]Mode: Dense Vector Search[/dim]")
        
        if config.use_rerank:
            console.print(f"[dim]Reranking: Enabled (Top {config.rerank_top_k} → {config.limit})[/dim]")
        
        console.print("="*80 + "\n")
        
        # Results
        for i, result in enumerate(results, 1):
            # Result header
            score_text = f"Score: {result.score:.3f}"
            if result.rerank_score is not None:
                score_text += f" | Rerank: {result.rerank_score:.3f}"
            
            panel_title = f"[bold]#{i}[/bold] | {score_text}"
            
            # Build content
            content_lines = []
            
            # Paper info
            content_lines.append(f"[bold cyan]📄 Paper:[/bold cyan] {result.arxiv_id} | Chunk #{result.chunk_index}")
            
            if result.title:
                content_lines.append(f"[bold]Title:[/bold] {result.title}")
            
            if result.authors:
                authors_str = ", ".join(result.authors[:3])
                if len(result.authors) > 3:
                    authors_str += f" et al. ({len(result.authors)} authors)"
                content_lines.append(f"[bold]Authors:[/bold] {authors_str}")
            
            if result.categories:
                content_lines.append(f"[bold]Categories:[/bold] {', '.join(result.categories)}")
            
            if result.published_date:
                content_lines.append(f"[bold]Published:[/bold] {result.published_date}")
            
            # Text preview
            content_lines.append("")
            text_preview = result.chunk_text[:300] + "..." if len(result.chunk_text) > 300 else result.chunk_text
            content_lines.append(f"[dim]{text_preview}[/dim]")
            
            # Images
            if config.show_images and result.images:
                content_lines.append("")
                content_lines.append(f"[bold yellow]🖼️  Attached Images ({len(result.images)}):[/bold yellow]")
                
                for j, img in enumerate(result.images, 1):
                    img_line = f"  {j}. [cyan]{img['caption'][:60]}{'...' if len(img['caption']) > 60 else ''}[/cyan]"
                    if img['url']:
                        img_line += f"\n     [dim]📎 {img['url']}[/dim]"
                    content_lines.append(img_line)
            
            # Create panel
            content = "\n".join(content_lines)
            panel = Panel(content, title=panel_title, border_style="blue")
            console.print(panel)
            console.print()
    
    def export_results(self, results: List[SearchResult], config: SearchConfig):
        """Export search results to file"""
        if not config.export_format or not config.export_file:
            return
        
        export_data = {
            'query': config.query,
            'timestamp': datetime.now().isoformat(),
            'config': {
                'hybrid': config.use_hybrid,
                'dense_weight': config.dense_weight,
                'sparse_weight': config.sparse_weight,
                'rerank': config.use_rerank,
                'filters': {
                    'categories': config.categories,
                    'authors': config.authors,
                    'date_from': config.date_from,
                    'date_to': config.date_to
                }
            },
            'results': []
        }
        
        for r in results:
            result_data = {
                'arxiv_id': r.arxiv_id,
                'chunk_index': r.chunk_index,
                'score': r.score,
                'rerank_score': r.rerank_score,
                'title': r.title,
                'authors': r.authors,
                'categories': r.categories,
                'published_date': r.published_date,
                'text': r.chunk_text,
                'images': r.images
            }
            export_data['results'].append(result_data)
        
        # Export based on format
        if config.export_format == 'json':
            with open(config.export_file, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        elif config.export_format == 'markdown':
            with open(config.export_file, 'w', encoding='utf-8') as f:
                f.write(f"# Search Results\n\n")
                f.write(f"**Query:** {config.query}\n")
                f.write(f"**Date:** {export_data['timestamp']}\n\n")
                
                for i, r in enumerate(export_data['results'], 1):
                    f.write(f"## Result #{i}\n\n")
                    f.write(f"- **Paper:** {r['arxiv_id']}, Chunk #{r['chunk_index']}\n")
                    f.write(f"- **Score:** {r['score']:.3f}")
                    if r['rerank_score']:
                        f.write(f" (Rerank: {r['rerank_score']:.3f})")
                    f.write("\n")
                    if r['title']:
                        f.write(f"- **Title:** {r['title']}\n")
                    if r['authors']:
                        f.write(f"- **Authors:** {', '.join(r['authors'])}\n")
                    f.write(f"\n### Text\n\n{r['text']}\n\n")
                    
                    if r['images']:
                        f.write(f"### Images\n\n")
                        for img in r['images']:
                            f.write(f"- {img['caption']}\n")
                            if img['url']:
                                f.write(f"  - URL: {img['url']}\n")
                    f.write("\n---\n\n")
        
        console.print(f"[green]✅ Results exported to {config.export_file}[/green]")


def interactive_mode():
    """Run in interactive mode - allows multiple searches"""
    console = Console()
    console.print("[bold cyan]=" * 70)
    console.print("[bold cyan]ArXiv Collector - Interactive Search Mode[/bold cyan]")
    console.print("[bold cyan]=" * 70)
    console.print("Type 'help' for options, 'quit' or 'exit' to stop\n")
    
    # Keep searcher instance for performance
    searcher = None
    
    while True:
        try:
            query = console.input("[bold yellow]🔍 Enter search query:[/bold yellow] ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                console.print("\n[yellow]👋 Goodbye![/yellow]")
                break
            
            if query.lower() == 'help':
                console.print("""
[bold]Available options:[/bold]
  Basic search: just type your query
  Advanced: query [options]
    --hybrid        : Use hybrid search (dense + sparse)
    --rerank       : Use reranking
    --limit N      : Number of results (default 10)
    --export json  : Export to JSON
    --export md    : Export to Markdown
                """)
                continue
            
            if not query:
                console.print("[red]⚠️  Please enter a query[/red]\n")
                continue
            
            # Parse query and options
            parts = query.split()
            actual_query = []
            options = {}
            i = 0
            while i < len(parts):
                if parts[i].startswith('--'):
                    if parts[i] == '--hybrid':
                        options['use_hybrid'] = True
                    elif parts[i] == '--rerank':
                        options['use_rerank'] = True
                    elif parts[i] == '--limit' and i + 1 < len(parts):
                        options['limit'] = int(parts[i + 1])
                        i += 1
                    elif parts[i] == '--export' and i + 1 < len(parts):
                        options['export_format'] = parts[i + 1]
                        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                        query_slug = query[:30].replace(' ', '_')
                        ext = 'json' if parts[i + 1] == 'json' else 'md'
                        options['export_file'] = f"/Users/skynet/Desktop/search_{query_slug}_{timestamp}.{ext}"
                        i += 1
                else:
                    actual_query.append(parts[i])
                i += 1
            
            if not actual_query:
                console.print("[red]⚠️  Please enter a query[/red]\n")
                continue
            
            query_text = ' '.join(actual_query)
            
            # Build config
            config = SearchConfig(
                query=query_text,
                limit=options.get('limit', 10),
                use_hybrid=options.get('use_hybrid', False),
                use_rerank=options.get('use_rerank', False),
                export_format=options.get('export_format'),
                export_file=options.get('export_file')
            )
            
            try:
                # Initialize searcher once
                if searcher is None:
                    console.print("[dim]Initializing search system...[/dim]")
                    searcher = AdvancedSearcher()
                
                # Perform search
                results = searcher.search(config)
                
                # Display results
                searcher.format_output(results, config)
                
                # Export if requested
                if config.export_format:
                    searcher.export_results(results, config)
                    console.print(f"\n[green]✅ Results exported to Desktop: {os.path.basename(config.export_file)}[/green]")
                
                console.print("[cyan]=" * 70 + "[/cyan]\n")
                
            except Exception as e:
                console.print(f"[red]❌ Search error: {e}[/red]\n")
            
        except KeyboardInterrupt:
            console.print("\n\n[yellow]👋 Goodbye![/yellow]")
            break
        except Exception as e:
            console.print(f"[red]❌ Error: {e}[/red]\n")


def main():
    """Main CLI interface"""
    parser = argparse.ArgumentParser(
        description="ArXiv Collector - Advanced Search with all Qdrant capabilities",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic search
  %(prog)s "transformer attention mechanisms"
  
  # Hybrid search with custom weights
  %(prog)s "neural networks" --hybrid --dense-weight 0.6 --sparse-weight 0.4
  
  # Search with filters
  %(prog)s "diffusion models" --categories cs.AI,cs.CV --date-from 2024-01-01
  
  # Search with reranking
  %(prog)s "large language models" --rerank --rerank-top 50 --limit 10
  
  # Export results
  %(prog)s "computer vision" --export json --export-file results.json
        """
    )
    
    # Required arguments
    parser.add_argument('query', nargs='?', help='Search query (if not provided, runs in interactive mode)')
    
    # Basic search options
    parser.add_argument('--limit', '-l', type=int, default=10,
                       help='Number of results to return (default: 10)')
    parser.add_argument('--score-threshold', type=float, default=0.0,
                       help='Minimum score threshold (default: 0.0)')
    
    # Hybrid search options
    parser.add_argument('--hybrid', action='store_true',
                       help='Enable hybrid search (dense + sparse)')
    parser.add_argument('--dense-weight', type=float, default=0.7,
                       help='Weight for dense vectors (default: 0.7)')
    parser.add_argument('--sparse-weight', type=float, default=0.3,
                       help='Weight for sparse vectors (default: 0.3)')
    parser.add_argument('--hybrid-mode', choices=['weighted', 'rrf'], default='weighted',
                       help='Hybrid combination mode (default: weighted)')
    
    # Filters
    parser.add_argument('--categories', type=str,
                       help='Filter by categories (comma-separated, e.g., cs.AI,cs.LG)')
    parser.add_argument('--authors', type=str,
                       help='Filter by authors (comma-separated)')
    parser.add_argument('--date-from', type=str,
                       help='Filter papers published after date (YYYY-MM-DD)')
    parser.add_argument('--date-to', type=str,
                       help='Filter papers published before date (YYYY-MM-DD)')
    
    # Reranking options
    parser.add_argument('--rerank', action='store_true',
                       help='Enable reranking with BGE-Reranker')
    parser.add_argument('--rerank-top', type=int, default=50,
                       help='Number of candidates for reranking (default: 50)')
    parser.add_argument('--rerank-model', type=str, default='BAAI/bge-reranker-v2-m3',
                       help='Reranker model to use')
    
    # Display options
    parser.add_argument('--no-images', action='store_true',
                       help='Hide image information')
    parser.add_argument('--max-images', type=int, default=5,
                       help='Maximum images per chunk (default: 5)')
    
    # Export options
    parser.add_argument('--export', choices=['json', 'markdown'],
                       help='Export format')
    parser.add_argument('--export-file', type=str,
                       help='Export file path')
    
    # Debug options
    parser.add_argument('--explain', action='store_true',
                       help='Show detailed scoring information')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug output')
    parser.add_argument('--benchmark', action='store_true',
                       help='Show performance metrics')
    
    # Interactive mode
    parser.add_argument('--interactive', '-i', action='store_true',
                       help='Run in interactive mode')
    
    args = parser.parse_args()
    
    # Check if we should run in interactive mode
    if args.interactive or (not args.query):
        interactive_mode()
        return
    
    # Build search config
    config = SearchConfig(
        query=args.query,
        limit=args.limit,
        score_threshold=args.score_threshold,
        use_hybrid=args.hybrid,
        dense_weight=args.dense_weight,
        sparse_weight=args.sparse_weight,
        hybrid_mode=args.hybrid_mode,
        categories=args.categories.split(',') if args.categories else [],
        authors=args.authors.split(',') if args.authors else [],
        date_from=args.date_from,
        date_to=args.date_to,
        use_rerank=args.rerank,
        rerank_top_k=args.rerank_top,
        rerank_model=args.rerank_model,
        show_images=not args.no_images,
        max_images_per_chunk=args.max_images,
        export_format=args.export,
        export_file=args.export_file,
        explain=args.explain,
        debug=args.debug,
        benchmark=args.benchmark
    )
    
    # Set debug logging if requested
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        # Initialize searcher
        searcher = AdvancedSearcher()
        
        # Perform search
        results = searcher.search(config)
        
        # Display results
        searcher.format_output(results, config)
        
        # Export if requested
        if config.export_format:
            # Generate default filename if not specified
            if not config.export_file:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                query_slug = config.query.replace(' ', '_')[:30]
                ext = 'json' if config.export_format == 'json' else 'md'
                config.export_file = f"/Users/skynet/Desktop/search_{query_slug}_{timestamp}.{ext}"
            searcher.export_results(results, config)
            console.print(f"\n[green]✅ Results exported to Desktop: {os.path.basename(config.export_file)}[/green]")
        
    except KeyboardInterrupt:
        console.print("\n[yellow]Search cancelled by user[/yellow]")
        sys.exit(0)
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        if args.debug:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()