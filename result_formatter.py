"""
Result Formatter for ArXiv Search Results
Provides rich formatting, highlighting, and metadata enrichment for search results
Supports multiple output formats: JSON, markdown, text, and HTML
"""

import re
import json
import html
import logging
from typing import List, Dict, Any, Optional, Union, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import urllib.parse

logger = logging.getLogger(__name__)

@dataclass
class FormattingConfig:
    """Configuration for result formatting"""
    # Highlighting settings
    highlight_max_terms: int = 10
    highlight_context_chars: int = 150
    highlight_max_snippets: int = 3
    case_sensitive: bool = False
    
    # Snippet generation
    snippet_length: int = 200
    snippet_overlap: int = 50
    prefer_abstract_snippets: bool = True
    
    # Metadata enrichment
    include_categories: bool = True
    include_authors: bool = True
    include_dates: bool = True
    include_urls: bool = True
    include_confidence_scores: bool = True
    
    # Output formatting
    truncate_titles: int = 100
    truncate_abstracts: int = 500
    max_authors_display: int = 5
    
    # Image handling
    include_image_references: bool = True
    image_placeholder_text: str = "[Image referenced in paper]"

@dataclass
class HighlightedText:
    """Text with highlighting information"""
    text: str
    highlights: List[Tuple[int, int]] = field(default_factory=list)  # (start, end) positions
    matched_terms: List[str] = field(default_factory=list)
    
    def to_html(self, highlight_class: str = "highlight") -> str:
        """Convert to HTML with span highlights"""
        if not self.highlights:
            return html.escape(self.text)
        
        result = ""
        last_pos = 0
        
        # Sort highlights by position
        sorted_highlights = sorted(self.highlights)
        
        for start, end in sorted_highlights:
            # Add text before highlight
            result += html.escape(self.text[last_pos:start])
            # Add highlighted text
            result += f'<span class="{highlight_class}">{html.escape(self.text[start:end])}</span>'
            last_pos = end
        
        # Add remaining text
        result += html.escape(self.text[last_pos:])
        return result
    
    def to_markdown(self) -> str:
        """Convert to Markdown with bold highlights"""
        if not self.highlights:
            return self.text
        
        result = ""
        last_pos = 0
        
        sorted_highlights = sorted(self.highlights)
        
        for start, end in sorted_highlights:
            result += self.text[last_pos:start]
            result += f"**{self.text[start:end]}**"
            last_pos = end
        
        result += self.text[last_pos:]
        return result
    
    def to_plain_text(self, marker: str = "***") -> str:
        """Convert to plain text with markers around highlights"""
        if not self.highlights:
            return self.text
        
        result = ""
        last_pos = 0
        
        sorted_highlights = sorted(self.highlights)
        
        for start, end in sorted_highlights:
            result += self.text[last_pos:start]
            result += f"{marker}{self.text[start:end]}{marker}"
            last_pos = end
        
        result += self.text[last_pos:]
        return result

@dataclass
class FormattedResult:
    """Formatted search result with enriched metadata"""
    # Core paper information
    arxiv_id: str
    title: HighlightedText
    abstract: HighlightedText
    authors: List[str]
    categories: List[str]
    published_date: str
    
    # URLs and references
    pdf_url: str
    abs_url: str
    arxiv_url: str
    
    # Scoring information
    final_score: float
    confidence_percentile: Optional[float] = None
    confidence_z_score: Optional[float] = None
    
    # Enhanced content
    snippets: List[HighlightedText] = field(default_factory=list)
    matched_query_terms: List[str] = field(default_factory=list)
    
    # Metadata
    paper_age_days: Optional[int] = None
    primary_category: Optional[str] = None
    category_descriptions: Dict[str, str] = field(default_factory=dict)
    
    # Formatting metadata
    format_timestamp: datetime = field(default_factory=datetime.now)
    format_config: Optional[FormattingConfig] = None

class ResultFormatter:
    """
    Advanced result formatter for ArXiv search results
    
    Features:
    - Query term highlighting with context
    - Smart snippet generation
    - Multiple output formats (JSON, Markdown, HTML, plain text)
    - Metadata enrichment
    - Image reference handling
    - Performance optimization
    """
    
    def __init__(self, config: Optional[FormattingConfig] = None):
        """
        Initialize result formatter
        
        Args:
            config: Formatting configuration (uses defaults if None)
        """
        self.config = config or FormattingConfig()
        
        # Category descriptions for enrichment
        self.category_descriptions = {
            'cs.AI': 'Artificial Intelligence',
            'cs.LG': 'Machine Learning',
            'cs.CV': 'Computer Vision and Pattern Recognition',
            'cs.CL': 'Computation and Language (Natural Language Processing)',
            'cs.NE': 'Neural and Evolutionary Computing',
            'cs.RO': 'Robotics',
            'stat.ML': 'Machine Learning (Statistics)',
            'math.ST': 'Statistics Theory',
            'cs.IR': 'Information Retrieval',
            'cs.DS': 'Data Structures and Algorithms',
        }
        
        # Compile regex patterns for performance
        self._highlight_patterns = {}
        
        logger.info(f"✅ ResultFormatter initialized with config: {self.config}")
    
    def format_results(self, 
                      results: List[Dict[str, Any]], 
                      query: str,
                      output_format: str = 'json',
                      config_override: Optional[FormattingConfig] = None) -> Union[str, List[Dict[str, Any]]]:
        """
        Format search results with highlighting and enrichment
        
        Args:
            results: Raw search results from reranker
            query: Original search query for highlighting
            output_format: Output format ('json', 'markdown', 'html', 'text')
            config_override: Optional configuration override
            
        Returns:
            Formatted results in requested format
        """
        config = config_override or self.config
        
        # Extract query terms for highlighting
        query_terms = self._extract_query_terms(query, config)
        
        # Format each result
        formatted_results = []
        for result in results:
            try:
                formatted_result = self._format_single_result(result, query_terms, config)
                formatted_results.append(formatted_result)
            except Exception as e:
                logger.warning(f"Failed to format result {result.get('arxiv_id', 'unknown')}: {e}")
                continue
        
        # Convert to requested output format
        if output_format.lower() == 'json':
            return self._to_json(formatted_results, query, config)
        elif output_format.lower() == 'markdown':
            return self._to_markdown(formatted_results, query, config)
        elif output_format.lower() == 'html':
            return self._to_html(formatted_results, query, config)
        elif output_format.lower() == 'text':
            return self._to_text(formatted_results, query, config)
        else:
            raise ValueError(f"Unsupported output format: {output_format}")
    
    def _extract_query_terms(self, query: str, config: FormattingConfig) -> List[str]:
        """Extract meaningful terms from query for highlighting"""
        # Remove special characters and split
        cleaned_query = re.sub(r'[^\w\s-]', ' ', query)
        terms = cleaned_query.split()
        
        # Filter out common stop words and short terms
        stop_words = {'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'a', 'an'}
        
        meaningful_terms = []
        for term in terms:
            term_lower = term.lower()
            if len(term) > 2 and term_lower not in stop_words:
                meaningful_terms.append(term)
        
        # Limit number of terms
        return meaningful_terms[:config.highlight_max_terms]
    
    def _format_single_result(self, result: Dict[str, Any], query_terms: List[str], config: FormattingConfig) -> FormattedResult:
        """Format a single search result"""
        
        # Extract basic information
        arxiv_id = result.get('arxiv_id', '')
        title_text = result.get('title', '')
        abstract_text = result.get('abstract', '')
        authors = result.get('authors', [])
        categories = result.get('categories', [])
        published_date = result.get('published_date', '')
        
        # Truncate if needed
        if config.truncate_titles and len(title_text) > config.truncate_titles:
            title_text = title_text[:config.truncate_titles] + "..."
        
        if config.truncate_abstracts and len(abstract_text) > config.truncate_abstracts:
            abstract_text = abstract_text[:config.truncate_abstracts] + "..."
        
        # Generate highlights
        highlighted_title = self._highlight_text(title_text, query_terms, config)
        highlighted_abstract = self._highlight_text(abstract_text, query_terms, config)
        
        # Generate snippets
        snippets = self._generate_snippets(abstract_text, query_terms, config)
        
        # Calculate metadata
        paper_age_days = self._calculate_paper_age(published_date)
        primary_category = categories[0] if categories else None
        category_descriptions = {cat: self.category_descriptions.get(cat, cat) for cat in categories}
        
        # Generate URLs
        pdf_url = result.get('pdf_url', f"https://arxiv.org/pdf/{arxiv_id}.pdf")
        abs_url = result.get('abs_url', f"https://arxiv.org/abs/{arxiv_id}")
        arxiv_url = f"https://arxiv.org/abs/{arxiv_id}"
        
        # Extract matched terms from highlights
        matched_terms = list(set(highlighted_title.matched_terms + highlighted_abstract.matched_terms))
        
        return FormattedResult(
            arxiv_id=arxiv_id,
            title=highlighted_title,
            abstract=highlighted_abstract,
            authors=authors[:config.max_authors_display] if config.max_authors_display else authors,
            categories=categories,
            published_date=published_date,
            pdf_url=pdf_url,
            abs_url=abs_url,
            arxiv_url=arxiv_url,
            final_score=result.get('final_score', 0.0),
            confidence_percentile=result.get('confidence_percentile'),
            confidence_z_score=result.get('confidence_z_score'),
            snippets=snippets,
            matched_query_terms=matched_terms,
            paper_age_days=paper_age_days,
            primary_category=primary_category,
            category_descriptions=category_descriptions,
            format_config=config
        )
    
    def _highlight_text(self, text: str, query_terms: List[str], config: FormattingConfig) -> HighlightedText:
        """Add highlighting to text based on query terms"""
        if not text or not query_terms:
            return HighlightedText(text=text)
        
        highlights = []
        matched_terms = []
        
        # Create case-insensitive patterns for each term
        flags = 0 if config.case_sensitive else re.IGNORECASE
        
        for term in query_terms:
            # Escape special regex characters
            escaped_term = re.escape(term)
            pattern = rf'\b{escaped_term}\b'  # Word boundaries
            
            try:
                for match in re.finditer(pattern, text, flags):
                    highlights.append((match.start(), match.end()))
                    matched_terms.append(match.group())
            except re.error:
                # Fallback to simple string search if regex fails
                text_search = text.lower() if not config.case_sensitive else text
                term_search = term.lower() if not config.case_sensitive else term
                
                start = 0
                while True:
                    pos = text_search.find(term_search, start)
                    if pos == -1:
                        break
                    highlights.append((pos, pos + len(term)))
                    matched_terms.append(text[pos:pos + len(term)])
                    start = pos + 1
        
        # Remove overlapping highlights
        highlights = self._merge_overlapping_highlights(highlights)
        
        return HighlightedText(
            text=text,
            highlights=highlights,
            matched_terms=list(set(matched_terms))
        )
    
    def _merge_overlapping_highlights(self, highlights: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Merge overlapping highlight ranges"""
        if not highlights:
            return []
        
        # Sort by start position
        highlights.sort()
        merged = [highlights[0]]
        
        for start, end in highlights[1:]:
            last_start, last_end = merged[-1]
            
            if start <= last_end:  # Overlapping
                merged[-1] = (last_start, max(last_end, end))
            else:
                merged.append((start, end))
        
        return merged
    
    def _generate_snippets(self, text: str, query_terms: List[str], config: FormattingConfig) -> List[HighlightedText]:
        """Generate context snippets around matching terms"""
        if not text or not query_terms:
            return []
        
        snippets = []
        text_lower = text.lower()
        
        # Find positions of query terms
        term_positions = []
        for term in query_terms:
            term_lower = term.lower()
            start = 0
            while True:
                pos = text_lower.find(term_lower, start)
                if pos == -1:
                    break
                term_positions.append((pos, pos + len(term), term))
                start = pos + 1
        
        if not term_positions:
            return []
        
        # Sort by position
        term_positions.sort()
        
        # Generate snippets with context
        used_ranges = set()
        
        for pos, end_pos, term in term_positions[:config.highlight_max_snippets]:
            # Calculate snippet boundaries
            snippet_start = max(0, pos - config.highlight_context_chars // 2)
            snippet_end = min(len(text), end_pos + config.highlight_context_chars // 2)
            
            # Adjust to word boundaries
            while snippet_start > 0 and text[snippet_start] not in ' \n\t':
                snippet_start -= 1
            while snippet_end < len(text) and text[snippet_end] not in ' \n\t':
                snippet_end += 1
            
            # Check for overlap with existing snippets
            snippet_range = (snippet_start, snippet_end)
            if any(self._ranges_overlap(snippet_range, used_range) for used_range in used_ranges):
                continue
            
            used_ranges.add(snippet_range)
            
            # Extract snippet and highlight
            snippet_text = text[snippet_start:snippet_end].strip()
            if snippet_text:
                highlighted_snippet = self._highlight_text(snippet_text, query_terms, config)
                snippets.append(highlighted_snippet)
        
        return snippets[:config.highlight_max_snippets]
    
    def _ranges_overlap(self, range1: Tuple[int, int], range2: Tuple[int, int]) -> bool:
        """Check if two ranges overlap"""
        return range1[0] < range2[1] and range2[0] < range1[1]
    
    def _calculate_paper_age(self, published_date: str) -> Optional[int]:
        """Calculate paper age in days"""
        if not published_date:
            return None
        
        try:
            # Parse various date formats
            date_formats = ['%Y-%m-%d', '%Y-%m-%dT%H:%M:%SZ', '%Y-%m-%dT%H:%M:%S']
            pub_date = None
            
            for fmt in date_formats:
                try:
                    pub_date = datetime.strptime(published_date[:len(fmt)], fmt)
                    break
                except ValueError:
                    continue
            
            if pub_date:
                return (datetime.now() - pub_date).days
        except Exception as e:
            logger.debug(f"Failed to parse date {published_date}: {e}")
        
        return None
    
    def _to_json(self, results: List[FormattedResult], query: str, config: FormattingConfig) -> List[Dict[str, Any]]:
        """Convert results to JSON format"""
        json_results = []
        
        for result in results:
            json_result = {
                'arxiv_id': result.arxiv_id,
                'title': {
                    'text': result.title.text,
                    'highlighted_html': result.title.to_html(),
                    'highlighted_markdown': result.title.to_markdown(),
                    'matched_terms': result.title.matched_terms
                },
                'abstract': {
                    'text': result.abstract.text,
                    'highlighted_html': result.abstract.to_html(),
                    'highlighted_markdown': result.abstract.to_markdown(),
                    'matched_terms': result.abstract.matched_terms
                },
                'snippets': [
                    {
                        'text': snippet.text,
                        'highlighted_html': snippet.to_html(),
                        'highlighted_markdown': snippet.to_markdown(),
                        'matched_terms': snippet.matched_terms
                    } for snippet in result.snippets
                ],
                'metadata': {
                    'authors': result.authors,
                    'categories': result.categories,
                    'primary_category': result.primary_category,
                    'category_descriptions': result.category_descriptions,
                    'published_date': result.published_date,
                    'paper_age_days': result.paper_age_days,
                    'final_score': result.final_score,
                    'confidence_percentile': result.confidence_percentile,
                    'confidence_z_score': result.confidence_z_score,
                    'matched_query_terms': result.matched_query_terms
                },
                'urls': {
                    'pdf': result.pdf_url,
                    'abstract': result.abs_url,
                    'arxiv': result.arxiv_url
                },
                'formatting': {
                    'timestamp': result.format_timestamp.isoformat(),
                    'query': query
                }
            }
            
            json_results.append(json_result)
        
        return json_results
    
    def _to_markdown(self, results: List[FormattedResult], query: str, config: FormattingConfig) -> str:
        """Convert results to Markdown format"""
        lines = [
            f"# Search Results for: \"{query}\"",
            f"*Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*",
            f"*Found {len(results)} results*",
            ""
        ]
        
        for i, result in enumerate(results, 1):
            lines.extend([
                f"## {i}. {result.title.to_markdown()}",
                f"**ArXiv ID:** [{result.arxiv_id}]({result.arxiv_url})",
                f"**Authors:** {', '.join(result.authors)}",
                f"**Categories:** {', '.join(result.categories)}",
                f"**Published:** {result.published_date}",
                f"**Score:** {result.final_score:.3f}",
                "",
                "### Abstract",
                result.abstract.to_markdown(),
                ""
            ])
            
            if result.snippets:
                lines.append("### Key Snippets")
                for snippet in result.snippets:
                    lines.append(f"- {snippet.to_markdown()}")
                lines.append("")
            
            lines.extend([
                "### Links",
                f"- [PDF]({result.pdf_url})",
                f"- [Abstract]({result.abs_url})",
                "---",
                ""
            ])
        
        return "\n".join(lines)
    
    def _to_html(self, results: List[FormattedResult], query: str, config: FormattingConfig) -> str:
        """Convert results to HTML format"""
        html_parts = [
            "<!DOCTYPE html>",
            "<html>",
            "<head>",
            "<meta charset=\"utf-8\">",
            f"<title>Search Results for: {html.escape(query)}</title>",
            "<style>",
            ".highlight { background-color: yellow; font-weight: bold; }",
            ".result { margin-bottom: 2em; border-bottom: 1px solid #ccc; padding-bottom: 1em; }",
            ".metadata { color: #666; font-size: 0.9em; }",
            ".snippet { background-color: #f5f5f5; padding: 0.5em; margin: 0.5em 0; border-left: 3px solid #007acc; }",
            ".score { float: right; font-weight: bold; color: #007acc; }",
            "</style>",
            "</head>",
            "<body>",
            f"<h1>Search Results for: \"{html.escape(query)}\"</h1>",
            f"<p class=\"metadata\">Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Found {len(results)} results</p>",
        ]
        
        for i, result in enumerate(results, 1):
            html_parts.extend([
                f"<div class=\"result\">",
                f"<h2>{i}. {result.title.to_html()} <span class=\"score\">{result.final_score:.3f}</span></h2>",
                f"<div class=\"metadata\">",
                f"<strong>ArXiv ID:</strong> <a href=\"{result.arxiv_url}\">{result.arxiv_id}</a><br>",
                f"<strong>Authors:</strong> {html.escape(', '.join(result.authors))}<br>",
                f"<strong>Categories:</strong> {html.escape(', '.join(result.categories))}<br>",
                f"<strong>Published:</strong> {html.escape(result.published_date)}",
                f"</div>",
                f"<h3>Abstract</h3>",
                f"<p>{result.abstract.to_html()}</p>",
            ])
            
            if result.snippets:
                html_parts.append("<h3>Key Snippets</h3>")
                for snippet in result.snippets:
                    html_parts.append(f"<div class=\"snippet\">{snippet.to_html()}</div>")
            
            html_parts.extend([
                f"<p><strong>Links:</strong> ",
                f"<a href=\"{result.pdf_url}\">PDF</a> | ",
                f"<a href=\"{result.abs_url}\">Abstract</a>",
                f"</p>",
                f"</div>"
            ])
        
        html_parts.extend([
            "</body>",
            "</html>"
        ])
        
        return "\n".join(html_parts)
    
    def _to_text(self, results: List[FormattedResult], query: str, config: FormattingConfig) -> str:
        """Convert results to plain text format"""
        lines = [
            "=" * 80,
            f"SEARCH RESULTS FOR: {query.upper()}",
            f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Found {len(results)} results",
            "=" * 80,
            ""
        ]
        
        for i, result in enumerate(results, 1):
            lines.extend([
                f"{i}. {result.title.to_plain_text()}",
                f"   ArXiv ID: {result.arxiv_id}",
                f"   Authors: {', '.join(result.authors)}",
                f"   Categories: {', '.join(result.categories)}",
                f"   Published: {result.published_date}",
                f"   Score: {result.final_score:.3f}",
                "",
                "   ABSTRACT:",
                f"   {result.abstract.to_plain_text()}",
                ""
            ])
            
            if result.snippets:
                lines.append("   KEY SNIPPETS:")
                for snippet in result.snippets:
                    lines.append(f"   - {snippet.to_plain_text()}")
                lines.append("")
            
            lines.extend([
                f"   PDF: {result.pdf_url}",
                f"   Abstract: {result.abs_url}",
                "-" * 80,
                ""
            ])
        
        return "\n".join(lines)
    
    def get_formatting_stats(self) -> Dict[str, Any]:
        """Get formatting performance statistics"""
        return {
            'formatter_version': '1.0',
            'supported_formats': ['json', 'markdown', 'html', 'text'],
            'category_mappings': len(self.category_descriptions),
            'config': {
                'highlight_max_terms': self.config.highlight_max_terms,
                'snippet_length': self.config.snippet_length,
                'max_authors_display': self.config.max_authors_display
            }
        }


# Convenience functions
def format_search_results(results: List[Dict[str, Any]], 
                         query: str,
                         format_type: str = 'json',
                         config: Optional[FormattingConfig] = None) -> Union[str, List[Dict[str, Any]]]:
    """
    Convenience function to format search results
    
    Args:
        results: Raw search results
        query: Original search query
        format_type: Output format ('json', 'markdown', 'html', 'text')
        config: Optional formatting configuration
        
    Returns:
        Formatted results
    """
    formatter = ResultFormatter(config)
    return formatter.format_results(results, query, format_type)


def test_result_formatter():
    """Test the result formatter with sample data"""
    print("🧪 Testing Result Formatter...")
    
    # Sample search results
    results = [
        {
            'arxiv_id': '2023.12345',
            'title': 'Attention Mechanisms in Deep Neural Networks for Computer Vision',
            'abstract': 'This paper presents a comprehensive study of attention mechanisms in deep neural networks, particularly focusing on their application in computer vision tasks. We explore various attention architectures and demonstrate their effectiveness.',
            'authors': ['John Smith', 'Jane Doe', 'Bob Johnson'],
            'categories': ['cs.CV', 'cs.LG'],
            'published_date': '2023-12-01',
            'final_score': 0.95,
            'confidence_percentile': 87.5,
            'confidence_z_score': 1.2,
        },
        {
            'arxiv_id': '2023.54321',
            'title': 'Transformer Networks for Natural Language Processing',
            'abstract': 'We investigate the use of transformer architectures for natural language processing tasks, with particular emphasis on attention mechanisms and their role in achieving state-of-the-art performance.',
            'authors': ['Alice Cooper', 'Charlie Brown'],
            'categories': ['cs.CL', 'cs.AI'],
            'published_date': '2023-11-15',
            'final_score': 0.87,
            'confidence_percentile': 72.1,
            'confidence_z_score': 0.8,
        }
    ]
    
    query = "attention mechanisms neural networks"
    
    try:
        formatter = ResultFormatter()
        
        # Test JSON format
        json_results = formatter.format_results(results, query, 'json')
        print(f"✅ JSON format: {len(json_results)} results")
        
        # Test Markdown format
        markdown_results = formatter.format_results(results, query, 'markdown')
        print(f"✅ Markdown format: {len(markdown_results.split('##')) - 1} results")
        
        # Test HTML format
        html_results = formatter.format_results(results, query, 'html')
        print(f"✅ HTML format: {'<html>' in html_results}")
        
        # Test plain text format
        text_results = formatter.format_results(results, query, 'text')
        print(f"✅ Text format: {len(text_results.split('---')) - 1} results")
        
        # Show sample JSON result
        if json_results:
            sample_result = json_results[0]
            print(f"Sample JSON result keys: {list(sample_result.keys())}")
            print(f"Title highlights: {sample_result['title']['matched_terms']}")
        
        print("✅ Result Formatter test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Result Formatter test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    test_result_formatter()