"""
ArXiv API Client
Handles interaction with ArXiv API for fetching research papers metadata
"""
import requests
import xml.etree.ElementTree as ET
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import time
import logging
from dataclasses import dataclass, asdict
import re

import config

# Set up logging
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL))
logger = logging.getLogger(__name__)

@dataclass
class ArxivPaper:
    """Data class for ArXiv paper metadata"""
    arxiv_id: str
    title: str
    abstract: str  # summary from arXiv
    authors: List[str]
    categories: List[str]  # primary + all categories
    pdf_url: str
    abs_url: str  # abstract page URL
    published_date: datetime
    updated_date: datetime
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
        return {
            'arxiv_id': self.arxiv_id,
            'title': self.title,
            'abstract': self.abstract,
            'authors': self.authors,
            'categories': self.categories,
            'pdf_url': self.pdf_url,
            'abs_url': self.abs_url,
            'published_date': self.published_date.isoformat(),
            'updated_date': self.updated_date.isoformat()
        }

class ArxivClient:
    """Enhanced client for interacting with ArXiv API"""
    
    # Target categories as per requirements
    DEFAULT_CATEGORIES = [
        'cs.LG',    # Machine Learning
        'stat.ML',  # Statistics - Machine Learning
        'cs.AI',    # Artificial Intelligence
        'cs.CL',    # Computation and Language (NLP)
        'cs.CV',    # Computer Vision and Pattern Recognition
        'cs.DB',    # Databases
        'cs.DC',    # Distributed, Parallel, and Cluster Computing
        'cs.DS',    # Data Structures and Algorithms
        'cs.IR'     # Information Retrieval
    ]
    
    # API limits
    MAX_RESULTS_PER_REQUEST = 2000  # arXiv API limit
    MAX_TOTAL_RESULTS = 30000       # General limit per request
    THROTTLE_DELAY = 3.5            # 3.5 seconds between requests (ArXiv ToS requires minimum 3s)
    
    def __init__(self, throttle_delay: float = None):
        """Initialize ArXiv client
        
        Args:
            throttle_delay: Delay between requests in seconds (default: 3.0)
        """
        self.base_url = config.ARXIV_BASE_URL
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'ArxivCollector/2.0 (Enhanced ArXiv Research Tool)'
        })
        self.throttle_delay = throttle_delay or self.THROTTLE_DELAY
        self.last_request_time = 0
        
        logger.info(f"ArXiv client initialized with {self.throttle_delay}s throttle delay")
    
    def search_papers(self, 
                     query: str = None,
                     categories: List[str] = None,
                     max_results: int = None,  # None means get ALL available
                     start: int = 0,
                     sort_by: str = 'submittedDate',
                     sort_order: str = 'descending',
                     start_date: datetime = None,
                     end_date: datetime = None) -> List[ArxivPaper]:
        """
        Search for papers on ArXiv with enhanced parameters
        
        Args:
            query: Search query string (keywords)
            categories: List of ArXiv categories to search in
            max_results: Maximum number of results to return (None = all available)
            start: Starting index for pagination
            sort_by: Sort by 'relevance', 'lastUpdatedDate', 'submittedDate'
            sort_order: 'ascending' or 'descending'
            
        Returns:
            List of ArxivPaper objects
        """
        if categories is None:
            categories = self.DEFAULT_CATEGORIES
        
        # If max_results not specified, collect ALL available papers
        if max_results is None:
            return self._search_all_papers(query, categories, sort_by, sort_order, start_date, end_date)
            
        # Otherwise enforce API limits for single request
        max_results = min(max_results, self.MAX_RESULTS_PER_REQUEST)
        
        # Build search query with date filter
        search_query = self._build_query(query, categories, start_date, end_date)
        
        params = {
            'search_query': search_query,
            'start': start,
            'max_results': max_results,
            'sortBy': sort_by,
            'sortOrder': sort_order
        }
        
        logger.info(f"Searching ArXiv: {search_query[:100]}{'...' if len(search_query) > 100 else ''}")
        logger.info(f"Parameters: start={start}, max_results={max_results}, sort={sort_by}")
        
        try:
            self._throttle()
            response = self._make_request_with_retry(params)
            
            if response is None:
                return []
            
            papers = self.parse_atom_feed(response.text)
            logger.info(f"Successfully parsed {len(papers)} papers")
            
            # Apply relevance filtering if searching for specific terms
            if query and query not in ['test', '*']:
                papers = self._filter_relevant_papers(papers, query)
                logger.info(f"After relevance filtering: {len(papers)} papers remain")
            
            # Log if we got fewer papers than max_results
            if max_results and len(papers) < max_results:
                logger.info(f"ℹ️ ArXiv API returned {len(papers)} papers (max_results was {max_results})")
                logger.debug(f"   Query: {query[:200]}...")
            
            return papers
            
        except Exception as e:
            logger.error(f"Error in search_papers: {e}")
            return []
    
    def fetch_by_date_range(self, 
                           start_date: datetime,
                           end_date: datetime,
                           categories: List[str] = None,
                           max_results: int = None) -> List[ArxivPaper]:
        """
        Fetch papers published within a specific date range
        
        Args:
            start_date: Start date for paper search
            end_date: End date for paper search
            categories: List of categories to search
            max_results: Maximum total results (default: MAX_TOTAL_RESULTS)
            
        Returns:
            List of ArxivPaper objects published in date range
        """
        if categories is None:
            categories = self.DEFAULT_CATEGORIES
            
        if max_results is None:
            max_results = self.MAX_TOTAL_RESULTS
            
        logger.info(f"Fetching papers from {start_date.date()} to {end_date.date()}")
        
        all_papers = []
        start_index = 0
        batch_size = self.MAX_RESULTS_PER_REQUEST
        
        while len(all_papers) < max_results:
            # Calculate remaining results needed
            remaining = max_results - len(all_papers)
            current_batch_size = min(batch_size, remaining)
            
            # Fetch batch WITH DATE FILTER IN API QUERY
            batch_papers = self.search_papers(
                categories=categories,
                max_results=current_batch_size,
                start=start_index,
                sort_by='submittedDate',
                sort_order='descending',
                start_date=start_date,  # Pass dates to API query
                end_date=end_date        # Pass dates to API query
            )
            
            if not batch_papers:
                logger.info("No more papers found, stopping fetch")
                break
            
            # No need for local filtering - API already filtered by date
            all_papers.extend(batch_papers)
            
            logger.info(f"Batch {start_index // batch_size + 1}: "
                       f"fetched {len(batch_papers)}, "
                       f"total {len(all_papers)}")
            
            # Check if we got fewer results than requested (end of results)
            if len(batch_papers) < current_batch_size:
                logger.info("Reached end of available results")
                break
            
            start_index += batch_size
        
        logger.info(f"Completed date range fetch: {len(all_papers)} papers")
        return all_papers[:max_results]
    
    def parse_atom_feed(self, xml_content: str) -> List[ArxivPaper]:
        """
        Parse ArXiv API Atom XML response
        
        Args:
            xml_content: Raw XML content from ArXiv API
            
        Returns:
            List of parsed ArxivPaper objects
        """
        papers = []
        
        try:
            root = ET.fromstring(xml_content)
            
            # Define namespaces used in ArXiv Atom feeds
            namespaces = {
                'atom': 'http://www.w3.org/2005/Atom',
                'arxiv': 'http://arxiv.org/schemas/atom'
            }
            
            # Check for API errors
            total_results_elem = root.find('.//opensearch:totalResults', 
                                         {'opensearch': 'http://a9.com/-/spec/opensearch/1.1/'})
            if total_results_elem is not None:
                total_results = int(total_results_elem.text)
                logger.debug(f"Total results available: {total_results}")
            
            # Find all entry elements (papers)
            entries = root.findall('atom:entry', namespaces)
            logger.debug(f"Found {len(entries)} entries in XML")
            
            for i, entry in enumerate(entries):
                try:
                    paper = self._parse_entry(entry, namespaces)
                    if paper:
                        papers.append(paper)
                    else:
                        logger.warning(f"Failed to parse entry {i}")
                except Exception as e:
                    logger.error(f"Error parsing entry {i}: {e}")
                    continue
            
        except ET.ParseError as e:
            logger.error(f"XML parsing error: {e}")
            logger.debug(f"Problematic XML content: {xml_content[:500]}...")
        except Exception as e:
            logger.error(f"Unexpected error in parse_atom_feed: {e}")
        
        return papers
    
    def _throttle(self):
        """Implement strict request throttling to respect arXiv rate limits
        
        IMPORTANT: ArXiv Terms of Use require minimum 3 seconds between requests.
        We use 3.5 seconds to ensure compliance even with timing variations.
        """
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        # Always enforce minimum delay
        MIN_DELAY = 3.5  # Guarantee minimum 3.5 seconds
        if time_since_last < MIN_DELAY:
            sleep_time = MIN_DELAY - time_since_last
            logger.info(f"ArXiv throttle: waiting {sleep_time:.2f}s (time since last: {time_since_last:.2f}s)")
            time.sleep(sleep_time)
        else:
            logger.debug(f"ArXiv throttle: no wait needed (time since last: {time_since_last:.2f}s)")
        
        self.last_request_time = time.time()
    
    def _make_request_with_retry(self, params: Dict, max_retries: int = 3) -> Optional[requests.Response]:
        """
        Make HTTP request with retry logic for network errors
        
        Args:
            params: Request parameters
            max_retries: Maximum number of retry attempts
            
        Returns:
            Response object or None if all retries failed
        """
        for attempt in range(max_retries + 1):
            try:
                response = self.session.get(self.base_url, params=params, timeout=30)
                response.raise_for_status()
                
                # Validate response content
                if not response.text.strip():
                    raise ValueError("Empty response received")
                
                return response
                
            except requests.exceptions.RequestException as e:
                if attempt < max_retries:
                    wait_time = 2 ** attempt  # Exponential backoff
                    logger.warning(f"Request failed (attempt {attempt + 1}/{max_retries + 1}): {e}")
                    logger.info(f"Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"All retry attempts failed: {e}")
                    return None
            except Exception as e:
                logger.error(f"Unexpected error in request: {e}")
                return None
        
        return None
    
    def _build_query(self, query: str = None, categories: List[str] = None, 
                    start_date: datetime = None, end_date: datetime = None) -> str:
        """
        Build ArXiv API search query string
        
        Args:
            query: Keywords to search for
            categories: Categories to include
            start_date: Start date for submittedDate filter
            end_date: End date for submittedDate filter
            
        Returns:
            Formatted query string for ArXiv API
        """
        query_parts = []
        
        # Add category constraints
        if categories:
            cat_queries = [f"cat:{cat}" for cat in categories]
            cat_query = " OR ".join(cat_queries)
            query_parts.append(f"({cat_query})")
        
        # Add keyword search
        if query:
            # Check if query already contains field prefixes (ti:, abs:, au:, cat:, all:)
            field_prefixes = ['ti:', 'abs:', 'au:', 'cat:', 'all:', 'jr:', 'co:']
            has_prefix = any(prefix in query for prefix in field_prefixes)
            
            if has_prefix:
                # Query already has field prefixes, use as-is
                query_parts.append(query)
            elif ' OR ' in query or ' AND ' in query:
                # Handle complex queries with boolean operators
                # Split by OR and wrap each term
                terms = []
                for or_part in query.split(' OR '):
                    or_part = or_part.strip()
                    # Clean individual term
                    clean_term = re.sub(r'[^\w\s\-\.]', ' ', or_part)
                    clean_term = ' '.join(clean_term.split())
                    if clean_term:
                        # Quote multi-word terms
                        if ' ' in clean_term:
                            terms.append(f'all:"{clean_term}"')
                        else:
                            terms.append(f'all:{clean_term}')
                if terms:
                    query_parts.append(f"({' OR '.join(terms)})")
            else:
                # Simple query without boolean operators
                clean_query = re.sub(r'[^\w\s\-\.]', ' ', query)
                clean_query = ' '.join(clean_query.split())  # Normalize whitespace
                if clean_query:
                    query_parts.append(f"all:{clean_query}")
        
        # Add date range filter
        if start_date and end_date:
            # Format dates as YYYYMMDD for ArXiv API
            start_str = start_date.strftime('%Y%m%d')
            end_str = end_date.strftime('%Y%m%d')
            date_filter = f"submittedDate:[{start_str} TO {end_str}]"
            query_parts.append(date_filter)
            logger.info(f"Added date filter: {date_filter}")
        
        final_query = " AND ".join(query_parts) if query_parts else "cat:cs.AI"
        logger.debug(f"Built query: {final_query}")
        
        return final_query
    
    def _filter_relevant_papers(self, papers: List[ArxivPaper], query: str) -> List[ArxivPaper]:
        """
        Filter papers based on relevance to the search query
        
        Args:
            papers: List of papers to filter
            query: Original search query
            
        Returns:
            List of relevant papers
        """
        # Extract key terms from query
        query_lower = query.lower()
        
        # Define relevance keywords for prompt engineering domain
        core_keywords = {
            'prompt', 'prompting', 'in-context', 'few-shot', 'zero-shot', 
            'chain-of-thought', 'chain of thought', 'cot', 'icl',
            'demonstration', 'exemplar', 'instruction', 'tuning'
        }
        
        # Extract any specific terms from the query
        query_terms = set()
        for term in query_lower.split():
            cleaned = re.sub(r'[^\w\-]', '', term)
            if cleaned and len(cleaned) > 2:
                query_terms.add(cleaned)
        
        filtered_papers = []
        
        for paper in papers:
            title_lower = paper.title.lower()
            abstract_lower = paper.abstract.lower()
            
            # Check for exact query terms in title or abstract
            relevance_score = 0
            
            # High priority: title matches
            for term in query_terms:
                if term in title_lower:
                    relevance_score += 3
                elif term in abstract_lower[:500]:  # First 500 chars of abstract
                    relevance_score += 1
            
            # Medium priority: core keyword matches
            for keyword in core_keywords:
                if keyword in title_lower:
                    relevance_score += 2
                elif keyword in abstract_lower[:500]:
                    relevance_score += 0.5
            
            # Include paper if it has reasonable relevance
            if relevance_score >= 2:  # Threshold for relevance
                filtered_papers.append(paper)
                logger.debug(f"✅ Relevant (score={relevance_score:.1f}): {paper.title[:60]}...")
            else:
                logger.debug(f"❌ Filtered (score={relevance_score:.1f}): {paper.title[:60]}...")
        
        return filtered_papers
    
    def _parse_entry(self, entry, namespaces) -> Optional[ArxivPaper]:
        """
        Parse a single paper entry from XML
        
        Args:
            entry: XML entry element
            namespaces: XML namespaces dict
            
        Returns:
            ArxivPaper object or None if parsing failed
        """
        try:
            # Extract ArXiv ID
            id_elem = entry.find('atom:id', namespaces)
            if id_elem is None:
                logger.warning("No ID found in entry")
                return None
            
            # Extract ArXiv ID from URL (e.g., http://arxiv.org/abs/2301.12345v1)
            arxiv_id_match = re.search(r'(\d+\.\d+)(v\d+)?$', id_elem.text)
            if arxiv_id_match:
                arxiv_id = arxiv_id_match.group(1)  # Just the main ID without version
            else:
                logger.warning(f"Could not extract ArXiv ID from: {id_elem.text}")
                return None
            
            # Extract title
            title_elem = entry.find('atom:title', namespaces)
            title = title_elem.text.strip() if title_elem is not None else ""
            # Clean up title formatting
            title = re.sub(r'\s+', ' ', title)
            
            # Extract abstract (summary)
            summary_elem = entry.find('atom:summary', namespaces)
            abstract = summary_elem.text.strip() if summary_elem is not None else ""
            # Clean up abstract formatting
            abstract = re.sub(r'\s+', ' ', abstract)
            
            # Extract authors
            authors = []
            author_elems = entry.findall('atom:author', namespaces)
            for author_elem in author_elems:
                name_elem = author_elem.find('atom:name', namespaces)
                if name_elem is not None:
                    authors.append(name_elem.text.strip())
            
            # Extract categories (primary and all)
            categories = []
            category_elems = entry.findall('atom:category', namespaces)
            for cat_elem in category_elems:
                term = cat_elem.get('term')
                if term:
                    categories.append(term)
            
            # Extract dates
            published_elem = entry.find('atom:published', namespaces)
            published_date = self._parse_datetime(published_elem.text) if published_elem is not None else datetime.now()
            
            updated_elem = entry.find('atom:updated', namespaces)
            updated_date = self._parse_datetime(updated_elem.text) if updated_elem is not None else published_date
            
            # Extract URLs
            pdf_url = ""
            abs_url = f"http://arxiv.org/abs/{arxiv_id}"
            
            link_elems = entry.findall('atom:link', namespaces)
            for link_elem in link_elems:
                if link_elem.get('type') == 'application/pdf':
                    pdf_url = link_elem.get('href', '')
                elif link_elem.get('rel') == 'alternate':
                    abs_url = link_elem.get('href', abs_url)
            
            # Ensure PDF URL is available - use the full URL from ArXiv without version
            if not pdf_url:
                # Use the full ID with version from the original URL for PDF
                full_id_match = re.search(r'(\d+\.\d+v\d+)$', id_elem.text)
                if full_id_match:
                    full_id = full_id_match.group(1)
                    pdf_url = f"http://arxiv.org/pdf/{full_id}.pdf"
                else:
                    pdf_url = f"http://arxiv.org/pdf/{arxiv_id}.pdf"
            
            return ArxivPaper(
                arxiv_id=arxiv_id,
                title=title,
                abstract=abstract,
                authors=authors,
                categories=categories,
                pdf_url=pdf_url,
                abs_url=abs_url,
                published_date=published_date,
                updated_date=updated_date
            )
            
        except Exception as e:
            logger.error(f"Error parsing entry: {e}")
            return None
    
    def _search_all_papers(self, query: str, categories: List[str], 
                          sort_by: str, sort_order: str,
                          start_date: datetime = None, end_date: datetime = None) -> List[ArxivPaper]:
        """
        Search and collect ALL available papers (no limit)
        Uses pagination to fetch all results
        
        Args:
            query: Search query
            categories: Categories to search
            sort_by: Sort method
            sort_order: Sort order
            
        Returns:
            List of ALL available papers
        """
        all_papers = []
        batch_size = 2000  # Max allowed by arXiv API
        start_index = 0
        consecutive_empty = 0
        max_empty_batches = 3
        
        logger.info(f"Starting full collection for categories: {categories}")
        logger.info("This will collect ALL available papers - may take a while...")
        
        search_query = self._build_query(query, categories, start_date, end_date)
        
        while True:
            # Throttle requests
            self._throttle()
            
            logger.info(f"Fetching batch starting at index {start_index}...")
            
            params = {
                'search_query': search_query,
                'start': start_index,
                'max_results': batch_size,
                'sortBy': sort_by,
                'sortOrder': sort_order
            }
            
            response = self._make_request_with_retry(params)
            if not response:
                logger.error(f"Failed to fetch batch at index {start_index}")
                break
            
            # Parse the batch
            batch_papers = self.parse_atom_feed(response.text)
            
            if not batch_papers:
                consecutive_empty += 1
                logger.warning(f"Empty batch received (attempt {consecutive_empty}/{max_empty_batches})")
                
                if consecutive_empty >= max_empty_batches:
                    logger.info("Multiple empty batches - reached end of results")
                    break
            else:
                consecutive_empty = 0
                all_papers.extend(batch_papers)
                logger.info(f"Batch complete: fetched {len(batch_papers)} papers, total: {len(all_papers)}")
                
                # If we got less than batch_size, we've reached the end
                if len(batch_papers) < batch_size:
                    logger.info("Received partial batch - reached end of results")
                    break
            
            start_index += batch_size
            
            # Safety check to prevent infinite loops
            if start_index > 1000000:  # More than 1M papers is unlikely
                logger.warning("Safety limit reached - stopping collection")
                break
        
        logger.info(f"Full collection complete: {len(all_papers)} papers collected")
        return all_papers
    
    def _parse_datetime(self, date_str: str) -> datetime:
        """
        Parse datetime string from ArXiv API
        
        Args:
            date_str: Date string from API
            
        Returns:
            Parsed datetime object
        """
        try:
            # Handle different datetime formats from arXiv
            if date_str.endswith('Z'):
                return datetime.fromisoformat(date_str.replace('Z', '+00:00'))
            elif '+' in date_str or date_str.endswith('00:00'):
                return datetime.fromisoformat(date_str)
            else:
                # Assume UTC if no timezone info
                return datetime.fromisoformat(date_str + '+00:00')
        except Exception as e:
            logger.warning(f"Could not parse datetime '{date_str}': {e}")
            return datetime.now()
    
    def get_recent_papers(self, days: int = 7, categories: List[str] = None, 
                         max_results: int = None) -> List[ArxivPaper]:
        """
        Get recent papers from the last N days
        
        Args:
            days: Number of days to look back
            categories: Categories to search in
            max_results: Maximum number of papers to return
            
        Returns:
            List of recent ArxivPaper objects
        """
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        logger.info(f"Fetching papers from the last {days} days")
        return self.fetch_by_date_range(start_date, end_date, categories, max_results)
    
    def get_papers_by_date_range(self, start_date: datetime, end_date: datetime, 
                                categories: List[str] = None, max_results: int = None) -> List[ArxivPaper]:
        """
        Get papers within a specific date range
        
        Args:
            start_date: Start date for papers
            end_date: End date for papers
            categories: Categories to search in (optional)
            max_results: Maximum number of papers to return
            
        Returns:
            List of ArxivPaper objects
        """
        logger.info(f"Fetching papers from {start_date.date()} to {end_date.date()}")
        return self.fetch_by_date_range(start_date, end_date, categories, max_results)

if __name__ == "__main__":
    # Test the enhanced ArXiv client
    print("Testing ArXiv Client...")
    
    try:
        client = ArxivClient()
        
        # Test search for AI papers
        print("\n=== Testing search_papers ===")
        papers = client.search_papers(
            query="artificial intelligence",
            categories=['cs.AI', 'cs.LG'], 
            max_results=5
        )
        
        print(f"Found {len(papers)} AI papers:")
        for i, paper in enumerate(papers, 1):
            print(f"\n{i}. {paper.title}")
            print(f"   ArXiv ID: {paper.arxiv_id}")
            print(f"   Authors: {', '.join(paper.authors[:3])}{'...' if len(paper.authors) > 3 else ''}")
            print(f"   Categories: {', '.join(paper.categories)}")
            print(f"   Published: {paper.published_date.strftime('%Y-%m-%d')}")
            print(f"   Abstract: {paper.abstract[:150]}...")
            print(f"   PDF: {paper.pdf_url}")
        
        # Test date range fetch
        print("\n=== Testing fetch_by_date_range ===")
        from datetime import datetime, timedelta
        end_date = datetime.now()
        start_date = end_date - timedelta(days=7)
        
        recent_papers = client.fetch_by_date_range(
            start_date=start_date,
            end_date=end_date,
            categories=['cs.AI'],
            max_results=3
        )
        
        print(f"Found {len(recent_papers)} papers from last 7 days:")
        for paper in recent_papers:
            print(f"- {paper.title} ({paper.published_date.strftime('%Y-%m-%d')})")
        
        print("\n✅ ArXiv client test completed successfully!")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()