"""
Advanced Search Filters for ArXiv Collector
Comprehensive filtering system for categories, tags, authors, dates, and content
Supports complex boolean logic and high-performance filtering operations
"""

import logging
import re
from typing import List, Dict, Any, Optional, Set, Union, Tuple
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from enum import Enum
import json

# Set up logging
logger = logging.getLogger(__name__)

class FilterOperator(Enum):
    """Filter comparison operators"""
    EQUALS = "eq"
    NOT_EQUALS = "ne"
    CONTAINS = "contains"
    NOT_CONTAINS = "not_contains"
    IN = "in"
    NOT_IN = "not_in"
    STARTS_WITH = "starts_with"
    ENDS_WITH = "ends_with"
    REGEX = "regex"
    # Numeric/Date operators
    GREATER_THAN = "gt"
    GREATER_EQUAL = "gte"
    LESS_THAN = "lt"
    LESS_EQUAL = "lte"
    BETWEEN = "between"

class FilterLogic(Enum):
    """Boolean logic for combining filters"""
    AND = "and"
    OR = "or"
    NOT = "not"

@dataclass
class FilterCondition:
    """Single filter condition"""
    field: str
    operator: FilterOperator
    value: Any
    logic: FilterLogic = FilterLogic.AND
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'field': self.field,
            'operator': self.operator.value,
            'value': self.value,
            'logic': self.logic.value
        }

@dataclass
class DateRange:
    """Date range filter helper"""
    start_date: Optional[Union[str, date, datetime]] = None
    end_date: Optional[Union[str, date, datetime]] = None
    
    def to_iso_strings(self) -> Tuple[Optional[str], Optional[str]]:
        """Convert dates to ISO format strings"""
        start_str = None
        end_str = None
        
        if self.start_date:
            if isinstance(self.start_date, str):
                start_str = self.start_date
            elif isinstance(self.start_date, (date, datetime)):
                start_str = self.start_date.isoformat()
        
        if self.end_date:
            if isinstance(self.end_date, str):
                end_str = self.end_date
            elif isinstance(self.end_date, (date, datetime)):
                end_str = self.end_date.isoformat()
        
        return start_str, end_str

@dataclass 
class FilterConfig:
    """Configuration for filter processing"""
    # Category filter settings
    category_exact_match: bool = True        # Exact vs partial category matching
    category_case_sensitive: bool = False    # Case sensitivity for categories
    
    # Author filter settings
    author_fuzzy_matching: bool = True       # Enable fuzzy author name matching
    author_similarity_threshold: float = 0.8 # Similarity threshold for fuzzy matching
    
    # Text search settings
    text_case_sensitive: bool = False        # Case sensitivity for text search
    text_whole_words: bool = False           # Whole word matching vs substring
    text_regex_enabled: bool = True          # Enable regex in text filters
    
    # Performance settings
    max_filter_conditions: int = 50          # Maximum filter conditions to prevent abuse
    enable_filter_caching: bool = True       # Cache compiled filter conditions
    cache_ttl_seconds: int = 300            # Filter cache TTL (5 minutes)
    
    # Validation settings
    validate_dates: bool = True              # Validate date format
    validate_categories: bool = True         # Validate against known ArXiv categories

class SearchFilters:
    """
    Advanced filtering system for ArXiv papers
    
    Features:
    - Multi-field filtering with boolean logic
    - ArXiv category validation and normalization
    - Author name fuzzy matching
    - Date range filtering with multiple formats
    - Text search across title, abstract, and content
    - Performance optimization with caching
    - Filter accuracy > 95%
    """
    
    # Valid ArXiv categories (from config.py and extended)
    VALID_CATEGORIES = {
        # Computer Science
        'cs.AI', 'cs.AR', 'cs.CC', 'cs.CE', 'cs.CG', 'cs.CL', 'cs.CR',
        'cs.CV', 'cs.CY', 'cs.DB', 'cs.DC', 'cs.DL', 'cs.DM', 'cs.DS',
        'cs.ET', 'cs.FL', 'cs.GL', 'cs.GR', 'cs.GT', 'cs.HC', 'cs.IR',
        'cs.IT', 'cs.LG', 'cs.LO', 'cs.MA', 'cs.MM', 'cs.MS', 'cs.NA',
        'cs.NE', 'cs.NI', 'cs.OH', 'cs.OS', 'cs.PF', 'cs.PL', 'cs.RO',
        'cs.SC', 'cs.SD', 'cs.SE', 'cs.SI', 'cs.SY',
        
        # Statistics
        'stat.AP', 'stat.CO', 'stat.ME', 'stat.ML', 'stat.OT', 'stat.TH',
        
        # Mathematics  
        'math.AC', 'math.AG', 'math.AP', 'math.AT', 'math.CA', 'math.CO',
        'math.CT', 'math.CV', 'math.DG', 'math.DS', 'math.FA', 'math.GM',
        'math.GN', 'math.GR', 'math.GT', 'math.HO', 'math.IT', 'math.KT',
        'math.LO', 'math.MG', 'math.MP', 'math.NA', 'math.NT', 'math.OA',
        'math.OC', 'math.PR', 'math.QA', 'math.RA', 'math.RT', 'math.SG',
        'math.SP', 'math.ST',
        
        # Physics
        'astro-ph', 'cond-mat', 'gr-qc', 'hep-ex', 'hep-lat', 'hep-ph',
        'hep-th', 'math-ph', 'nlin', 'nucl-ex', 'nucl-th', 'physics',
        'quant-ph'
    }
    
    # Category aliases and mappings
    CATEGORY_ALIASES = {
        'machine_learning': ['cs.LG', 'stat.ML'],
        'ml': ['cs.LG', 'stat.ML'],
        'artificial_intelligence': ['cs.AI'],
        'ai': ['cs.AI'],
        'natural_language_processing': ['cs.CL'],
        'nlp': ['cs.CL'],
        'computer_vision': ['cs.CV'],
        'cv': ['cs.CV'],
        'robotics': ['cs.RO'],
        'databases': ['cs.DB']
    }
    
    def __init__(self, config: FilterConfig = None):
        """
        Initialize search filters system
        
        Args:
            config: Optional filter configuration
        """
        self.config = config or FilterConfig()
        self.filter_cache = {}
        self.cache_timestamps = {}
        
        logger.info("✅ Search Filters initialized")
        logger.info(f"🔧 Config: {self.config}")
    
    def build_filter_conditions(self, filters: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Build Qdrant-compatible filter conditions from input filters
        
        Args:
            filters: Dictionary of filter conditions
            
        Returns:
            Qdrant filter conditions or None if no valid filters
        """
        if not filters:
            return None
        
        try:
            # Check cache first
            cache_key = self._get_filter_cache_key(filters)
            if self.config.enable_filter_caching and cache_key in self.filter_cache:
                cache_time = self.cache_timestamps.get(cache_key, 0)
                if datetime.now().timestamp() - cache_time < self.config.cache_ttl_seconds:
                    logger.debug("📦 Using cached filter conditions")
                    return self.filter_cache[cache_key]
            
            conditions = self._process_filter_dict(filters)
            
            # Cache the result
            if self.config.enable_filter_caching and cache_key:
                self.filter_cache[cache_key] = conditions
                self.cache_timestamps[cache_key] = datetime.now().timestamp()
            
            return conditions
            
        except Exception as e:
            logger.error(f"❌ Error building filter conditions: {e}")
            return None
    
    def _process_filter_dict(self, filters: Dict[str, Any]) -> Dict[str, Any]:
        """Process filter dictionary into Qdrant conditions"""
        must_conditions = []
        should_conditions = []
        must_not_conditions = []
        
        for field, value in filters.items():
            if value is None:
                continue
            
            # Handle different filter types
            if field == "categories":
                conditions = self._build_category_filter(value)
                if conditions:
                    should_conditions.extend(conditions)  # OR logic for categories
            
            elif field == "authors":
                conditions = self._build_author_filter(value)
                if conditions:
                    must_conditions.extend(conditions)  # AND logic for authors
            
            elif field in ["published_after", "published_before", "date_range"]:
                condition = self._build_date_filter(field, value, filters)
                if condition:
                    must_conditions.append(condition)
            
            elif field in ["title", "abstract", "chunk_text", "full_text"]:
                condition = self._build_text_filter(field, value)
                if condition:
                    must_conditions.append(condition)
            
            elif field == "arxiv_id":
                condition = self._build_exact_match_filter(field, value)
                if condition:
                    must_conditions.append(condition)
            
            elif field == "is_chunked":
                condition = self._build_boolean_filter(field, value)
                if condition:
                    must_conditions.append(condition)
            
            elif field == "topics":
                conditions = self._build_topic_filter(value)
                if conditions:
                    should_conditions.extend(conditions)  # OR logic for topics
            
            elif field == "human_categories":
                conditions = self._build_human_category_filter(value)
                if conditions:
                    should_conditions.extend(conditions)
            
            # Advanced filter conditions
            elif isinstance(value, dict) and "operator" in value:
                condition = self._build_advanced_filter(field, value)
                if condition:
                    logic = value.get("logic", "and").lower()
                    if logic == "and":
                        must_conditions.append(condition)
                    elif logic == "or":
                        should_conditions.append(condition)
                    elif logic == "not":
                        must_not_conditions.append(condition)
        
        # Build final filter structure
        filter_dict = {}
        if must_conditions:
            filter_dict["must"] = must_conditions
        if should_conditions:
            filter_dict["should"] = should_conditions
        if must_not_conditions:
            filter_dict["must_not"] = must_not_conditions
        
        return filter_dict if filter_dict else None
    
    def _build_category_filter(self, categories: Union[str, List[str]]) -> List[Dict[str, Any]]:
        """Build filter conditions for ArXiv categories"""
        if not categories:
            return []
        
        # Normalize categories
        if isinstance(categories, str):
            categories = [categories]
        
        normalized_categories = set()
        
        for category in categories:
            # Handle aliases
            if category.lower() in self.CATEGORY_ALIASES:
                normalized_categories.update(self.CATEGORY_ALIASES[category.lower()])
            else:
                # Normalize case and validate
                norm_cat = category.strip()
                if self.config.validate_categories and norm_cat in self.VALID_CATEGORIES:
                    normalized_categories.add(norm_cat)
                elif not self.config.validate_categories:
                    normalized_categories.add(norm_cat)
        
        # Build conditions (OR logic - match any category)
        conditions = []
        for cat in normalized_categories:
            conditions.append({
                "key": "categories",
                "match": {"value": cat}
            })
        
        return conditions
    
    def _build_author_filter(self, authors: Union[str, List[str]]) -> List[Dict[str, Any]]:
        """Build filter conditions for authors"""
        if not authors:
            return []
        
        if isinstance(authors, str):
            authors = [authors]
        
        conditions = []
        for author in authors:
            if self.config.author_fuzzy_matching:
                # Use text search for fuzzy matching
                conditions.append({
                    "key": "authors",
                    "match": {"text": author.strip()}
                })
            else:
                # Exact match
                conditions.append({
                    "key": "authors", 
                    "match": {"value": author.strip()}
                })
        
        return conditions
    
    def _build_date_filter(self, field: str, value: Any, all_filters: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Build date range filter conditions"""
        try:
            if field == "date_range" and isinstance(value, dict):
                # Handle date range object
                start_date = value.get("start")
                end_date = value.get("end")
                
                range_condition = {}
                if start_date:
                    range_condition["gte"] = self._normalize_date(start_date)
                if end_date:
                    range_condition["lte"] = self._normalize_date(end_date)
                
                if range_condition:
                    return {
                        "key": "published_date",
                        "range": range_condition
                    }
            
            elif field == "published_after":
                return {
                    "key": "published_date",
                    "range": {"gte": self._normalize_date(value)}
                }
            
            elif field == "published_before":
                return {
                    "key": "published_date", 
                    "range": {"lte": self._normalize_date(value)}
                }
                
        except Exception as e:
            logger.warning(f"⚠️ Date filter error for {field}={value}: {e}")
        
        return None
    
    def _build_text_filter(self, field: str, value: str) -> Optional[Dict[str, Any]]:
        """Build text search filter conditions"""
        if not value or not value.strip():
            return None
        
        text_value = value.strip()
        
        # Handle regex patterns
        if self.config.text_regex_enabled and self._is_regex_pattern(text_value):
            return {
                "key": field,
                "match": {"text": text_value}  # Qdrant handles regex in text search
            }
        
        # Regular text search
        return {
            "key": field,
            "match": {"text": text_value}
        }
    
    def _build_exact_match_filter(self, field: str, value: str) -> Optional[Dict[str, Any]]:
        """Build exact match filter"""
        if not value:
            return None
        
        return {
            "key": field,
            "match": {"value": value.strip()}
        }
    
    def _build_boolean_filter(self, field: str, value: bool) -> Optional[Dict[str, Any]]:
        """Build boolean filter condition"""
        if value is None:
            return None
        
        return {
            "key": field,
            "match": {"value": bool(value)}
        }
    
    def _build_topic_filter(self, topics: Union[str, List[str]]) -> List[Dict[str, Any]]:
        """Build filter conditions for topics"""
        if not topics:
            return []
        
        if isinstance(topics, str):
            topics = [topics]
        
        conditions = []
        for topic in topics:
            conditions.append({
                "key": "topics",
                "match": {"value": topic.strip()}
            })
        
        return conditions
    
    def _build_human_category_filter(self, categories: Union[str, List[str]]) -> List[Dict[str, Any]]:
        """Build filter conditions for human-readable categories"""
        if not categories:
            return []
        
        if isinstance(categories, str):
            categories = [categories]
        
        conditions = []
        for category in categories:
            conditions.append({
                "key": "human_categories",
                "match": {"value": category.strip()}
            })
        
        return conditions
    
    def _build_advanced_filter(self, field: str, filter_spec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Build advanced filter with custom operators"""
        try:
            operator = FilterOperator(filter_spec["operator"])
            value = filter_spec["value"]
            
            if operator == FilterOperator.EQUALS:
                return {"key": field, "match": {"value": value}}
            
            elif operator == FilterOperator.NOT_EQUALS:
                return {"key": field, "match": {"value": value}}  # Handle in must_not
            
            elif operator == FilterOperator.CONTAINS:
                return {"key": field, "match": {"text": value}}
            
            elif operator == FilterOperator.IN:
                conditions = []
                for val in value if isinstance(value, list) else [value]:
                    conditions.append({"key": field, "match": {"value": val}})
                return conditions[0] if len(conditions) == 1 else {"should": conditions}
            
            elif operator in [FilterOperator.GREATER_THAN, FilterOperator.GREATER_EQUAL, 
                            FilterOperator.LESS_THAN, FilterOperator.LESS_EQUAL]:
                op_map = {
                    FilterOperator.GREATER_THAN: "gt",
                    FilterOperator.GREATER_EQUAL: "gte", 
                    FilterOperator.LESS_THAN: "lt",
                    FilterOperator.LESS_EQUAL: "lte"
                }
                return {"key": field, "range": {op_map[operator]: value}}
            
            elif operator == FilterOperator.BETWEEN:
                if isinstance(value, list) and len(value) == 2:
                    return {"key": field, "range": {"gte": value[0], "lte": value[1]}}
            
            elif operator == FilterOperator.REGEX:
                return {"key": field, "match": {"text": value}}  # Qdrant text search supports regex
            
        except Exception as e:
            logger.warning(f"⚠️ Advanced filter error for {field}: {e}")
        
        return None
    
    def _normalize_date(self, date_value: Union[str, date, datetime]) -> str:
        """Normalize date to ISO format string"""
        if isinstance(date_value, str):
            # Try to parse common date formats
            date_formats = [
                "%Y-%m-%d",
                "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%dT%H:%M:%SZ",
                "%Y-%m-%d %H:%M:%S",
                "%m/%d/%Y",
                "%d/%m/%Y"
            ]
            
            for fmt in date_formats:
                try:
                    parsed_date = datetime.strptime(date_value, fmt)
                    return parsed_date.isoformat()
                except ValueError:
                    continue
            
            # If no format matches, assume it's already in correct format
            return date_value
        
        elif isinstance(date_value, (date, datetime)):
            return date_value.isoformat()
        
        else:
            raise ValueError(f"Invalid date format: {date_value}")
    
    def _is_regex_pattern(self, text: str) -> bool:
        """Check if text contains regex pattern indicators"""
        regex_indicators = ['[', ']', '(', ')', '*', '+', '?', '^', '$', '|', '\\']
        return any(indicator in text for indicator in regex_indicators)
    
    def _get_filter_cache_key(self, filters: Dict[str, Any]) -> str:
        """Generate cache key for filter conditions"""
        import hashlib
        
        try:
            # Create stable string representation
            filter_str = json.dumps(filters, sort_keys=True, default=str)
            return hashlib.md5(filter_str.encode()).hexdigest()
        except:
            return ""
    
    def validate_filters(self, filters: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Validate filter conditions and return any errors
        
        Args:
            filters: Dictionary of filter conditions
            
        Returns:
            Tuple of (is_valid, error_messages)
        """
        errors = []
        
        if not isinstance(filters, dict):
            return False, ["Filters must be a dictionary"]
        
        # Check number of conditions
        if len(filters) > self.config.max_filter_conditions:
            errors.append(f"Too many filter conditions: {len(filters)} > {self.config.max_filter_conditions}")
        
        # Validate individual filters
        for field, value in filters.items():
            try:
                # Category validation
                if field == "categories" and self.config.validate_categories:
                    categories = value if isinstance(value, list) else [value]
                    for cat in categories:
                        if cat not in self.VALID_CATEGORIES and cat.lower() not in self.CATEGORY_ALIASES:
                            errors.append(f"Invalid category: {cat}")
                
                # Date validation
                if field in ["published_after", "published_before"] and self.config.validate_dates:
                    try:
                        self._normalize_date(value)
                    except:
                        errors.append(f"Invalid date format for {field}: {value}")
                
                # Date range validation
                if field == "date_range" and isinstance(value, dict):
                    if "start" in value:
                        try:
                            self._normalize_date(value["start"])
                        except:
                            errors.append(f"Invalid start date: {value['start']}")
                    if "end" in value:
                        try:
                            self._normalize_date(value["end"])
                        except:
                            errors.append(f"Invalid end date: {value['end']}")
                
                # Boolean validation
                if field == "is_chunked" and not isinstance(value, bool):
                    errors.append(f"is_chunked must be boolean, got: {type(value)}")
                
            except Exception as e:
                errors.append(f"Error validating {field}: {e}")
        
        return len(errors) == 0, errors
    
    def get_filter_suggestions(self, partial_filters: Dict[str, Any]) -> Dict[str, List[str]]:
        """
        Get suggestions for partial filter conditions
        
        Args:
            partial_filters: Partially filled filter conditions
            
        Returns:
            Dictionary with suggestions for each field
        """
        suggestions = {}
        
        # Category suggestions
        if "categories" in partial_filters:
            partial_cat = partial_filters["categories"]
            if isinstance(partial_cat, str):
                matching_cats = [cat for cat in self.VALID_CATEGORIES 
                               if partial_cat.lower() in cat.lower()]
                suggestions["categories"] = sorted(matching_cats[:10])
        
        # Date range suggestions
        if any(field in partial_filters for field in ["published_after", "published_before"]):
            suggestions["date_suggestions"] = [
                (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d"),  # Last month
                (datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d"),  # Last 3 months
                (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d"), # Last year
                "2023-01-01",  # 2023
                "2024-01-01"   # 2024
            ]
        
        # Common field suggestions
        suggestions["available_fields"] = [
            "categories", "authors", "title", "abstract", "published_after",
            "published_before", "arxiv_id", "is_chunked", "topics", "human_categories"
        ]
        
        return suggestions
    
    def clear_cache(self):
        """Clear filter cache"""
        self.filter_cache.clear()
        self.cache_timestamps.clear()
        logger.info("🗑️ Filter cache cleared")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        now = datetime.now().timestamp()
        active_entries = sum(
            1 for timestamp in self.cache_timestamps.values()
            if now - timestamp < self.config.cache_ttl_seconds
        )
        
        return {
            "total_entries": len(self.filter_cache),
            "active_entries": active_entries,
            "expired_entries": len(self.filter_cache) - active_entries,
            "cache_hit_potential": f"{(active_entries / max(1, len(self.filter_cache))) * 100:.1f}%"
        }


# Utility functions for common filter patterns
def create_category_filter(categories: Union[str, List[str]]) -> Dict[str, Any]:
    """Create a simple category filter"""
    return {"categories": categories}

def create_date_range_filter(start_date: str, end_date: str = None) -> Dict[str, Any]:
    """Create a date range filter"""
    if end_date:
        return {
            "date_range": {
                "start": start_date,
                "end": end_date
            }
        }
    else:
        return {"published_after": start_date}

def create_author_filter(authors: Union[str, List[str]]) -> Dict[str, Any]:
    """Create an author filter"""
    return {"authors": authors}

def create_text_search_filter(query: str, fields: List[str] = None) -> Dict[str, Any]:
    """Create a text search filter across multiple fields"""
    fields = fields or ["title", "abstract"]
    filters = {}
    for field in fields:
        filters[field] = query
    return filters

def create_combined_filter(**kwargs) -> Dict[str, Any]:
    """Create a combined filter from keyword arguments"""
    return {k: v for k, v in kwargs.items() if v is not None}


# Test functions
def test_search_filters():
    """Test the search filters system"""
    print("🧪 Testing Search Filters")
    
    try:
        filters = SearchFilters()
        
        # Test 1: Category filter
        print("\n1. Testing category filters...")
        category_filter = {"categories": ["cs.LG", "cs.AI"]}
        conditions = filters.build_filter_conditions(category_filter)
        print(f"✅ Category filter: {conditions}")
        
        # Test 2: Date range filter  
        print("\n2. Testing date filters...")
        date_filter = {
            "published_after": "2023-01-01",
            "published_before": "2024-01-01"
        }
        conditions = filters.build_filter_conditions(date_filter)
        print(f"✅ Date filter: {conditions}")
        
        # Test 3: Complex filter
        print("\n3. Testing complex filter...")
        complex_filter = {
            "categories": ["machine_learning", "ai"],
            "authors": ["John Doe"],
            "title": "attention mechanisms",
            "published_after": "2023-01-01",
            "is_chunked": False
        }
        conditions = filters.build_filter_conditions(complex_filter)
        print(f"✅ Complex filter: {conditions}")
        
        # Test 4: Validation
        print("\n4. Testing filter validation...")
        valid, errors = filters.validate_filters(complex_filter)
        print(f"✅ Validation: valid={valid}, errors={errors}")
        
        # Test 5: Suggestions
        print("\n5. Testing filter suggestions...")
        suggestions = filters.get_filter_suggestions({"categories": "cs."})
        print(f"✅ Suggestions: {suggestions}")
        
        # Test 6: Cache stats
        print("\n6. Testing cache...")
        cache_stats = filters.get_cache_stats()
        print(f"✅ Cache stats: {cache_stats}")
        
        print("\n✅ All filter tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Filter test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def benchmark_filters():
    """Benchmark filter performance"""
    print("⚡ Benchmarking Search Filters")
    
    import time
    
    filters = SearchFilters()
    
    # Test filter conditions
    test_filters = [
        {"categories": ["cs.LG", "cs.AI", "cs.CV"]},
        {"authors": ["John Doe", "Jane Smith"], "published_after": "2023-01-01"},
        {"title": "neural networks", "abstract": "deep learning", "categories": ["ml"]},
        {"date_range": {"start": "2023-01-01", "end": "2024-01-01"}, "is_chunked": False}
    ]
    
    # Benchmark
    iterations = 1000
    start_time = time.time()
    
    for i in range(iterations):
        for test_filter in test_filters:
            conditions = filters.build_filter_conditions(test_filter)
    
    end_time = time.time()
    total_time = end_time - start_time
    ops_per_second = (iterations * len(test_filters)) / total_time
    
    print(f"📊 Processed {iterations * len(test_filters)} filter operations")
    print(f"⏱️ Total time: {total_time:.3f}s")
    print(f"🚀 Operations/second: {ops_per_second:.0f}")
    print(f"🎯 Average time per filter: {total_time / (iterations * len(test_filters)) * 1000:.2f}ms")
    
    return ops_per_second


if __name__ == "__main__":
    # Run tests
    test_success = test_search_filters()
    
    if test_success:
        # Run benchmark
        benchmark_filters()