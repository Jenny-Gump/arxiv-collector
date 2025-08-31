# 📚 API Reference Update - Version 3.4.0

**Last Updated**: August 22, 2025

## 🔥 Major Changes in v3.4.0

### ✅ LLM Dependency Removed
- **ContextualEmbedder** no longer requires DeepSeek API
- Switched to mechanical contextualization (concatenation-based)
- Zero external API calls for enrichment process
- 10x faster processing with same expansion ratio

### ✅ Error Handling Improvements
- Fixed undefined variables in HTML processor
- Enhanced PostgreSQL error handling
- Safe success rate calculation with `.get()` method
- SLO monitoring stability improvements

## ⚠️ Important Method Changes

### BGEM3Embedder Method Names
The BGE-M3 embedder uses different method names than standard embedders:

- ❌ `encode()` → ✅ `encode_batch()`
- ❌ `encode_dense()` → ✅ `encode_single()` or `encode_batch()`
- ❌ `encode_sparse()` → ✅ `encode_batch(return_sparse=True)`

## New Classes and Updates

### 🆕 PDFCostTracker

**Location**: `pdf_cost_tracker.py`

Track Firecrawl API usage and costs for PDF processing.

```python
from pdf_cost_tracker import PDFCostTracker

tracker = PDFCostTracker(log_file='logs/firecrawl_usage.jsonl')
```

#### Methods

##### `log_pdf_processing()`
Log PDF processing details with cost tracking.

```python
tracker.log_pdf_processing(
    arxiv_id="2401.12345",
    pages=25,
    markdown_size=150000,
    success=True,
    error=None,
    processing_time=12.5
)
```

**Parameters:**
- `arxiv_id` (str): ArXiv paper ID
- `pages` (int): Number of pages processed
- `markdown_size` (int): Size of resulting markdown in bytes
- `success` (bool): Whether processing was successful
- `error` (str, optional): Error message if failed
- `processing_time` (float, optional): Processing time in seconds

##### `get_statistics()`
Get cost statistics for recent papers.

```python
stats = tracker.get_statistics(last_n=20)
print(f"Total credits used: {stats['total_credits']}")
print(f"Average pages per paper: {stats['avg_pages_per_paper']}")
```

**Returns:**
```python
{
    'papers_processed': 20,
    'total_pages': 301,
    'total_credits': 301,
    'total_markdown_kb': 4567.8,
    'avg_pages_per_paper': 15.05,
    'avg_credits_per_paper': 15.05,
    'success_rate': 95.0,
    'error_count': 1,
    'avg_processing_time': 8.5
}
```

##### `get_daily_usage()`
Get usage statistics grouped by day.

```python
daily_stats = tracker.get_daily_usage()
for date, stats in daily_stats.items():
    print(f"{date}: {stats['papers']} papers, {stats['credits']} credits")
```

##### `estimate_cost()`
Estimate cost for processing given number of pages.

```python
cost = tracker.estimate_cost(pages=100, credit_price=0.001)
print(f"Estimated cost: ${cost:.2f}")
```

---

### 🔄 HybridSearcher (Updated)

**Location**: `hybrid_search.py`

Now properly aliased from `AdvancedHybridSearch` for backward compatibility.

```python
from hybrid_search import HybridSearcher  # Alias for AdvancedHybridSearch
# or
from hybrid_search import AdvancedHybridSearch

# Both work identically
searcher = HybridSearcher()
```

---

### 🆕 BGEMigration

**Location**: `migrate_to_bge_m3.py`

Migrate data from old collection to new BGE-M3 collection.

```python
from migrate_to_bge_m3 import BGEMigration

migration = BGEMigration()
success = migration.migrate(batch_size=10)
```

#### Methods

##### `migrate()`
Migrate papers from old collection to new with BGE-M3 encoding.

```python
success = migration.migrate(batch_size=10)
```

**Parameters:**
- `batch_size` (int): Number of papers to process at once (default: 10)

**Returns:**
- `bool`: True if migration successful, False otherwise

**Process:**
1. Reads from `arxiv_papers_full` (384d vectors)
2. Re-encodes with BGE-M3 (1024d vectors)
3. Stores in `arxiv_bge_m3` collection
4. Adds migration metadata
5. Creates migration report

---

## Updated Configuration

### config.py Updates

```python
# Qdrant Configuration
QDRANT_COLLECTION_NAME = "arxiv_bge_m3"  # Changed from "arxiv_papers_full"

# Reranking Configuration (NEW)
RERANKING_ENABLED = True
RERANKING_TOP_K = 12
RERANKING_MODEL = "BAAI/bge-reranker-v2-m3"
RERANKING_DEVICE = "auto"
```

---

## Updated QdrantManager

### Collection Changes

The `QdrantManager` now defaults to the new BGE-M3 collection:

```python
class QdrantManager:
    DEFAULT_VECTOR_SIZE = 1024  # Changed from 384
    
    def __init__(self, collection_name: str = None, vector_size: int = None):
        self.collection_name = collection_name or config.QDRANT_COLLECTION_NAME
        # Now uses "arxiv_bge_m3" by default
```

### Vector Configuration

New collection configuration:
```python
{
    "dense": {
        "size": 1024,  # BGE-M3 dense vector size
        "distance": "Cosine"
    },
    "sparse": {
        "index": {
            "on_disk": False
        }
    }
}
```

---

## Testing Updates

### New Test Script

**Location**: `test_all_fixes.py`

Comprehensive test suite for all system components:

```python
python3 test_all_fixes.py
```

Tests include:
1. Qdrant connection with new collection
2. HybridSearcher import and instantiation
3. Configuration flags validation
4. Quality metrics with list/dict handling
5. PDF cost tracker functionality
6. BGE-M3 embedder availability

---

## Migration Tools

### Create Production Collection

**Location**: `create_production_bge_collection.py`

```python
python3 create_production_bge_collection.py
```

Creates new `arxiv_bge_m3` collection with:
- 1024-dimensional dense vectors
- Sparse vector support
- Optimized HNSW indexing

### Migrate Data

**Location**: `migrate_to_bge_m3.py`

```python
python3 migrate_to_bge_m3.py
```

Migrates all papers from old to new collection with:
- Batch processing (configurable size)
- Progress tracking
- Error recovery
- Migration report generation

---

## Error Handling Updates

### measure_quality_metrics.py

Enhanced error handling for mixed result types:

```python
for result in results:
    # Handle both dict and list results
    if isinstance(result, dict):
        paper_id = result.get('arxiv_id', '').split('_chunk_')[0]
    elif isinstance(result, list) and len(result) > 0:
        paper_id = result[0].get('arxiv_id', '') if isinstance(result[0], dict) else ''
        paper_id = paper_id.split('_chunk_')[0] if paper_id else ''
    else:
        continue
```

---

## Performance Metrics

### Collection Comparison

| Metric | Old (MiniLM) | New (BGE-M3) |
|--------|--------------|--------------|
| Vector Size | 384d | 1024d |
| Context Window | 512 tokens | 8192 tokens |
| Sparse Support | No | Yes |
| nDCG@10 | ~0.65 | ~0.78 |
| Search Latency | ~200ms | ~250ms |
| Memory Usage | ~2GB | ~5GB |

---

## Breaking Changes

### Collection Name
- **Old**: `arxiv_papers_full`
- **New**: `arxiv_bge_m3`

### Vector Dimensions
- **Old**: 384 dimensions
- **New**: 1024 dimensions

### Import Changes
```python
# Old (would fail)
from hybrid_search import HybridSearch  # Class didn't exist

# New (works)
from hybrid_search import HybridSearcher  # Alias added
from hybrid_search import AdvancedHybridSearch  # Original class
```

---

## Backward Compatibility

### HybridSearcher Alias
Added alias for backward compatibility:
```python
# In hybrid_search.py
HybridSearcher = AdvancedHybridSearch
```

### Migration Path
1. Run migration script to transfer data
2. Update configuration
3. Test with new collection
4. Keep old collection as backup

---

**Last Updated**: August 21, 2025  
**Version**: 3.1  
**Status**: Production Ready