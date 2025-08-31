# System Design v4.1.0 - ArXiv Collector

## 📊 Database Schema

### PostgreSQL Tables

#### raw_papers
```sql
CREATE TABLE raw_papers (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    arxiv_id TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    abstract TEXT,
    authors TEXT[],
    categories TEXT[],
    published_date TIMESTAMP,
    updated_date TIMESTAMP,
    pdf_url TEXT,
    html_url TEXT,
    raw_source TEXT,          -- HTML or PDF content
    markdown_content TEXT,     -- Converted markdown
    full_text TEXT,           -- Extracted plain text
    metadata JSONB,           -- Additional metadata
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

#### paper_chunks
```sql
CREATE TABLE paper_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    paper_id UUID REFERENCES raw_papers(id),
    chunk_index INTEGER NOT NULL,
    chunk_text TEXT NOT NULL,
    enriched_text TEXT,         -- Contextualized text for embeddings
    chunk_metadata JSONB,       -- Contains start_char, end_char
    embedding_id TEXT,          -- Qdrant point ID
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(paper_id, chunk_index)
);
```

**Important**: The `enriched_text` field contains the contextualized version of the chunk used for generating embeddings. Format:
```
{paper_title}\n{abstract}\n{section_path}\n\n{chunk_text}
```

#### raw_images
```sql
CREATE TABLE raw_images (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    paper_id UUID REFERENCES raw_papers(id),
    chunk_id UUID REFERENCES paper_chunks(id),
    image_hash VARCHAR(64) UNIQUE NOT NULL,
    image_data BYTEA,                  -- Binary image data
    image_url TEXT,                     -- Original URL if from HTML
    caption TEXT,                       -- Image caption
    text_position INTEGER,              -- Position in text
    chunk_position INTEGER,             -- Position within chunk
    context TEXT,                       -- Surrounding text
    image_type VARCHAR(50),             -- figure/table/equation
    width INTEGER,
    height INTEGER,
    yandex_disk_url TEXT,              -- Public URL from Yandex
    yandex_disk_path TEXT,             -- Path on Yandex.Disk
    upload_status VARCHAR(50),         -- uploaded/pending/failed
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### Qdrant Collections

#### arxiv_bge_m3
- **Dense Vectors**: 1024 dimensions (BAAI/bge-m3)
- **Sparse Vectors**: Variable dimensions for keyword matching
- **Vectors generated from**: `enriched_text` field (NOT raw chunk_text)
- **Payload Schema**:
```json
{
  "arxiv_id": "string",
  "paper_id": "uuid",
  "chunk_id": "uuid",
  "chunk_index": "number",
  "chunk_text": "string",           // Original chunk text
  "enriched_text": "string",        // Contextualized text (used for vectors)
  "title": "string",
  "authors": ["string"],
  "categories": ["string"],
  "published_date": "string",
  "section_context_added": "boolean",
  "sparse_uses_enriched_text": "boolean",
  "image_positions": [
    {
      "hash": "string",
      "url": "string",
      "caption": "string",
      "position": "number"
    }
  ]
}
```

## 🔄 Data Flow

### 1. Paper Collection Flow
```
ArXiv API → Download PDF/HTML → Extract Text → Extract Images → Store in PostgreSQL
```

### 2. Image Processing Flow
```
Extract Image → Calculate Hash → Upload to Yandex.Disk → Get Public URL → Store Metadata
```

### 3. Chunking & Embedding Flow
```
Full Text → Split into Chunks → Create Enriched Text → Generate Embeddings from Enriched → Store in Qdrant with Image References
```

**Contextual Enrichment Process**:
1. Each chunk gets enriched with paper context
2. Format: `{title}\n{abstract}\n{section_path}\n\n{chunk_text}`
3. Embeddings are generated from `enriched_text`, NOT from raw `chunk_text`
4. This provides ~2x better search relevance through mechanical contextualization

### 4. Search Flow
```
Query → Generate Embedding → Search Qdrant → Get Chunks → Fetch Images from DB → Return Results
```

## 📁 Yandex.Disk Structure

```
/Приложения/arxiv/
├── by_paper/
│   ├── 2401.12345/
│   │   ├── {hash1}.png
│   │   ├── {hash2}.png
│   │   └── ...
│   └── 2401.67890/
│       ├── {hash3}.png
│       └── ...
└── by_hash/  (deprecated in v4.1.0)
```

## 🔑 Key Fields Reference

### Critical Database Fields

| Table | Field | Type | Description |
|-------|-------|------|-------------|
| raw_images | **yandex_disk_path** | TEXT | Full path on Yandex.Disk (e.g., `/Приложения/arxiv/by_paper/2401.12345/hash.png`) |
| raw_images | **yandex_disk_url** | TEXT | Public URL for accessing the image |
| raw_images | image_hash | VARCHAR(64) | SHA-256 hash of image data |
| raw_images | chunk_id | UUID | Links image to specific chunk |
| raw_images | text_position | INTEGER | Character position in full text |
| raw_images | chunk_position | INTEGER | Position within the chunk |

### ⚠️ IMPORTANT: Field Names
- ✅ **USE**: `yandex_disk_path` - The actual path on Yandex.Disk
- ✅ **USE**: `yandex_disk_url` - The public sharing URL
- ❌ **DON'T USE**: `yandex_full_path` - This field doesn't exist!

## 🔌 Component Interfaces

### ImageManager
```python
class ImageManager:
    def process_image(image_info: dict, paper_id: str, arxiv_id: str) -> str:
        """
        Process image and upload to Yandex.Disk
        Returns: image_hash
        Updates image_info with:
        - yandex_disk_url: public URL
        - yandex_disk_path: full path on Yandex
        """
```

### ImageSearchSystem  
```python
class ImageSearchSystem:
    def search_with_images(query: str, limit: int) -> List[SearchResult]:
        """
        Search chunks and automatically include associated images
        Returns: List of SearchResult with chunks and their images
        """
        
    def get_images_for_chunk(chunk_id: str) -> List[ImageInfo]:
        """
        Get all images associated with a specific chunk
        Uses yandex_disk_path and yandex_disk_url fields
        """
```

### PostgresManager
```python
class PostgresManager:
    def _store_images(images: List[dict], paper_id: str) -> int:
        """
        Store images in database
        Expects image_info to have:
        - yandex_disk_path: path on Yandex
        - yandex_disk_url: public URL
        """
```

## 📝 Version History

### v4.1.0 (August 2025)
- ✅ New folder structure: `/by_paper/{arxiv_id}/`
- ✅ Automatic Yandex.Disk upload during processing
- ✅ ImageSearchSystem for unified search
- ✅ Consistent field naming: `yandex_disk_path` and `yandex_disk_url`

### v4.0.0 (August 2025)
- Initial Yandex.Disk integration
- Image extraction from HTML and PDF
- Position tracking for images

## 🚨 Common Pitfalls

1. **Field Name Confusion**: Always use `yandex_disk_path`, NOT `yandex_full_path`
2. **Image Processing**: `process_image()` doesn't save to DB, caller must handle DB storage
3. **Search Results**: Qdrant returns dicts, not objects - handle both cases
4. **Folder Structure**: New papers use `/by_paper/{arxiv_id}/`, not `/by_hash/`

## 🔍 Validation Queries

### Check Yandex.Disk Integration
```sql
SELECT 
    COUNT(*) as total,
    COUNT(yandex_disk_path) as with_path,
    COUNT(yandex_disk_url) as with_url,
    COUNT(CASE WHEN yandex_disk_path LIKE '/Приложения/arxiv/by_paper/%' THEN 1 END) as new_structure
FROM raw_images
WHERE created_at > NOW() - INTERVAL '7 days';
```

### Check Image-Chunk Links
```sql
SELECT 
    pc.chunk_index,
    COUNT(ri.id) as image_count
FROM paper_chunks pc
LEFT JOIN raw_images ri ON ri.chunk_id = pc.id
WHERE pc.paper_id = (SELECT id FROM raw_papers WHERE arxiv_id = '2401.12345')
GROUP BY pc.chunk_index
ORDER BY pc.chunk_index;
```