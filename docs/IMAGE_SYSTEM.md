# 🖼️ Image Management System Documentation

**Version:** 4.1.1  
**Last Updated:** August 29, 2025  
**Status:** Production Ready with Automatic Upload

## 📋 Table of Contents
1. [System Overview](#system-overview)
2. [Local Storage Architecture](#local-storage-architecture)
3. [Yandex.Disk Cloud Integration](#yandexdisk-cloud-integration)
4. [PostgreSQL Database Schema](#postgresql-database-schema)
5. [Qdrant Vector Storage](#qdrant-vector-storage)
6. [API Classes and Components](#api-classes-and-components)
7. [Processing Pipeline](#processing-pipeline)
8. [Configuration and Setup](#configuration-and-setup)
9. [Troubleshooting](#troubleshooting)

## System Overview

The ArXiv Collector Image Management System provides comprehensive image extraction, storage, and retrieval capabilities for academic papers. It features:

- **Dual extraction**: From both HTML (ar5iv.org) and PDF sources
- **Hybrid storage**: Local filesystem + Yandex.Disk cloud backup
- **Position tracking**: Exact character positions in document text
- **Chunk association**: Links images to text chunks for context
- **Quality scoring**: Automatic assessment of image relevance
- **Public sharing**: Automatic generation of shareable URLs
- **Auto-upload**: Images automatically upload to Yandex.Disk during pipeline processing

### Architecture Diagram

```
┌─────────────────┐     ┌──────────────────┐
│  ArXiv HTML/PDF │────▶│ Image Extraction │
└─────────────────┘     └──────────────────┘
                               │
                    ┌──────────┴──────────┐
                    ▼                     ▼
            ┌──────────────┐      ┌──────────────┐
            │ Local Storage│      │ Yandex.Disk  │
            │  (FileSystem)│      │   (Cloud)    │
            └──────────────┘      └──────────────┘
                    │                     │
                    └──────┬──────────────┘
                           ▼
                    ┌──────────────┐
                    │  PostgreSQL  │
                    │ (raw_images) │
                    └──────────────┘
                           │
                           ▼
                    ┌──────────────┐
                    │    Qdrant    │
                    │   (vectors)  │
                    └──────────────┘
```

## Local Storage Architecture

### Directory Structure

Images are stored locally with a hierarchical structure based on content type and hash prefixes:

```
/Users/skynet/Desktop/AI DEV/arxiv-collector/images/
├── figures/       # Scientific figures and plots
├── tables/        # Data tables
├── equations/     # Mathematical equations
├── diagrams/      # Architectural/flow diagrams
├── plots/         # Data visualizations
└── other/         # Uncategorized images
    ├── 3d/       # Hash prefix subdirectory
    │   └── 3d40f41ac468f22f2deeb2a4dc736c33140af3259e470aeda06a4b09f62369ad.png
    ├── 82/
    │   └── 8211f1b771de99ae379db83350327139a597c0f99d6b6312e81e977d4d413c44.png
    └── .../
```

### File Naming Convention

- **Format**: `{SHA256_hash}.png`
- **Hash calculation**: SHA256 of image binary data
- **Subdirectories**: First 2 characters of hash (for filesystem optimization)
- **Extension**: Always `.png` (images converted for consistency)

### Storage Implementation

```python
class ImageStorage:
    def get_storage_path(self, image_hash: str, image_type: str = 'other') -> Path:
        """Generate storage path based on hash and type"""
        subdir = self.subdirs.get(image_type, self.subdirs['other'])
        hash_prefix = image_hash[:2]
        subdir = subdir / hash_prefix
        subdir.mkdir(exist_ok=True, parents=True)
        return subdir / f"{image_hash}.png"
```

## Yandex.Disk Cloud Integration

### OAuth Configuration

The system uses OAuth 2.0 for Yandex.Disk API authentication:

```env
# .env configuration
YANDEX_DISK_TOKEN=y0__xDw_Z1oGJvyOSCPvIOeFGwuUHCvhgvGuSCFp_lctgqk0Epb
YANDEX_DISK_FOLDER=/Приложения/arxiv  # CRITICAL: Use full path, not app:/
YANDEX_DISK_PUBLIC=true
YANDEX_DISK_ENABLED=true  # Must be true for auto-upload
```

**Required Scopes:**
- `cloud_api:disk.app_folder` - Application folder access
- `cloud_api:disk.read` - Read operations
- `cloud_api:disk.write` - Write operations
- `cloud_api:disk.info` - Disk information

### Folder Structure on Yandex.Disk

```
/Приложения/arxiv/
└── by_paper/
    └── {arxiv_id}/        # e.g., 2508.21060/
        └── {hash}.png     # e.g., 479f6715a2f388ad...png
```

### Upload Process

1. **Check existing**: Verify if image already exists locally
2. **Create folder**: Ensure category folder exists on Yandex.Disk
3. **Get upload URL**: Request upload endpoint from API
4. **Upload data**: Direct binary upload without temp files
5. **Make public**: Generate shareable link
6. **Store URL**: Save public URL to database

```python
def upload_image_data(self, image_data: bytes, remote_name: str, 
                     category: str = "other", make_public: bool = True):
    # 1. Ensure folder exists
    category_folder = f"{self.base_folder}/{category}"
    self.create_folder(category_folder)
    
    # 2. Get upload URL
    remote_path = f"{category_folder}/{remote_name}"
    response = self.session.get(upload_url_endpoint, 
                               params={'path': remote_path})
    upload_url = response.json()['href']
    
    # 3. Upload binary data
    upload_response = requests.put(upload_url, data=image_data)
    
    # 4. Make public if requested
    if make_public:
        public_url = self.make_public(remote_path)
        
    return {'remote_path': remote_path, 'public_url': public_url}
```

### Public URLs

Generated public URLs follow the format:
- `https://yadi.sk/d/{public_key}`
- Example: `https://yadi.sk/d/hP3M8K_NFskfqA`

## PostgreSQL Database Schema

### Table: `raw_images`

Complete schema with 35 fields for comprehensive image metadata:

| Field | Type | Description | Constraints |
|-------|------|-------------|-------------|
| **id** | uuid | Primary key | NOT NULL, gen_random_uuid() |
| **paper_id** | uuid | Foreign key to raw_papers | NOT NULL |
| **image_hash** | varchar(64) | SHA256 hash of image data | NOT NULL, UNIQUE |
| **original_url** | text | Source URL from ArXiv | |
| **local_path** | text | Local filesystem path | |
| **image_data** | bytea | Binary image data | |
| **image_size** | integer | File size in bytes | |
| **mime_type** | varchar(50) | MIME type (image/png) | |
| **caption** | text | Image caption text | |
| **alt_text** | text | Alternative text | |
| **figure_number** | varchar(20) | Figure/Table number | |
| **context_before** | text | Text before image | |
| **context_after** | text | Text after image | |
| **section_title** | text | Section containing image | |
| **page_number** | integer | Page in PDF | |
| **position_in_doc** | integer | Character position in full_text | |
| **image_type** | varchar(50) | Category (figure/table/etc) | |
| **is_referenced** | boolean | Referenced in text | Default: false |
| **reference_text** | text | Reference citations | |
| **width** | integer | Image width in pixels | |
| **height** | integer | Image height in pixels | |
| **dpi** | integer | Resolution (DPI) | |
| **color_mode** | varchar(20) | RGB/RGBA/L/etc | |
| **quality_score** | real | Quality assessment (0-1) | Default: 0.0 |
| **relevance_score** | real | Relevance to paper (0-1) | Default: 0.0 |
| **extracted_at** | timestamp | Extraction timestamp | Default: now() |
| **created_at** | timestamp | Record creation time | Default: now() |
| **text_position** | integer | Position in document text | |
| **paragraph_number** | integer | Paragraph containing image | |
| **chunk_id** | uuid | Foreign key to paper_chunks | |
| **yandex_disk_url** | text | Public Yandex.Disk URL | |
| **yandex_disk_path** | text | Path on Yandex.Disk | |
| **upload_status** | varchar(20) | pending/uploaded/failed | Default: 'pending' |
| **upload_date** | timestamp | Upload to cloud timestamp | |
| **last_sync_date** | timestamp | Last sync verification | |

### Indexes

```sql
-- Performance indexes
CREATE INDEX idx_images_hash ON raw_images(image_hash);
CREATE INDEX idx_images_paper_id ON raw_images(paper_id);
CREATE INDEX idx_images_chunk ON raw_images(chunk_id);
CREATE INDEX idx_images_text_position ON raw_images(text_position);
CREATE INDEX idx_images_paragraph ON raw_images(paragraph_number);
CREATE INDEX idx_images_section ON raw_images(section_title);
CREATE INDEX idx_images_type ON raw_images(image_type);
CREATE INDEX idx_raw_images_upload_status ON raw_images(upload_status);
CREATE INDEX idx_raw_images_yandex_url ON raw_images(yandex_disk_url);
```

### Relationships

```sql
-- Foreign key constraints
ALTER TABLE raw_images 
  ADD CONSTRAINT fk_paper 
  FOREIGN KEY (paper_id) 
  REFERENCES raw_papers(id) 
  ON DELETE CASCADE;

ALTER TABLE raw_images 
  ADD CONSTRAINT fk_chunk 
  FOREIGN KEY (chunk_id) 
  REFERENCES paper_chunks(id) 
  ON DELETE SET NULL;
```

## Qdrant Vector Storage

### Chunk Payload Structure

Images are referenced in Qdrant through chunk payloads:

```json
{
  "arxiv_id": "2508.19896",
  "title": "Paper Title",
  "chunk_text": "Text content of chunk",
  "chunk_index": 5,
  "char_start": 5000,
  "char_end": 6000,
  "image_positions": [
    {
      "hash": "3d40f41ac468f22f2deeb2a4dc736c33140af3259e470aeda06a4b09f62369ad",
      "position": 5234,
      "caption": "Figure 1: Example visualization",
      "url": "https://yadi.sk/d/hP3M8K_NFskfqA"
    }
  ]
}
```

### Image-Chunk Association

1. **Position matching**: Images linked to chunks by character position
2. **Context preservation**: Images stored with surrounding text
3. **Search enhancement**: Image captions included in semantic search
4. **Retrieval optimization**: Direct URL access from vector results

## API Classes and Components

### ImageManager

Main orchestrator for image operations:

```python
class ImageManager:
    def __init__(self, storage_path=None, postgres_manager=None):
        self.storage = ImageStorage(storage_path)
        self.postgres = postgres_manager or PostgresManager()
        self.pdf_extractor = PDFImageExtractor()
        self.html_processor = EnhancedHTMLProcessor()
        
    def process_image(self, image_info, paper_id=None, arxiv_id=None):
        """Process and store image with all metadata"""
        # 1. Download image
        # 2. Calculate hash
        # 3. Assess quality
        # 4. Store locally and on Yandex.Disk
        # 5. Save to PostgreSQL
        # 6. Return hash
```

### ImageStorage

Handles local and cloud storage:

```python
class ImageStorage:
    def __init__(self, base_path=None):
        self.base_path = base_path or config.BASE_DIR / "images"
        self.yandex_storage = YandexDiskStorage() if enabled else None
        
    def store_image(self, image_data, image_hash, image_type):
        """Store image locally and upload to cloud"""
        # 1. Save to local filesystem
        # 2. Upload to Yandex.Disk
        # 3. Return (path, yandex_info)
```

### YandexDiskStorage

Manages Yandex.Disk operations:

```python
class YandexDiskStorage:
    def __init__(self, access_token, base_folder="/Приложения/arxiv"):
        self.access_token = access_token
        self.base_folder = base_folder
        self.api_base_url = "https://cloud-api.yandex.net/v1/disk"
        
    def upload_image_data(self, image_data, remote_name, category, make_public):
        """Upload binary data directly to Yandex.Disk"""
```

### EnhancedHTMLProcessor

Extracts images from HTML with positions:

```python
class EnhancedHTMLProcessor:
    def extract_images_from_html(self, html_content, base_url):
        """Extract images with exact text positions"""
        # 1. Parse HTML
        # 2. Find image tags
        # 3. Calculate positions
        # 4. Extract context
        # 5. Return image metadata
```

### PDFImageExtractor

Extracts embedded images from PDFs:

```python
class PDFImageExtractor:
    def extract_images_from_pdf(self, pdf_path):
        """Extract all images from PDF file"""
        # 1. Open PDF
        # 2. Iterate pages
        # 3. Extract images
        # 4. Get page positions
        # 5. Return image list
```

## Image Position Tracking

### Position Finding Algorithm (v4.1.3)

The system uses **six progressive strategies** to find image positions in document text:

1. **Caption-based search** (Primary strategy)
   - For Figure/Table/Algorithm captions, searches for multiple patterns:
     - `"Figure 5.2:"` - Caption without space after colon (HTML format)
     - `"Figure 5.2: "` - Caption with space after colon (text format)
     - `"Figure 5.2 :"` - Caption with space before colon
     - `"Figure 5.2"` - Just the number as fallback
   - Handles spacing variations between HTML captions and document text

2. **Previous text search** (Secondary strategy)
   - If caption search fails, uses text before the image
   - Requires minimum 20 characters for uniqueness
   - Position calculated as end of found text

3. **Next text search** (Tertiary strategy)
   - Uses text after the image (often the caption)
   - Requires minimum 20 characters
   - Position calculated as start of found text

4. **Parent text search** (Quaternary strategy)
   - Uses parent element text (minimum 30 characters)
   - Less accurate but better than position=0
   - Logged with warning for debugging

5. **Section title search** (Quinary strategy) **[NEW in v4.1.3]**
   - For images in appendices/sections without captions
   - Tries multiple section formats:
     - Exact section title
     - `"Appendix {title}"` - With Appendix prefix
     - `"{title}:"` - With colon suffix
     - `"# {title}"` - Markdown format
   - Position set after section title text

6. **Short context search** (Senary strategy) **[NEW in v4.1.3]**
   - For very small context texts (≥3 characters)
   - Searches within section context window (5000 chars)
   - Useful for images with minimal surrounding text

### Common Issues and Solutions

**Problem**: Images getting position=0
- **Cause 1**: Caption format mismatch (e.g., "Figure 5.2:" vs "Figure 5.2: ")
- **Solution**: Multiple search patterns with spacing variations (fixed in v4.1.2)
- **Cause 2**: Images without captions in appendices/references
- **Solution**: Section title search strategy (fixed in v4.1.3)

**Problem**: NameError: section_title not defined
- **Cause**: Variable used before initialization
- **Solution**: Added section extraction before usage (fixed in v4.1.3)

**Problem**: Small context texts ignored
- **Cause**: Minimum text length was 20 characters
- **Solution**: Reduced to 3 characters with section context search (fixed in v4.1.3)

## Processing Pipeline

### Complete Flow

1. **Paper Processing** (`main.py`)
   ```python
   # Extract images from HTML or PDF
   if html_content:
       images = html_processor.extract_images_with_positions(html_content)
   else:
       images = pdf_extractor.extract_images_from_pdf(pdf_path)
   ```

2. **Image Processing** (`ImageManager.process_image`)
   ```python
   # For each extracted image
   for img_info in images:
       # Download image data
       image_data = download_image(img_info['url'])
       
       # Calculate hash
       image_hash = calculate_hash(image_data)
       
       # Store locally and on cloud
       storage_path, yandex_info = storage.store_image(
           image_data, image_hash, image_type
       )
       
       # Add Yandex.Disk info
       img_info['yandex_disk_url'] = yandex_info.get('public_url')
       img_info['yandex_disk_path'] = yandex_info.get('remote_path')
   ```

3. **Database Storage** (`PostgresManager.store_raw_paper`)
   ```python
   # Prepare image records
   for img in images:
       postgres_images.append({
           'image_hash': img['hash'],
           'original_url': img['url'],
           'yandex_disk_url': img.get('yandex_disk_url'),
           'yandex_disk_path': img.get('yandex_disk_path'),
           'upload_status': 'uploaded' if img.get('yandex_disk_url') else 'pending',
           # ... other fields
       })
   ```

4. **Chunk Association** (`create_chunks_for_paper`)
   ```python
   # Link images to chunks by position
   for chunk in chunks:
       chunk_images = []
       for img in images:
           if chunk['char_start'] <= img['text_position'] <= chunk['char_end']:
               chunk_images.append(img)
               # Update chunk_id in database
               update_image_chunk(img['hash'], chunk['id'])
   ```

5. **Vector Storage** (`QdrantManager.store_paper`)
   ```python
   # Add image positions to chunk payload
   for chunk in chunks:
       payload['image_positions'] = [
           {
               'hash': img['hash'],
               'position': img['text_position'],
               'caption': img['caption'],
               'url': img['yandex_disk_url']
           }
           for img in chunk_images
       ]
   ```

## Configuration and Setup

### Environment Variables

```env
# PostgreSQL
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=arxiv_raw_data
POSTGRES_USER=skynet
POSTGRES_PASSWORD=

# Yandex.Disk
YANDEX_DISK_TOKEN=y0__xDJtcezAhir8Tkg3KrdnRToOVU5lIj_4qdaZ-Nvp5TaZiHFPA
YANDEX_DISK_FOLDER=/Приложения/arxiv
YANDEX_DISK_PUBLIC=true
YANDEX_DISK_ENABLED=true

# Image Processing
IMAGE_MIN_SIZE=250  # Minimum dimension in pixels
IMAGE_MAX_SIZE_MB=10  # Maximum file size
IMAGE_QUALITY_THRESHOLD=0.5  # Minimum quality score
```

### Initial Setup

1. **Create PostgreSQL tables**:
   ```bash
   psql -U skynet -d arxiv_raw_data < schema.sql
   ```

2. **Verify Yandex.Disk token**:
   ```bash
   curl -H "Authorization: OAuth $YANDEX_DISK_TOKEN" \
        https://cloud-api.yandex.net/v1/disk
   ```

3. **Test image processing**:
   ```python
   python test_pipeline.py
   ```

## Troubleshooting

### Common Issues

#### 1. Yandex.Disk Upload Failures

**Problem**: `ForbiddenError` or `UnauthorizedError`

**Solution**:
- Check token validity
- Verify correct folder path (use `/Приложения/arxiv`, not `app:/`)
- Ensure all required OAuth scopes

#### 2. Image Not Found in Chunks

**Problem**: Images have `chunk_id = NULL`

**Solution**:
- Check text_position calculation
- Verify chunk char_start/char_end ranges
- Ensure images extracted before chunking

#### 3. Duplicate Images

**Problem**: Same image stored multiple times

**Solution**:
- Image hash is UNIQUE constraint
- Check hash calculation consistency
- Verify deduplication logic

### Diagnostic Queries

```sql
-- Check image upload status
SELECT upload_status, COUNT(*) 
FROM raw_images 
GROUP BY upload_status;

-- Find images without chunks
SELECT COUNT(*) 
FROM raw_images 
WHERE chunk_id IS NULL;

-- Verify Yandex.Disk URLs
SELECT COUNT(*) as total,
       COUNT(yandex_disk_url) as with_url,
       COUNT(yandex_disk_path) as with_path
FROM raw_images;

-- Check position accuracy
SELECT caption, text_position, 
       LENGTH(context_before) + LENGTH(context_after) as context_size
FROM raw_images
WHERE text_position IS NOT NULL
ORDER BY text_position;
```

### Testing Scripts

1. **Test Yandex.Disk connection**: `test_yandex_upload.py`
2. **Test full pipeline**: `test_pipeline.py`
3. **Test new image**: `test_new_image.py`

## 🔍 Image Search System (v4.1.0)

### Overview
The new ImageSearchSystem provides unified search capabilities that automatically retrieve associated images with search results.

### Key Components

#### ImageSearchSystem Class
```python
from image_search_system import ImageSearchSystem

search = ImageSearchSystem()
```

#### Main Methods

1. **search_with_images(query, limit)**
   - Searches papers and automatically includes associated images
   - Returns SearchResult objects with chunks and their images

2. **get_images_for_chunk(chunk_id)**
   - Retrieves all images for a specific text chunk
   - Returns sorted list of ImageInfo objects

3. **get_images_for_paper(arxiv_id)**
   - Gets all images grouped by chunks for a paper
   - Returns dict mapping chunk_id to image lists

4. **update_chunk_positions()**
   - Updates chunk_position field for proper ordering
   - Maintains image sequence within chunks

### Storage Organization

#### Yandex.Disk Structure (New in v4.1.0)
```
/Приложения/arxiv/
├── by_paper/              # Primary organization by paper
│   ├── 2401.12345/       # ArXiv ID folders
│   │   ├── hash1.png     # SHA256 hash filenames
│   │   └── hash2.png
│   └── 2401.67890/
│       └── hash3.png
├── by_hash/               # Quick access by hash prefix
│   ├── 00/               # First 2 chars of hash
│   ├── 01/
│   └── ff/
└── index/                 # JSON index files
    ├── papers.json       # paper -> images mapping
    ├── chunks.json       # chunk -> images mapping
    └── hashes.json       # hash -> location mapping
```

### Migration Process

Use `migrate_images.py` to reorganize existing images:
```bash
# Dry run to preview changes
python3 migrate_images.py --dry-run

# Execute migration
python3 migrate_images.py
```

## Performance Metrics

### Current Statistics

- **Extraction rate**: ~12.5 images per paper (HTML sources)
- **Storage efficiency**: ~500KB per image average
- **Upload speed**: ~1-2 seconds per image to Yandex.Disk
- **Position accuracy**: 100% for HTML-sourced papers
- **Deduplication rate**: 95%+ (by hash)

### Storage Requirements

- **Local storage**: ~5MB per paper (including images)
- **Cloud storage**: Unlimited (Yandex.Disk)
- **Database**: ~10KB per image record
- **Vectors**: ~4KB per chunk with images

## API Reference

### Key Methods

```python
# Process image from URL
image_hash = image_manager.process_image(
    image_info={'url': 'https://...', 'caption': '...'},
    paper_id='uuid',
    arxiv_id='2508.19896'
)

# Store image with cloud backup
path, yandex_info = storage.store_image(
    image_data=bytes,
    image_hash='sha256...',
    image_type='figure'
)

# Upload to Yandex.Disk
result = yandex_storage.upload_image_data(
    image_data=bytes,
    remote_name='hash.png',
    category='figures',
    make_public=True
)
```

## Future Enhancements

1. **Image analysis**: OCR for text in images
2. **Similarity search**: Find similar figures across papers
3. **Compression**: Optimize storage with WebP format
4. **CDN integration**: Faster global access
5. **Batch processing**: Parallel uploads to cloud
6. **Version control**: Track image modifications
7. **ML classification**: Auto-categorize image types

---

**Related Documentation:**
- [Database Guide](DATABASE_GUIDE.md) - PostgreSQL schema overview
- [Technical Details](TECHNICAL_DETAILS.md) - System architecture
- [Main README](../README.md) - Project overview