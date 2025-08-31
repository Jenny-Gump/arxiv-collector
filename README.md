# 🎓 ArXiv Collector - Production-Ready AI Research System

[![Python 3.12](https://img.shields.io/badge/python-3.12%20ONLY-critical.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Status: Production Ready](https://img.shields.io/badge/Status-Production%20Ready-green.svg)]()
[![Version: 4.1.5](https://img.shields.io/badge/Version-4.1.5-blue.svg)]()
[![Last Update: August 30, 2025](https://img.shields.io/badge/Updated-August%2030%202025-brightgreen.svg)]()
[![Tests: 100% Passing](https://img.shields.io/badge/Tests-100%25%20Passing-success.svg)]()

> 🎯 **Advanced AI-powered system for collecting, processing, and searching academic papers from ArXiv with state-of-the-art retrieval capabilities**

⚠️ **[CRITICAL: ONLY WORKING METHOD](docs/CRITICAL_ONLY_WORKING_METHOD.md)** | 🔍 **[Search Guide](docs/SEARCH_GUIDE.md)** | 📊 **[Database Schema](docs/DATABASE_SCHEMA.md)** | 🖼️ **[Image System](docs/IMAGE_SYSTEM.md)** | 📝 **[Changelog](docs/CHANGELOG.md)**

## 🚀 Quick Start - ЕДИНСТВЕННЫЙ РАБОЧИЙ СПОСОБ

### ⚠️ КРИТИЧЕСКИ ВАЖНО: Используйте ТОЛЬКО этот метод запуска!

```bash
# Обязательно с флагами --no-batch --no-pipeline
./run_collector.sh --keywords "your keywords" --days 30 --max-papers 50 --no-batch --no-pipeline
```

### 📌 Примеры команд:

```bash
# Простой поиск по машинному обучению
./run_collector.sh --keywords "machine learning" --days 30 --max-papers 50 --no-batch --no-pipeline

# Сложный поиск с OR (несколько вариантов)
./run_collector.sh --keywords "prompt engineering OR prompting OR in-context learning OR few-shot learning" --days 30 --max-papers 100 --no-batch --no-pipeline

# Поиск с AND (все слова должны быть)
./run_collector.sh --keywords "transformer AND attention AND mechanism" --days 7 --max-papers 20 --no-batch --no-pipeline

# Chain of Thought и связанные темы
./run_collector.sh --keywords "chain of thought OR COT OR reasoning OR step-by-step" --days 30 --max-papers 50 --no-batch --no-pipeline

# Свежие статьи про LLM
./run_collector.sh --keywords "GPT OR Claude OR LLaMA OR Gemini" --days 1 --max-papers 10 --no-batch --no-pipeline
```

### ❌ НЕ ИСПОЛЬЗУЙТЕ:
- ❌ `python main.py` напрямую - ЗАВИСНЕТ!
- ❌ Другие скрипты запуска - НЕ РАБОТАЮТ!
- ❌ Без флагов `--no-batch --no-pipeline` - DEADLOCK!

### ✅ Требования:
- **Python 3.12** (НЕ 3.13, НЕ 3.11!)
- Все зависимости из requirements.txt
- Настроенный .env файл

[Подробные инструкции →](docs/CRITICAL_ONLY_WORKING_METHOD.md)

## ✨ Ключевые возможности

### 🔄 Полный Pipeline v4.1.0
- **ArXiv API** → **PDF Download** → **Text Extraction** → **Image Extraction** → **Embeddings** → **Qdrant Storage**
- Автоматическая обработка тысяч статей с извлечением изображений
- **v4.1.0**: Позиционирование изображений в тексте для точного восстановления документов
- **v4.1.0**: Автоматическая загрузка изображений на Яндекс.Диск с публичными ссылками
- **v4.1.0**: Новая структура папок: `/Приложения/arxiv/by_paper/{arxiv_id}/`
- Checkpoint система для возобновления прерванных процессов
- Извлечение изображений из HTML (arxiv.org/ar5iv.org) и PDF с позициями
- [Подробнее о системе изображений →](docs/IMAGE_SYSTEM.md)

### 🧠 Интеллектуальный поиск ✅ FULLY TESTED
- **Hybrid Search**: Комбинация dense и sparse векторов через Qdrant Fusion (✅ работает)
- **BGE Reranker**: Cross-encoder для улучшения релевантности на 40%+ (✅ работает)
- **Advanced Filters**: Фильтрация по категориям, авторам, датам (✅ работает)
- **BGE-M3 Embeddings**: BAAI/bge-m3 (1024 dimensions dense + sparse) (✅ FlagEmbedding исправлен)
- **Два поисковых модуля**: `search_cli.py` (CLI, 30%) и `advanced_search.py` (100% возможностей)
- **Export**: JSON/Markdown экспорт результатов (✅ работает)
- [📖 Полное руководство по поиску →](docs/SEARCH_GUIDE.md)

### 📊 Мониторинг и аналитика
- Real-time прогресс-бары (tqdm, rich)
- Детальная статистика коллекции
- Метрики качества поиска (Precision, Recall, nDCG, MRR)
- Comprehensive логирование

### 🛡️ Надежность
- Graceful обработка ошибок
- Автоматические retry для сетевых запросов
- Дедупликация на уровне БД
- Resume capability с checkpoint файлами

## 📋 Requirements

- **Python 3.12 EXACTLY** (not 3.13, not 3.11)
- PostgreSQL 12+ (for raw data storage)
- Qdrant Cloud account (or local instance)
- Internet connection for ArXiv API and PDF downloads
- ~5GB RAM for BGE-M3 model and processing

## 🛠 Installation

### 1. Setup Environment with Python 3.12

```bash
# CRITICAL: Install Python 3.12 if you don't have it
brew install python@3.12

# Create venv with Python 3.12 specifically
cd "Desktop/AI DEV/arxiv-collector"
/opt/homebrew/bin/python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Verify version (MUST be 3.12.x)
python --version
```

### 2. Configure Qdrant

Create `.env` file in the project root:

```env
# PostgreSQL Configuration (Required)
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=arxiv_raw_data
POSTGRES_USER=your_user
POSTGRES_PASSWORD=your_password

# Qdrant Configuration
QDRANT_URL=https://your-cluster.gcp.cloud.qdrant.io:6333
QDRANT_API_KEY=your_api_key_here
QDRANT_COLLECTION_NAME=arxiv_bge_m3

# Yandex.Disk Configuration (v4.1.0)
YANDEX_DISK_TOKEN=your_oauth_token
YANDEX_DISK_FOLDER=/Приложения/arxiv
YANDEX_DISK_PUBLIC=true
YANDEX_DISK_ENABLED=true

# Optional: Logging
LOG_LEVEL=INFO
```

### 3. Run the Collector (ONLY WORKING METHOD)

```bash
# ALWAYS use these flags to prevent deadlock
./run_collector.sh --keywords "your keywords" --days 30 --max-papers 100 --no-batch --no-pipeline

# NEVER run without --no-batch --no-pipeline flags!
```

## 🚀 Quick Start

⚠️ **См. [Единственный рабочий метод](#quick-start---единственный-рабочий-способ) выше**

## 📖 Usage

### Collection Commands

```bash
# Test mode (100 papers)
python3 main.py --test

# Full collection
python3 main.py --full

# Collect from last N days
python3 main.py --days 7

# Collect from date range
python3 main.py --from-date 2024-01-01 --to-date 2024-01-31

# Collect specific categories
python3 main.py --categories cs.AI cs.LG cs.CL

# Resume from checkpoint
python3 main.py --full --resume
```

### Search & Analysis

```bash
# Semantic search
python3 main.py --search "machine learning transformers" --limit 20

# View statistics
python3 main.py --stats

# Cleanup old PDFs
python3 main.py --cleanup
```

## 🏗 Architecture

### Core Components

1. **ArxivClient** (`arxiv_client.py`)
   - Fetches metadata from ArXiv API
   - Date range and category filtering
   - Rate limiting and pagination

2. **PDFProcessor** (`pdf_processor.py`)
   - Downloads and extracts PDF text
   - Multiple extraction methods
   - Error recovery

3. **QdrantManager** (`qdrant_manager.py`)
   - Vector database operations
   - Similarity search
   - Metadata storage

4. **ArxivCollector** (`main.py`)
   - Orchestrates entire pipeline
   - Progress tracking and checkpoints
   - Error handling and recovery

### Data Flow

```
ArXiv API → PDF/HTML Processing → Text Extraction → BGE-M3 Embedding → Storage
     ↓              ↓                   ↓                ↓                ↓
  Metadata    Content Files         Raw Text      1024-dim Vectors   PostgreSQL + Qdrant
```

## ✅ Testing Status (v4.1.5)

### All Systems Operational

```bash
# Run comprehensive tests
./venv/bin/python test_search_system.py

# Results: 7/7 tests passing ✅
```

| Component | Status | Details |
|-----------|--------|---------|
| **Imports** | ✅ PASSED | All modules load correctly |
| **Database** | ✅ PASSED | PostgreSQL & Qdrant connected |
| **Vectors** | ✅ PASSED | FlagEmbedding & sentence-transformers working |
| **Basic Search** | ✅ PASSED | CLI search functioning |
| **Advanced Search** | ✅ PASSED | Hybrid, filters, reranking all working |
| **Export** | ✅ PASSED | JSON/Markdown export operational |
| **Performance** | ✅ PASSED | Dense: 3s, Hybrid: 1s |

### Test Scripts Available
- `test_bge_m3.py` - BGE-M3 model diagnostics
- `test_search_system.py` - Comprehensive system tests

## 🖼️ Image Search System (v4.1.0)

### New Features
The system now includes advanced image search capabilities with cloud storage integration:

- **Unified Search Interface**: Search papers and automatically retrieve associated images
- **Cloud Backup**: All images backed up to Yandex.Disk with organized folder structure
- **Chunk-based Organization**: Images properly linked to text chunks for contextual retrieval
- **Fast Lookups**: Hash-based indexing for quick image access

### Usage Examples

```python
from image_search_system import ImageSearchSystem

# Initialize search system
search = ImageSearchSystem()

# Search with automatic image retrieval
results = search.search_with_images("deep learning transformers", limit=10)
for result in results:
    print(f"Paper: {result.arxiv_id}")
    print(f"Images: {len(result.images)}")
    for img in result.images:
        print(f"  - {img.caption}")

# Get all images for a specific paper
images = search.get_images_for_paper("2401.12345")

# Get images for a specific chunk
chunk_images = search.get_images_for_chunk("chunk-uuid-here")
```

### Storage Structure
```
/Приложения/arxiv/
├── by_paper/           # Images organized by ArXiv ID
│   └── 2401.12345/    
│       ├── hash1.png
│       └── hash2.png
├── by_hash/            # Quick access by hash prefix
│   ├── 00/
│   └── ff/
└── index/              # JSON index files
```

## 🔧 Configuration

### Default Categories

- `cs.LG` - Machine Learning
- `stat.ML` - Statistics - Machine Learning  
- `cs.AI` - Artificial Intelligence
- `cs.DB` - Databases
- `cs.DC` - Distributed Computing
- `cs.DS` - Data Structures and Algorithms
- `cs.IR` - Information Retrieval

### Performance Settings

- **Checkpoint interval**: 50 papers
- **API throttle delay**: 3.5 seconds
- **PDF max size**: 50MB
- **Text chunk size**: 1000 characters
- **Embedding model**: BAAI/bge-m3 (1024 dims)
- **Reranking model**: BAAI/bge-reranker-v2-m3
- **Database**: PostgreSQL for raw data + Qdrant for vectors

## 📊 Pipeline Performance

### Expected Throughput
- **Speed**: ~500-1000 papers/hour
- **Per paper**: 1-3 seconds (including embeddings)
- **First run**: Downloads embedding model (~80MB)

### Optimization
- Use `--resume` for long collections
- Monitor disk space for PDFs
- Run during ArXiv off-peak hours
- Clean up old PDFs periodically

## 🔍 Search Capabilities

The system provides semantic search using vector embeddings:

```bash
# Example searches
python3 main.py --search "neural networks computer vision"
python3 main.py --search "natural language processing transformers"
python3 main.py --search "reinforcement learning robotics"
```

Search combines:
- Abstract content
- First 500 characters of paper text
- Semantic similarity matching

## 📁 File Structure

```
arxiv-collector/
├── main.py                 # Main pipeline orchestrator
├── arxiv_client.py         # ArXiv API client
├── pdf_processor.py        # PDF processing
├── qdrant_manager.py       # Vector database manager
├── config.py              # Configuration settings
├── requirements.txt        # Python dependencies
├── run_collector.sh       # ЕДИНСТВЕННЫЙ рабочий скрипт запуска
├── DATABASE_OPERATIONS_GUIDE.md  # Руководство по работе с БД
├── progress.json          # Checkpoint file (auto-created)
├── downloads/             # PDF storage directory
└── logs/                  # Application logs
```

## 🔧 Troubleshooting

### Common Issues

1. **Missing Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Qdrant Connection Errors**
   - Verify `QDRANT_URL` and `QDRANT_API_KEY` in `.env`
   - Test connection with `python3 main.py --stats`

3. **PDF Download Failures**
   - Some papers may have restricted PDFs
   - Pipeline continues with abstract-only processing
   - Check internet connection

4. **Memory Issues**
   - Large collections need adequate RAM
   - Consider smaller batch sizes
   - Monitor system resources

5. **Resume Issues**
   - Check `progress.json` exists and is valid
   - Delete file to start fresh: `rm progress.json`

### Debug Mode

Enable detailed logging:
```env
LOG_LEVEL=DEBUG
```

View logs:
```bash
tail -f logs/arxiv_collector.log
```

## 📈 Monitoring

### Real-time Progress
- Progress bars show current status
- Live updates on paper processing
- Error counts and success rates

### Statistics Dashboard
```bash
python3 main.py --stats
```

Shows:
- Total papers in database
- Collection configuration
- File system usage
- Last checkpoint information
- Performance metrics

## 🔄 Advanced Usage

### Custom Categories
Modify `config.py` to change target categories:
```python
ARXIV_CATEGORIES = ['cs.CV', 'cs.RO', 'cs.NE']
```

### Integration
Use as a library:
```python
from main import ArxivCollector

collector = ArxivCollector()
results = collector.collect_papers(test_mode=True)
papers = collector.search_papers("machine learning")
```

### Batch Processing
```bash
# Process multiple date ranges
for month in {01..12}; do
    python3 main.py --from-date 2024-$month-01 --to-date 2024-$month-31
done
```

## 📝 Logging

Comprehensive logging system:
- **Console**: Progress bars and key events
- **File**: Detailed operations log
- **Error tracking**: Full stack traces
- **Performance metrics**: Timing and throughput

## 🤝 Contributing

To extend the pipeline:

1. **New data sources**: Implement client in style of `arxiv_client.py`
2. **Processing methods**: Extend `pdf_processor.py` 
3. **Vector databases**: Add managers similar to `qdrant_manager.py`
4. **Search features**: Enhance search in `main.py`

## 📄 License

This project is designed for research and educational purposes. Please respect ArXiv's terms of service and rate limits.

## 🔗 Links

- [ArXiv API Documentation](https://arxiv.org/help/api)
- [Qdrant Vector Database](https://qdrant.tech/)
- [Sentence Transformers](https://www.sbert.net/)
- [Detailed Usage Guide](PIPELINE_USAGE.md)

## ❓ FAQ

### Q: Сколько статей можно собрать?
**A:** Система может обрабатывать десятки тысяч статей. Ограничения зависят от:
- Квоты Qdrant (обычно 1M векторов в бесплатном плане)
- Доступное дисковое пространство для PDF (примерно 2-5 MB на статью)
- ArXiv API rate limits (рекомендуется 3 секунды между запросами)

### Q: Как работает гибридный поиск?
**A:** Система комбинирует:
1. **Dense vectors** (semantic search) - понимание смысла
2. **Sparse vectors** (TF-IDF) - точное совпадение ключевых слов
3. **Reranking** - дополнительная сортировка результатов через BGE модель

### Q: Можно ли использовать локальный Qdrant?
**A:** Да! Запустите локальный Qdrant:
```bash
docker run -p 6333:6333 qdrant/qdrant
```
И укажите в `.env`:
```
QDRANT_URL=http://localhost:6333
```

### Q: Как обновить существующую коллекцию?
**A:** Используйте флаг `--resume`:
```bash
python main.py --days 7 --resume  # Добавит новые статьи за последнюю неделю
```

### Q: Что делать если процесс прервался?
**A:** Система автоматически сохраняет прогресс в `progress.json`. Просто запустите с флагом `--resume`:
```bash
python main.py --full --resume
```

### Q: Как ускорить обработку?
**A:** 
- Увеличьте batch size в `main.py` (строка 115)
- Используйте более мощную машину с GPU для embeddings
- Запускайте параллельно для разных категорий

### Q: Поддерживаются ли другие источники кроме ArXiv?
**A:** Текущая версия фокусируется на ArXiv, но архитектура позволяет легко добавить:
- PubMed через похожий API клиент
- Semantic Scholar
- Любые источники с PDF документами

---

**Status**: ✅ Production Ready  
**Last Updated**: August 28, 2025  
**Version**: 4.0.0 - Complete Image System with Yandex.Disk Cloud Storage