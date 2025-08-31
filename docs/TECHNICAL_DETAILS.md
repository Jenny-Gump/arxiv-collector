# 🔧 Технические детали - ArXiv Collector

## 🔍 Hybrid Search (Qdrant)

### Архитектура поиска

Система использует **BGE-M3** для генерации двух типов векторов:

1. **Dense Vectors** (семантический поиск)
   - Размерность: 1024 (BGE-M3)
   - Метрика: Cosine similarity
   - Для: смысловое сходство, синонимы

2. **Sparse Vectors** (лексический поиск)
   - Размерность: переменная (до 2000 терминов)
   - Для: точное совпадение, технические термины

### Конфигурация Qdrant

```python
# Создание коллекции
vectors_config = {
    "dense": VectorParams(
        size=1024,
        distance=Distance.COSINE
    )
}

sparse_vectors_config = {
    "sparse": SparseVectorParams()
}
```

### Fusion Search

Используется **Reciprocal Rank Fusion (RRF)** для объединения результатов:

```python
# Гибридный поиск
results = client.query_points(
    collection_name="arxiv_bge_m3",
    query=FusionQuery(fusion=Fusion.RRF),
    prefetch=[
        Prefetch(query=dense_vector, using="dense", limit=30),
        Prefetch(query=sparse_vector, using="sparse", limit=30)
    ],
    limit=10
)
```

### Метрики производительности
- Dense search: ~50ms для 1M документов
- Sparse search: ~30ms с индексом
- Fusion overhead: ~10-20ms

## 🌐 HTML Processing

### Поддерживаемые источники

1. **ar5iv.labs.arxiv.org** - официальный HTML
2. **arxiv.org/html/** - новый HTML формат  
3. **arxiv-vanity.com** - альтернативный рендеринг
4. **Fallback** - Firecrawl API для PDF→Markdown

### Pipeline обработки

```
ArXiv Paper → HTML Sources → Extract → Clean → Chunk → Embed
                ↓
            PDF Fallback → Firecrawl → Markdown
```

### Извлечение изображений

**Из HTML (enhanced_html_processor.py):**
- Парсинг `<img>`, `<figure>`, `<picture>` тегов
- Сохранение alt-text и caption из `<figcaption>`
- **Точное позиционирование в документе (v3.9.3+)**:
  - Извлечение полного текста документа через BeautifulSoup
  - Поиск позиции изображения относительно всего текста
  - Использование caption как якоря для определения позиции
  - Сохранение в `text_position` и `position_in_doc` (символьная позиция)

**Из PDF (через Firecrawl):**
- Автоматическое извлечение
- OCR для диаграмм
- Позиционирование относительно текста

### Качество извлечения
- HTML: 95%+ точность извлечения
- Позиционирование: 100% точность после v3.9.3
- PDF: 80-90% в зависимости от формата
- Среднее: 12.5 изображений на статью

### Привязка к чанкам
- Изображения автоматически привязываются к чанкам по `text_position`
- Используется в `_map_images_to_chunks()` для точного маппинга
- Позволяет восстановить документ с изображениями в правильных местах

## 🧠 BGE-M3 Embeddings

### Конфигурация

```python
embedder = BGEM3Embedder(
    use_fp16=True,      # Half precision
    batch_size=32,      # Оптимально для CPU
    max_length=8192     # Длинный контекст
)
```

### Contextual Enrichment

Каждый чанк обогащается контекстом:
- Заголовок секции
- Предыдущий/следующий чанк (50 токенов)
- Метаданные статьи

**Expansion ratio:** 1.5-2x от оригинала

## ⚡ Оптимизации производительности

### Thread Safety (КРИТИЧНО!)

```bash
# Обязательные переменные окружения
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
```

### Batch Processing

- Размер батча: 20 чанков (было 50)
- Причина: избежание потери векторов
- Результат: 100% синхронизация

### Checkpoint System

```json
{
  "last_processed_arxiv_id": "2508.19244",
  "processed_count": 25,
  "timestamp": "2025-08-27T20:59:00"
}
```

## 📊 Monitoring & Metrics

### Ключевые метрики

- **Processing speed:** 30-60 сек/статья
- **Chunk size:** 512 токенов
- **Vectors per paper:** ~60
- **Storage:** 1-2 MB/статья

### Проверки качества

```bash
# Полнота векторизации
./venv/bin/python -c "
from qdrant_manager import QdrantManager
qm = QdrantManager()
stats = qm.get_collection_stats()
print(f'Coverage: {stats['vector_coverage']}%')"
```

## 🐛 Известные проблемы и решения

### Deadlock после 2-3 статей
**Причина:** Конфликт потоков в Python 3.13  
**Решение:** Использовать Python 3.12 + флаги `--no-batch --no-pipeline`

### Потеря векторов при батчевой обработке
**Причина:** Batch size 50 пропускал статьи с <50 чанков  
**Решение:** Уменьшен до 20

### Изображения не привязаны к чанкам
**Причина:** Отсутствие char_start/char_end в чанках  
**Решение:** Добавлены позиции в _chunk_text()

## 🔗 Интеграции

### Firecrawl API
- Для конвертации PDF → Markdown
- Timeout: 300 секунд
- Retry: 3 попытки

### PostgreSQL
- Connection pool: 10
- Автокоммит для избежания блокировок
- UUID для всех ID

### Qdrant Cloud
- Европейский регион (низкая латентность)
- Автоматическое масштабирование
- Backup каждые 24 часа