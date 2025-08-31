# 📊 BENCHMARKS - ArXiv Collector System

Полный набор метрик и критериев для оценки качества работы системы ArXiv Collector.
Этот документ используется для систематической проверки всех компонентов системы.

## 🎯 MVP Критерии успеха

Система считается готовой к production если:
- ✅ Pipeline: 95%+ статей успешно обработаны
- ✅ Images: 100% изображений привязаны к чанкам
- ✅ Search: Hit@10 > 80% на тестовых запросах  
- ✅ Performance: Latency < 100ms для поиска

---

## 1. 📥 PIPELINE BENCHMARKS - Загрузка и обработка

### 1.1 Успешность загрузки статей

**Что проверять:**
```sql
-- Общая статистика обработки
SELECT 
    COUNT(*) as total,
    COUNT(CASE WHEN processing_status = 'completed' THEN 1 END) as completed,
    COUNT(CASE WHEN processing_status = 'failed' THEN 1 END) as failed,
    COUNT(CASE WHEN processing_status = 'pending' THEN 1 END) as pending
FROM raw_papers;
```

**Метрики:**
- Success Rate = completed / total * 100%
- Failure Rate = failed / total * 100%
- Processing Coverage = (completed + failed) / total * 100%

**MVP критерии:**
- ✅ Success Rate > 95%
- ⚠️ Failure Rate < 5%
- ✅ Processing Coverage = 100%

### 1.2 Источники данных

**Что проверять:**
```sql
-- Распределение по источникам
SELECT 
    source_type,
    COUNT(*) as count,
    AVG(full_text_size) as avg_size
FROM raw_papers
WHERE processing_status = 'completed'
GROUP BY source_type;
```

**Метрики:**
- HTML Success Rate (ar5iv, arxiv.org/html)
- PDF Fallback Rate (Firecrawl API)
- Average Text Size per Source

**MVP критерии:**
- ✅ Хотя бы один источник работает для каждой статьи
- ✅ full_text не пустой для completed статей

### 1.3 Полнота метаданных

**Что проверять:**
```sql
-- Проверка полноты данных
SELECT 
    COUNT(*) as total,
    COUNT(NULLIF(title, '')) as has_title,
    COUNT(NULLIF(abstract, '')) as has_abstract,
    COUNT(CASE WHEN jsonb_array_length(authors) > 0 THEN 1 END) as has_authors,
    COUNT(CASE WHEN jsonb_array_length(categories) > 0 THEN 1 END) as has_categories,
    COUNT(content_hash) as has_hash
FROM raw_papers
WHERE processing_status = 'completed';
```

**MVP критерии:**
- ✅ 100% имеют title
- ✅ 95%+ имеют abstract
- ✅ 100% имеют authors
- ✅ 100% имеют content_hash (для дедупликации)

---

## 2. 🖼️ IMAGE SYSTEM BENCHMARKS - Система изображений

### 2.1 Извлечение изображений

**Что проверять:**
```sql
-- Статистика извлечения изображений
SELECT 
    p.arxiv_id,
    COUNT(DISTINCT i.id) as image_count,
    COUNT(DISTINCT i.image_hash) as unique_images,
    COUNT(DISTINCT i.chunk_id) as chunks_with_images
FROM raw_papers p
LEFT JOIN raw_images i ON p.id = i.paper_id
GROUP BY p.arxiv_id
ORDER BY image_count DESC;
```

**Метрики:**
- Images per Paper (среднее, медиана, мин, макс)
- Unique Images Ratio = unique_images / total_images
- Image Coverage = papers_with_images / total_papers

**MVP критерии:**
- ✅ Среднее 5-15 изображений на статью
- ✅ Дедупликация работает (unique < total)

### 2.2 Привязка к чанкам

**Что проверять:**
```sql
-- Проверка привязки изображений к чанкам
SELECT 
    COUNT(*) as total_images,
    COUNT(chunk_id) as images_with_chunks,
    COUNT(DISTINCT chunk_id) as unique_chunks,
    AVG(images_per_chunk) as avg_images_per_chunk
FROM (
    SELECT chunk_id, COUNT(*) as images_per_chunk
    FROM raw_images
    GROUP BY chunk_id
) t;
```

**Критические проверки:**
```sql
-- Найти изображения без привязки
SELECT * FROM raw_images WHERE chunk_id IS NULL;

-- Найти чанки с аномально большим количеством изображений (>10)
SELECT chunk_id, COUNT(*) as image_count
FROM raw_images
GROUP BY chunk_id
HAVING COUNT(*) > 10;
```

**MVP критерии:**
- ✅ 100% изображений имеют chunk_id
- ⚠️ Не более 10 изображений на чанк (иначе проблема с привязкой)
- ✅ Распределение равномерное (не все на один чанк)

### 2.3 Метаданные изображений

**Что проверять:**
```sql
-- Полнота метаданных
SELECT 
    COUNT(*) as total,
    COUNT(caption) as has_caption,
    COUNT(alt_text) as has_alt_text,
    COUNT(context_before) as has_context,
    COUNT(position_in_doc) as has_position,
    COUNT(text_position) as has_text_position,
    COUNT(image_type) as has_type
FROM raw_images;
```

**Проверка корректности позиций (после v3.9.4 - улучшенный алгоритм):**
```sql
-- Проверить что позиции реалистичные (не слишком маленькие)
SELECT 
    p.arxiv_id,
    AVG(i.position_in_doc) as avg_position,
    MIN(i.position_in_doc) as min_position,
    MAX(i.position_in_doc) as max_position,
    LENGTH(p.full_text) as text_length,
    ROUND(100.0 * AVG(i.position_in_doc) / LENGTH(p.full_text), 2) as avg_position_percent
FROM raw_images i
JOIN raw_papers p ON i.paper_id = p.id
GROUP BY p.arxiv_id, p.full_text
HAVING COUNT(i.id) > 0;
```

**Проверка точности позиций для Figure captions:**
```sql
-- Сравнение сохранённых позиций с реальными для Figure captions
SELECT 
    i.caption,
    i.position_in_doc as saved_position,
    position('Figure ' || SPLIT_PART(i.caption, ':', 1) || ':' IN p.full_text) as real_position,
    ABS(i.position_in_doc - position('Figure ' || SPLIT_PART(i.caption, ':', 1) || ':' IN p.full_text)) as difference
FROM raw_images i
JOIN raw_papers p ON i.paper_id = p.id
WHERE i.caption LIKE 'Figure %:%'
ORDER BY i.position_in_doc
LIMIT 10;
```

**MVP критерии:**
- ✅ 70%+ имеют caption или alt_text
- ✅ 100% имеют context (before/after)
- ✅ 100% имеют position_in_doc и text_position (равные значения)
- ✅ Средняя позиция > 10000 для документов с изображениями не в начале
- ✅ 80%+ классифицированы по типу
- ✅ **NEW v3.9.4:** Позиции Figure captions отличаются от реальных не более чем на 1-2 символа

### 2.4 Yandex.Disk Integration & Search (v4.1.0)

**Что проверять:**

#### Сохранение на Yandex.Disk
```sql
-- Проверка загрузки на Yandex.Disk
SELECT 
    COUNT(*) as total_images,
    COUNT(yandex_disk_url) as with_url,
    COUNT(yandex_disk_path) as with_path,
    COUNT(CASE WHEN yandex_disk_path LIKE '/Приложения/arxiv/by_paper/%' THEN 1 END) as new_structure,
    COUNT(CASE WHEN upload_status = 'uploaded' THEN 1 END) as uploaded
FROM raw_images
WHERE created_at > NOW() - INTERVAL '7 days';  -- Проверяем только новые
```

**MVP критерии:**
- ✅ 100% новых изображений имеют yandex_disk_path
- ✅ Путь соответствует структуре `/Приложения/arxiv/by_paper/{arxiv_id}/`
- ✅ upload_status = 'uploaded' для всех обработанных

#### Связь изображений с чанками при поиске
```python
# Проверка через ImageSearchSystem
from image_search_system import ImageSearchSystem
from postgres_manager import PostgresManager

search = ImageSearchSystem()
postgres = PostgresManager()

# Тест 1: Поиск возвращает изображения
results = search.search_with_images("transformer attention", limit=5)
for result in results:
    print(f"Chunk {result.chunk_index}: {len(result.images)} images")
    assert len(result.images) >= 0, "Images should be included"
    
    # Проверяем что изображения правильно привязаны к чанку
    with postgres.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT COUNT(*) FROM raw_images 
                WHERE chunk_id = %s
            """, (result.chunk_id,))
            db_count = cur.fetchone()[0]
            assert db_count == len(result.images), f"Mismatch: DB has {db_count}, returned {len(result.images)}"
```

#### Проверка image_positions в Qdrant
```python
# Проверка что image_positions сохраняются в Qdrant payload
from qdrant_client import QdrantClient
import os
from dotenv import load_dotenv

load_dotenv()
client = QdrantClient(url=os.getenv('QDRANT_URL'), api_key=os.getenv('QDRANT_API_KEY'))

# Получаем случайные точки и проверяем payload
points = client.scroll(
    collection_name='arxiv_bge_m3',
    limit=10,
    with_payload=True
)[0]

for point in points:
    chunk_id = point.payload.get('chunk_id')
    image_positions = point.payload.get('image_positions', [])
    
    # Для чанков с изображениями должны быть image_positions
    if chunk_id:
        # Проверяем в PostgreSQL
        with postgres.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM raw_images WHERE chunk_id = %s", (chunk_id,))
                db_images = cur.fetchone()[0]
                
                if db_images > 0:
                    assert len(image_positions) > 0, f"Chunk {chunk_id} has {db_images} images in DB but no image_positions in Qdrant"
```

**MVP критерии:**
- ✅ search_with_images() возвращает правильное количество изображений
- ✅ Изображения соответствуют chunk_id из базы данных
- ✅ image_positions сохраняются в Qdrant для чанков с изображениями
- ✅ При поиске изображения корректно извлекаются из payload или БД

---

## 3. 📄 CHUNKING BENCHMARKS - Чанкинг и векторизация

### 3.1 Качество чанкинга

**Что проверять:**
```sql
-- Статистика чанков
SELECT 
    paper_id,
    COUNT(*) as chunk_count,
    AVG(LENGTH(chunk_text)) as avg_chunk_size,
    MIN(char_start) as first_pos,
    MAX(char_end) as last_pos,
    MAX(char_end) - MIN(char_start) as coverage
FROM paper_chunks
GROUP BY paper_id;
```

**Метрики:**
- Chunks per Paper (среднее: 80-100)
- Average Chunk Size (целевое: ~2000-3000 символов)
- Text Coverage = (max(char_end) - min(char_start)) / full_text_size

**MVP критерии:**
- ✅ 100% чанков имеют char_start и char_end
- ✅ Позиции не пересекаются
- ✅ Coverage > 95% текста статьи

### 3.2 Обогащение контекстом

**Что проверять:**
```sql
-- Проверка enriched текста
SELECT 
    COUNT(*) as total,
    COUNT(enriched_text) as has_enriched,
    COUNT(section_title) as has_section,
    AVG(LENGTH(enriched_text) / NULLIF(LENGTH(chunk_text), 0)) as expansion_ratio
FROM paper_chunks;
```

**MVP критерии:**
- ✅ 100% чанков имеют enriched_text
- ✅ Expansion ratio: 1.3-2.0 (контекст добавлен)
- ✅ 80%+ имеют section_title

### 3.3 Синхронизация с Qdrant

**Что проверять:**
```python
# Проверка синхронизации
from qdrant_client import QdrantClient

# Подключение к Qdrant
client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
collection_info = client.get_collection('arxiv_bge_m3')

# Сравнение с PostgreSQL
chunks_in_pg = "SELECT COUNT(*) FROM paper_chunks"
vectors_in_qdrant = collection_info.points_count

sync_rate = vectors_in_qdrant / chunks_in_pg * 100
```

**MVP критерии:**
- ✅ 100% синхронизация (каждый чанк = вектор)
- ✅ Все векторы имеют dense и sparse компоненты
- ✅ Payload содержит arxiv_id и chunk_index

---

## 4. 🔍 SEARCH QUALITY BENCHMARKS - Качество поиска

### 4.1 Information Retrieval метрики

**Тестовый набор запросов:**
```python
test_queries = [
    # Keyword queries (простые)
    "transformer attention mechanism",
    "BERT fine-tuning",
    "graph neural networks",
    
    # Semantic queries (сложные)  
    "How do large language models understand context?",
    "Methods for reducing catastrophic forgetting",
    
    # Domain-specific queries
    "medical image segmentation deep learning",
    "protein structure prediction AlphaFold"
]
```

**Метрики для расчета:**
- **Hit@k** (k=1,3,5,10) - есть ли релевантный документ в топ-k
- **nDCG@k** - качество ранжирования (0-1)
- **MRR** - Mean Reciprocal Rank (позиция первого релевантного)
- **MAP** - Mean Average Precision

**MVP критерии:**
- ✅ Hit@10 > 80% (находит релевантное в топ-10)
- ✅ Hit@5 > 60%
- ✅ nDCG@10 > 0.6
- ✅ MRR > 0.5 (релевантное в топ-2)

### 4.2 Сравнение методов поиска

**Методы для сравнения:**
1. **Dense-only** - только BGE-M3 embeddings
2. **Hybrid** - Dense + Sparse с RRF fusion
3. **Hybrid+Rerank** - с дополнительным reranker

**Ожидаемые улучшения:**
- Hybrid > Dense на 10-20%
- Hybrid+Rerank > Hybrid на 5-10%

**Как проверять:**
```python
# Запустить validate_50_queries.py
./venv/bin/python validate_50_queries.py

# Или evaluate_search.py для детальной оценки
./venv/bin/python evaluate_search.py
```

---

## 5. 🔐 DATA INTEGRITY BENCHMARKS - Целостность данных

### 5.1 Консистентность БД

**Что проверять:**
```sql
-- Проверка внешних ключей
SELECT 
    'Chunks без papers' as check_type,
    COUNT(*) as count
FROM paper_chunks 
WHERE paper_id NOT IN (SELECT id FROM raw_papers)
UNION ALL
SELECT 
    'Images без papers',
    COUNT(*)
FROM raw_images
WHERE paper_id NOT IN (SELECT id FROM raw_papers)
UNION ALL  
SELECT 
    'Images с несуществующими chunks',
    COUNT(*)
FROM raw_images
WHERE chunk_id IS NOT NULL 
    AND chunk_id NOT IN (SELECT id FROM paper_chunks);
```

**MVP критерии:**
- ✅ 0 orphaned записей
- ✅ Все foreign keys валидны
- ✅ Нет дубликатов по уникальным полям

### 5.2 Проверка векторов

**Что проверять:**
```python
# Проверка наличия векторов для всех чанков
missing_vectors = """
    SELECT pc.id, pc.qdrant_point_id
    FROM paper_chunks pc
    WHERE pc.qdrant_point_id IS NULL
    OR NOT EXISTS (
        SELECT 1 FROM qdrant_points 
        WHERE id = pc.qdrant_point_id
    )
"""
```

**MVP критерии:**
- ✅ 100% чанков имеют qdrant_point_id
- ✅ Все point_id существуют в Qdrant
- ✅ Нет потерянных векторов

---

## 6. ⚡ PERFORMANCE BENCHMARKS - Производительность

### 6.1 Скорость обработки

**Что измерять:**
```sql
-- Время обработки статей
SELECT 
    AVG(EXTRACT(EPOCH FROM (processed_at - created_at))) as avg_processing_time,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY EXTRACT(EPOCH FROM (processed_at - created_at))) as median_time,
    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY EXTRACT(EPOCH FROM (processed_at - created_at))) as p95_time
FROM raw_papers
WHERE processing_status = 'completed';
```

**MVP критерии:**
- ✅ Среднее время < 60 сек/статья
- ⚠️ P95 < 120 сек/статья

### 6.2 Производительность поиска

**Что измерять:**
- Query latency (среднее, p95, p99)
- Throughput (queries per second)
- Concurrent query handling

**MVP критерии:**
- ✅ Average latency < 100ms
- ✅ P95 latency < 200ms
- ✅ Throughput > 10 QPS

### 6.3 Использование ресурсов

**Что мониторить:**
- PostgreSQL размер БД
- Qdrant memory usage
- Disk space для изображений

**Метрики:**
```sql
-- Размер данных
SELECT 
    pg_size_pretty(pg_database_size('arxiv_raw_data')) as db_size,
    pg_size_pretty(pg_relation_size('raw_papers')) as papers_size,
    pg_size_pretty(pg_relation_size('paper_chunks')) as chunks_size,
    pg_size_pretty(pg_relation_size('raw_images')) as images_size;
```

**MVP критерии:**
- ✅ < 2MB на статью общий размер
- ✅ < 100KB на чанк

---

## 📋 Чек-лист валидации системы

### Быстрая проверка (5 минут):
```bash
# 1. Проверить количество данных
psql -U skynet -d arxiv_raw_data -c "
    SELECT 
        (SELECT COUNT(*) FROM raw_papers) as papers,
        (SELECT COUNT(*) FROM paper_chunks) as chunks,
        (SELECT COUNT(*) FROM raw_images) as images;
"

# 2. Проверить синхронизацию с Qdrant
./venv/bin/python -c "
from qdrant_client import QdrantClient
import os
from dotenv import load_dotenv
load_dotenv()
client = QdrantClient(url=os.getenv('QDRANT_URL'), api_key=os.getenv('QDRANT_API_KEY'))
print(f'Vectors: {client.get_collection('arxiv_bge_m3').points_count}')
"

# 3. Проверить привязку изображений
psql -U skynet -d arxiv_raw_data -c "
    SELECT 
        COUNT(*) as total_images,
        COUNT(chunk_id) as with_chunks,
        COUNT(DISTINCT chunk_id) as unique_chunks
    FROM raw_images;
"
```

### Полная валидация (30 минут):
1. Запустить `validate_system_completion.py`
2. Запустить `validate_50_queries.py` 
3. Проверить все SQL запросы из этого документа
4. Сгенерировать отчет с метриками

---

## 🚨 Критические проблемы

Если обнаружены эти проблемы, система НЕ готова:

1. ❌ Success rate загрузки < 90%
2. ❌ Изображения не привязаны к чанкам
3. ❌ Синхронизация PostgreSQL-Qdrant < 100%
4. ❌ Hit@10 < 70% на тестовых запросах
5. ❌ Latency > 200ms для поиска

---

## 📝 История обновлений

### v4.1.0 (28 августа 2025)
- **Новая система поиска изображений (ImageSearchSystem)**
  - Унифицированный интерфейс для поиска с автоматическим получением изображений
  - Реорганизация Yandex.Disk: `/by_paper/{arxiv_id}/` для масштабируемости
  - Добавлены поля `yandex_full_path` и `chunk_position` в БД
  - Метод `search_with_images()` автоматически возвращает связанные изображения
  - Миграция существующих изображений в новую структуру

### v3.9.4 (28 августа 2025)
- **Улучшен алгоритм поиска позиций изображений**
  - Для Figure captions используется точный поиск по префиксу "Figure X:"
  - Передача full_text из БД через всю цепочку обработки
  - Точность позиций улучшена до 1-2 символов разницы
  - Добавлена проверка корректности найденных позиций

---

*Последнее обновление: 28 августа 2025*