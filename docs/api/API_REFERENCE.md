# 🔧 API Reference - ArXiv Collector

## Оглавление
- [ArxivCollector](#arxivcollector)
- [ArxivClient](#arxivclient)
- [PDFProcessor](#pdfprocessor)
- [QdrantManager](#qdrantmanager)
- [SparseEncoder](#sparseencoder)
- [Reranker](#reranker)
- [ContextualEmbedder](#contextualembedder)
- [TopicExtractor](#topicextractor)

---

## ArxivCollector

**Главный класс для управления pipeline сбора и обработки статей**

```python
from main import ArxivCollector
```

### Инициализация

```python
collector = ArxivCollector()
```

**Параметры конструктора:**
- Нет параметров, все настройки берутся из `config.py` и `.env`

**При инициализации создаются:**
- ArxivClient для работы с API
- PDFProcessor для обработки документов
- QdrantManager для векторной БД
- SentenceTransformer модель (all-MiniLM-L6-v2)
- SparseEncoder для гибридного поиска
- Reranker для улучшения результатов
- TopicExtractor для извлечения тем

### Методы

#### `collect_papers()`

Основной метод для сбора статей с ArXiv.

```python
results = collector.collect_papers(
    categories=['cs.AI', 'cs.LG'],
    days_back=30,
    max_results=1000,
    resume=True,
    test_mode=False
)
```

**Параметры:**
- `categories` (List[str], optional): Список категорий ArXiv. По умолчанию из config.
- `days_back` (int, optional): Количество дней назад для поиска. Default: 365.
- `max_results` (int, optional): Максимальное количество результатов. Default: None (все).
- `resume` (bool): Продолжить с последнего checkpoint. Default: False.
- `test_mode` (bool): Тестовый режим (100 статей). Default: False.

**Возвращает:**
```python
{
    'processed': 500,      # Обработано статей
    'new_papers': 450,     # Новых статей добавлено
    'failed_papers': 10,   # Неудачных попыток
    'skipped': 40,        # Пропущено (дубликаты)
    'total_time': 3600    # Время выполнения (секунды)
}
```

#### `process_paper()`

Обработка одной статьи.

```python
success = collector.process_paper(paper)
```

**Параметры:**
- `paper` (ArxivPaper): Объект статьи из ArxivClient

**Возвращает:**
- `bool`: True если успешно обработано, False при ошибке

**Процесс обработки:**
1. Скачивание PDF
2. Извлечение текста
3. Генерация embeddings
4. Сохранение в Qdrant

#### `generate_embeddings()`

Генерация векторных представлений текста.

```python
embeddings = collector.generate_embeddings(text)
```

**Параметры:**
- `text` (str): Текст для векторизации (максимум 500 символов)

**Возвращает:**
- `List[float]`: Вектор размерности 384, или None при ошибке

#### `search_papers()`

Поиск статей в коллекции.

```python
results = collector.search_papers(
    query="transformers attention mechanism",
    limit=20,
    search_type="hybrid"
)
```

**Параметры:**
- `query` (str): Поисковый запрос
- `limit` (int): Максимальное количество результатов. Default: 10
- `search_type` (str): Тип поиска ("dense", "sparse", "hybrid", "reranked"). Default: "hybrid"

**Возвращает:**
```python
[
    {
        'id': '2401.12345',
        'title': 'Paper Title',
        'abstract': 'Abstract text...',
        'score': 0.95,
        'published_date': '2024-01-15',
        'categories': ['cs.AI', 'cs.LG']
    },
    ...
]
```

---

## ArxivClient

**Клиент для работы с ArXiv API**

```python
from arxiv_client import ArxivClient
```

### Инициализация

```python
client = ArxivClient()
```

### Методы

#### `search_papers()`

Поиск статей по категориям.

```python
papers = client.search_papers(
    categories=['cs.AI'],
    max_results=100,
    start_index=0
)
```

**Параметры:**
- `categories` (List[str]): Список категорий ArXiv
- `max_results` (int): Максимальное количество результатов
- `start_index` (int): Начальный индекс для пагинации. Default: 0

**Возвращает:**
- `List[ArxivPaper]`: Список объектов статей

#### `get_papers_by_date_range()`

Получение статей за период времени.

```python
papers = client.get_papers_by_date_range(
    categories=['cs.LG'],
    start_date=datetime(2024, 1, 1),
    end_date=datetime(2024, 1, 31),
    max_results=500
)
```

**Параметры:**
- `categories` (List[str]): Список категорий
- `start_date` (datetime): Начальная дата
- `end_date` (datetime): Конечная дата
- `max_results` (int, optional): Максимум результатов

**Возвращает:**
- `List[ArxivPaper]`: Список статей в указанном периоде

### Класс ArxivPaper

```python
class ArxivPaper:
    arxiv_id: str           # ID статьи (например, "2401.12345")
    title: str              # Название
    abstract: str           # Аннотация
    authors: List[str]      # Список авторов
    categories: List[str]   # Категории ArXiv
    published_date: datetime # Дата публикации
    updated_date: datetime  # Дата обновления
    pdf_url: str           # URL для скачивания PDF
    comment: str           # Комментарий автора (если есть)
```

---

## PDFProcessor

**Обработчик PDF документов**

```python
from pdf_processor import PDFProcessor
```

### Инициализация

```python
processor = PDFProcessor()
```

### Методы

#### `download_pdf()`

Скачивание PDF файла.

```python
file_path = processor.download_pdf(
    pdf_url="https://arxiv.org/pdf/2401.12345.pdf",
    arxiv_id="2401.12345"
)
```

**Параметры:**
- `pdf_url` (str): URL для скачивания
- `arxiv_id` (str): ID статьи для именования файла

**Возвращает:**
- `str`: Путь к скачанному файлу, или None при ошибке

#### `extract_text_from_pdf()`

Извлечение текста из PDF.

```python
text = processor.extract_text_from_pdf(pdf_path)
```

**Параметры:**
- `pdf_path` (str): Путь к PDF файлу

**Возвращает:**
- `str`: Извлеченный текст, или None при ошибке

#### `process_paper()`

Полная обработка статьи (скачивание + извлечение).

```python
text = processor.process_paper(paper)
```

**Параметры:**
- `paper` (ArxivPaper): Объект статьи

**Возвращает:**
- `str`: Извлеченный текст, или abstract если PDF недоступен

---

## QdrantManager

**Менеджер векторной базы данных Qdrant**

```python
from qdrant_manager import QdrantManager
```

### Инициализация

```python
manager = QdrantManager(
    url="https://your-cluster.qdrant.io:6333",
    api_key="your_api_key",
    collection_name="arxiv_papers"
)
```

**Параметры:**
- `url` (str, optional): URL Qdrant сервера. Default: из config
- `api_key` (str, optional): API ключ. Default: из config
- `collection_name` (str, optional): Имя коллекции. Default: из config

### Методы

#### `create_collection()`

Создание новой коллекции.

```python
success = manager.create_collection(
    vector_size=384,
    distance="Cosine"
)
```

**Параметры:**
- `vector_size` (int): Размерность векторов. Default: 384
- `distance` (str): Метрика расстояния ("Cosine", "Euclid", "Dot"). Default: "Cosine"

**Возвращает:**
- `bool`: True при успехе

#### `add_paper()`

Добавление статьи в коллекцию.

```python
success = manager.add_paper(
    paper_id="2401.12345",
    vector=[0.1, 0.2, ...],  # 384 dimensions
    metadata={
        'title': 'Paper Title',
        'abstract': 'Abstract text',
        'categories': ['cs.AI'],
        'published_date': '2024-01-15'
    },
    sparse_vector=None  # Optional sparse vector for hybrid search
)
```

**Параметры:**
- `paper_id` (str): Уникальный ID статьи
- `vector` (List[float]): Dense вектор
- `metadata` (dict): Метаданные статьи
- `sparse_vector` (dict, optional): Sparse вектор для гибридного поиска

**Возвращает:**
- `bool`: True при успешном добавлении

#### `search_papers()`

Поиск статей по векторному сходству.

```python
results = manager.search_papers(
    query_vector=[0.1, 0.2, ...],
    limit=10,
    score_threshold=0.7
)
```

**Параметры:**
- `query_vector` (List[float]): Поисковый вектор
- `limit` (int): Количество результатов. Default: 10
- `score_threshold` (float, optional): Минимальный score. Default: None

**Возвращает:**
```python
[
    {
        'id': '2401.12345',
        'score': 0.95,
        'payload': {
            'title': 'Paper Title',
            'abstract': 'Abstract...',
            # ... другие метаданные
        }
    },
    ...
]
```

#### `hybrid_search()`

Гибридный поиск (dense + sparse).

```python
results = manager.hybrid_search(
    dense_vector=[0.1, 0.2, ...],
    sparse_vector={'indices': [1, 5, 10], 'values': [0.5, 0.3, 0.2]},
    limit=10,
    alpha=0.5  # Вес dense поиска (0.5 = равный вес)
)
```

#### `get_collection_info()`

Получение информации о коллекции.

```python
info = manager.get_collection_info()
```

**Возвращает:**
```python
{
    'vectors_count': 10000,
    'indexed_vectors_count': 10000,
    'points_count': 10000,
    'segments_count': 8,
    'config': {...}
}
```

---

## SparseEncoder

**Кодировщик для sparse векторов (TF-IDF)**

```python
from sparse_encoder import SparseEncoder
```

### Инициализация

```python
encoder = SparseEncoder(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2
)
```

**Параметры:**
- `max_features` (int): Максимум признаков. Default: 10000
- `ngram_range` (tuple): Диапазон n-gram. Default: (1, 2)
- `min_df` (int): Минимальная частота документа. Default: 2

### Методы

#### `fit()`

Обучение на корпусе текстов.

```python
encoder.fit(texts)
```

#### `encode()`

Кодирование текста в sparse вектор.

```python
sparse_vector = encoder.encode(text)
```

**Возвращает:**
```python
{
    'indices': [1, 5, 10, ...],  # Индексы ненулевых элементов
    'values': [0.5, 0.3, 0.2, ...]  # Значения
}
```

---

## Reranker

**Модель для реранжирования результатов поиска**

```python
from reranker import Reranker
```

### Инициализация

```python
reranker = Reranker(model_name="BAAI/bge-reranker-v2-m3")
```

### Методы

#### `rerank()`

Переранжирование результатов.

```python
reranked = reranker.rerank(
    query="transformers for NLP",
    documents=[
        "Document 1 text...",
        "Document 2 text...",
    ],
    top_k=5
)
```

**Параметры:**
- `query` (str): Поисковый запрос
- `documents` (List[str]): Список документов для ранжирования
- `top_k` (int, optional): Количество лучших результатов

**Возвращает:**
```python
[
    {'index': 0, 'score': 0.95, 'text': 'Document 1...'},
    {'index': 2, 'score': 0.87, 'text': 'Document 3...'},
    ...
]
```

---

## ContextualEmbedder

**Генератор контекстуальных embeddings с LLM анализом**

```python
from contextual_embedder import ContextualEmbedder
```

### Инициализация

```python
embedder = ContextualEmbedder()
```

### Методы

#### `enrich_chunks_batch()`

Обогащение чанков с LLM анализом (DeepSeek Chat API).

```python
enriched_results = embedder.enrich_chunks_batch(
    chunks=["chunk1", "chunk2"],
    paper_metadata={
        'title': 'Paper Title',
        'abstract': 'Paper abstract...'
    }
)
```

**Параметры:**
- `chunks` (List[str]): Список текстовых чанков
- `paper_metadata` (Dict): Метаданные статьи

**Возвращает:**
```python
[{
    'enriched_text': '<document>...</document>',  # Anthropic-style
    'section_context_added': True,
    'section_path': ['Methods', 'Dataset'],
    'content_description': 'Dataset preprocessing steps...',
    'llm_analyzed': True,
    'expansion_ratio': 1.44
}]
```

#### `_analyze_chunk_with_llm()`

LLM анализ содержимого чанка.

```python
analysis = embedder._analyze_chunk_with_llm(
    chunk_text="Chunk content",
    paper_title="Paper Title",
    paper_abstract="Abstract..."
)
```

**Возвращает:**
```python
{
    'section_path': ['Results', 'Evaluation'],
    'description': 'Performance metrics comparison...'
}
```

#### `create_enriched_chunk_anthropic()`

Создание обогащенного чанка в Anthropic формате.

```python
enriched = embedder.create_enriched_chunk_anthropic(
    chunk_text="Main text",
    paper_title="Title",
    paper_abstract="Abstract",
    section_path=['Methods'],
    chunk_index=5,
    total_chunks=20,
    prev_chunk="Previous content",
    next_chunk="Next content"
)
```

**Параметры:**
- `chunk_text` (str): Основной текст
- `paper_title` (str): Заголовок статьи
- `paper_abstract` (str): Абстракт
- `section_path` (List[str]): Путь секции
- `chunk_index` (int): Индекс чанка
- `total_chunks` (int): Всего чанков
- `prev_chunk` (str, optional): Предыдущий чанк
- `next_chunk` (str, optional): Следующий чанк

**Возвращает:**
- `List[float]`: Контекстуальный вектор

---

## TopicExtractor

**Извлечение тем с использованием Gemini API**

```python
from topic_extractor_gemini import TopicExtractor
```

### Инициализация

```python
extractor = TopicExtractor(api_key="your_gemini_api_key")
```

### Методы

#### `extract_topics()`

Извлечение ключевых тем из текста.

```python
topics = extractor.extract_topics(
    text="Paper abstract or content...",
    max_topics=5
)
```

**Параметры:**
- `text` (str): Текст для анализа
- `max_topics` (int): Максимум тем. Default: 5

**Возвращает:**
```python
[
    {'topic': 'machine learning', 'confidence': 0.95},
    {'topic': 'neural networks', 'confidence': 0.87},
    ...
]
```

---

## Вспомогательные функции

### Config

**Конфигурационные параметры из `config.py`:**

```python
# Основные настройки
BASE_DIR                 # Базовая директория проекта
LOGS_DIR                 # Директория логов
DOWNLOADS_DIR           # Директория для PDF

# Qdrant
QDRANT_URL              # URL сервера
QDRANT_API_KEY          # API ключ
QDRANT_COLLECTION_NAME  # Имя коллекции

# ArXiv
ARXIV_BASE_URL          # API endpoint
ARXIV_MAX_RESULTS       # Максимум результатов за запрос
ARXIV_CATEGORIES        # Список категорий для сбора

# Обработка
PDF_MAX_SIZE_MB         # Максимальный размер PDF
DEFAULT_DAYS_RANGE      # Дней назад по умолчанию
```

### Утилиты валидации

```python
from validate_setup import validate_setup

# Проверка корректности настройки
is_valid = validate_setup()
```

---

## Примеры использования

### Базовый pipeline

```python
# Инициализация
collector = ArxivCollector()

# Сбор статей за последний месяц
results = collector.collect_papers(
    categories=['cs.AI', 'cs.LG'],
    days_back=30
)

print(f"Обработано: {results['processed']}")
print(f"Новых статей: {results['new_papers']}")
```

### Кастомный поиск

```python
# Инициализация компонентов
manager = QdrantManager()
embedder = ContextualEmbedder()
reranker = Reranker()

# Генерация embedding для запроса
query = "transformers for computer vision"
query_embedding = embedder.generate_contextual_embedding(query)

# Гибридный поиск
results = manager.hybrid_search(
    dense_vector=query_embedding,
    limit=50
)

# Реранжирование
documents = [r['payload']['abstract'] for r in results]
reranked = reranker.rerank(query, documents, top_k=10)
```

### Batch обработка

```python
from datetime import datetime, timedelta

collector = ArxivCollector()

# Обработка по месяцам
for month in range(1, 13):
    start = datetime(2024, month, 1)
    end = start + timedelta(days=30)
    
    papers = collector.arxiv_client.get_papers_by_date_range(
        categories=['cs.AI'],
        start_date=start,
        end_date=end
    )
    
    for paper in papers:
        collector.process_paper(paper)
```

---

## Обработка ошибок

Все методы используют логирование и graceful error handling:

```python
import logging

logger = logging.getLogger(__name__)

try:
    results = collector.collect_papers()
except Exception as e:
    logger.error(f"Collection failed: {e}")
    # Checkpoint автоматически сохранен
    # Можно продолжить с --resume
```

---

## Performance Tips

1. **Batch Processing**: Обрабатывайте статьи батчами для эффективности
2. **Checkpoint Frequency**: Настройте частоту checkpoint (default: каждые 50 статей)
3. **Rate Limiting**: Соблюдайте лимиты ArXiv API (3 сек между запросами)
4. **Vector Caching**: Используйте кэширование embeddings для частых запросов
5. **Parallel Processing**: Запускайте несколько процессов для разных категорий

---

*Последнее обновление: Август 2025*