# 📊 База данных и операции - ArXiv Collector

**Обновлено:** 27 августа 2025  
**Версия:** 3.9.0  
**Требования:** Python 3.12, PostgreSQL, Qdrant Cloud

## 🚀 Быстрый доступ

### PostgreSQL
```bash
# Подключение
psql -h localhost -U skynet -d arxiv_raw_data

# Быстрая статистика (одной строкой)
psql -U skynet -d arxiv_raw_data -c "SELECT (SELECT COUNT(*) FROM raw_papers) as papers, (SELECT COUNT(*) FROM paper_chunks) as chunks, (SELECT COUNT(*) FROM raw_images) as images;"
```

### Qdrant
```bash
cd "/Users/skynet/Desktop/AI DEV/arxiv-collector"

# Статус коллекций
./venv/bin/python -c "
from qdrant_client import QdrantClient
import os
from dotenv import load_dotenv
load_dotenv()
client = QdrantClient(url=os.getenv('QDRANT_URL'), api_key=os.getenv('QDRANT_API_KEY'))
for col in client.get_collections().collections:
    info = client.get_collection(col.name)
    print(f'{col.name}: {info.points_count} векторов')"
```

### Очистка всех БД
```bash
./venv/bin/python clean_databases.py
```

## 🗄️ PostgreSQL Schema

### Таблица `raw_papers` - Основные данные статей

| Поле | Тип | Описание |
|------|-----|----------|
| id | uuid | PRIMARY KEY |
| arxiv_id | varchar(20) | ArXiv ID (UNIQUE) |
| title | text | Название статьи |
| abstract | text | Аннотация |
| authors | jsonb | Список авторов |
| categories | jsonb | Категории ArXiv |
| full_text | text | Полный текст |
| processing_status | varchar(50) | pending/completed/failed |
| created_at | timestamp | Время создания |

### Таблица `paper_chunks` - Чанки для векторизации

| Поле | Тип | Описание |
|------|-----|----------|
| id | uuid | PRIMARY KEY |
| paper_id | uuid | FK → raw_papers |
| chunk_index | integer | Позиция чанка |
| chunk_text | text | Текст чанка |
| enriched_text | text | Обогащенный текст |
| char_start | integer | Начало в full_text |
| char_end | integer | Конец в full_text |

### Таблица `raw_images` - Извлеченные изображения

Таблица содержит 35 полей для хранения метаданных изображений, включая:
- Хеши и пути (локальные и Яндекс.Диск)
- Позиционирование в документе
- Контекст и подписи
- Технические характеристики
- Статусы загрузки

📖 **[Полное описание схемы таблицы raw_images →](IMAGE_SYSTEM.md#postgresql-database-schema)**

### Остальные таблицы
- `qdrant_sync` - синхронизация с Qdrant
- `processing_status` - история обработки
- `paper_versions` - версии статей

## 🔮 Qdrant Configuration

### Коллекция `arxiv_bge_m3`

**Векторы:**
- Dense: 1024 dimensions (BGE-M3)
- Sparse: для keyword matching

**Payload:**
```json
{
  "arxiv_id": "string",
  "title": "string",
  "chunk_text": "string",
  "chunk_index": "integer",
  "image_positions": ["integer"]
}
```

## 🛠️ Частые операции

### PostgreSQL запросы

```sql
-- Последние статьи
SELECT arxiv_id, title, processing_status, created_at 
FROM raw_papers 
ORDER BY created_at DESC LIMIT 5;

-- Проверка ошибок
SELECT arxiv_id, error_log 
FROM raw_papers 
WHERE processing_status = 'failed';

-- Очистка таблицы
TRUNCATE TABLE raw_papers CASCADE;
```

### Проверка синхронизации

```bash
psql -U skynet -d arxiv_raw_data -c "
SELECT rp.arxiv_id,
       COUNT(pc.id) as chunks,
       COUNT(qs.id) as synced
FROM raw_papers rp
LEFT JOIN paper_chunks pc ON pc.paper_id = rp.id
LEFT JOIN qdrant_sync qs ON qs.chunk_id = pc.id 
WHERE qs.sync_status = 'synced' OR qs.sync_status IS NULL
GROUP BY rp.arxiv_id
HAVING COUNT(pc.id) != COUNT(qs.id);"
```

## 🔧 Решение проблем

### Python версия неправильная
```bash
./venv/bin/python --version  # Должно быть 3.12.x

# Если нет - пересоздать:
rm -rf venv
/opt/homebrew/bin/python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Vector not found в Qdrant
```bash
# Пересоздать коллекцию
./venv/bin/python clean_databases.py
```

## ⚠️ ВАЖНО

- База: `arxiv_raw_data`
- Юзер: `skynet`  
- Пароль: пустой
- Qdrant URL и ключ в `.env`
- ВСЕГДА используй `./venv/bin/python`, НЕ `python`