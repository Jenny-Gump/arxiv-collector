# 📚 Field Reference Guide - ArXiv Collector v4.1.0

## ⚠️ CRITICAL: Правильные названия полей

Эта документация создана чтобы НЕ ПУТАТЬСЯ в полях базы данных!

---

## 🗄️ PostgreSQL Tables

### 📄 raw_papers
Основная таблица со статьями

| Field | Type | Description | Example |
|-------|------|-------------|---------|
| id | UUID | Primary key | `5801ff66-6cf1-4c54-8210-5b02065fbac7` |
| arxiv_id | TEXT | ArXiv identifier | `2401.12345` |
| title | TEXT | Paper title | `Attention Is All You Need` |
| abstract | TEXT | Paper abstract | `We propose a new simple...` |
| authors | TEXT[] | List of authors | `{John Doe, Jane Smith}` |
| categories | TEXT[] | ArXiv categories | `{cs.LG, cs.AI}` |
| published_date | TIMESTAMP | Publication date | `2024-01-15 10:00:00` |
| updated_date | TIMESTAMP | Last update date | `2024-01-20 15:30:00` |
| pdf_url | TEXT | PDF download URL | `https://arxiv.org/pdf/2401.12345.pdf` |
| html_url | TEXT | HTML version URL | `https://ar5iv.org/abs/2401.12345` |
| raw_source | TEXT | Original HTML/PDF | `<html>...` |
| markdown_content | TEXT | Converted markdown | `# Introduction...` |
| full_text | TEXT | Plain text | `Introduction This paper...` |
| metadata | JSONB | Extra metadata | `{"pages": 12, "figures": 5}` |
| created_at | TIMESTAMP | Record creation | `2024-08-29 10:00:00` |
| updated_at | TIMESTAMP | Record update | `2024-08-29 10:00:00` |

### 📑 paper_chunks
Чанки текста для векторного поиска

| Field | Type | Description | Example |
|-------|------|-------------|---------|
| id | UUID | Primary key | `abc123...` |
| paper_id | UUID | Link to raw_papers | `5801ff66...` |
| chunk_index | INTEGER | Chunk order | `0, 1, 2...` |
| chunk_text | TEXT | Chunk content | `The transformer architecture...` |
| chunk_metadata | JSONB | Metadata | `{"start_char": 0, "end_char": 1000}` |
| embedding_id | TEXT | Qdrant point ID | `point_123` |
| created_at | TIMESTAMP | Creation time | `2024-08-29 10:00:00` |

### 🖼️ raw_images (САМАЯ ВАЖНАЯ!)
Таблица с изображениями и их метаданными

| Field | Type | Description | Example | ⚠️ |
|-------|------|-------------|---------|-----|
| id | UUID | Primary key | `def456...` | |
| paper_id | UUID | Link to paper | `5801ff66...` | |
| chunk_id | UUID | Link to chunk | `abc123...` | |
| image_hash | VARCHAR(64) | SHA-256 hash | `a1b2c3d4...` | |
| image_data | BYTEA | Binary data | `\x89PNG...` | |
| image_url | TEXT | Original URL | `https://ar5iv.org/img/...` | |
| caption | TEXT | Image caption | `Figure 1: Model architecture` | |
| text_position | INTEGER | Position in text | `37644` | |
| chunk_position | INTEGER | Position in chunk | `1` | |
| context | TEXT | Surrounding text | `As shown in Figure 1...` | |
| image_type | VARCHAR(50) | Type | `figure`, `table`, `equation` | |
| width | INTEGER | Width in pixels | `800` | |
| height | INTEGER | Height in pixels | `600` | |
| **yandex_disk_url** | TEXT | Public URL | `https://yadi.sk/d/abc123` | ✅ USE THIS |
| **yandex_disk_path** | TEXT | Path on Yandex | `/Приложения/arxiv/by_paper/2401.12345/hash.png` | ✅ USE THIS |
| upload_status | VARCHAR(50) | Upload status | `uploaded`, `pending`, `failed` | |
| created_at | TIMESTAMP | Creation time | `2024-08-29 10:00:00` | |

### ❌ ПОЛЯ КОТОРЫХ НЕТ (НЕ СУЩЕСТВУЮТ!)
- ~~`yandex_full_path`~~ - **НЕТ ТАКОГО ПОЛЯ! Используй `yandex_disk_path`**
- ~~`yandex_path`~~ - **НЕТ ТАКОГО ПОЛЯ!**
- ~~`full_path`~~ - **НЕТ ТАКОГО ПОЛЯ!**

---

## 🔍 Qdrant Payload Fields

### Collection: arxiv_bge_m3

| Field | Type | Description | Example |
|-------|------|-------------|---------|
| arxiv_id | string | Paper ID | `2401.12345` |
| paper_id | string | PostgreSQL UUID | `5801ff66...` |
| chunk_id | string | Chunk UUID | `abc123...` |
| chunk_index | number | Chunk order | `0` |
| chunk_text | string | Text content | `The transformer...` |
| title | string | Paper title | `Attention Is All You Need` |
| authors | array | Author list | `["John Doe", "Jane Smith"]` |
| categories | array | Categories | `["cs.LG", "cs.AI"]` |
| published_date | string | Date | `2024-01-15` |
| image_positions | array | Images in chunk | See below |

### image_positions структура
```json
{
  "hash": "a1b2c3d4...",
  "url": "https://yadi.sk/d/abc123",
  "caption": "Figure 1: Architecture",
  "position": 250
}
```

---

## 🔧 Использование в коде

### ✅ ПРАВИЛЬНО
```python
# ImageManager сохраняет в image_info:
image_info['yandex_disk_url'] = public_url
image_info['yandex_disk_path'] = remote_path

# PostgresManager читает из image_info:
yandex_path = img.get('yandex_disk_path')
yandex_url = img.get('yandex_disk_url')

# ImageSearchSystem использует:
@dataclass
class ImageInfo:
    yandex_disk_url: str
    yandex_disk_path: str  # НЕ yandex_full_path!
```

### ❌ НЕПРАВИЛЬНО
```python
# НЕ ДЕЛАЙ ТАК:
image_info['yandex_full_path'] = path  # ТАКОГО ПОЛЯ НЕТ!
row['yandex_full_path']  # ОШИБКА!
ImageInfo(yandex_full_path=...)  # НЕПРАВИЛЬНО!
```

---

## 📊 SQL Queries

### Проверка Yandex.Disk интеграции
```sql
SELECT 
    COUNT(*) as total,
    COUNT(yandex_disk_path) as with_path,  -- НЕ yandex_full_path!
    COUNT(yandex_disk_url) as with_url
FROM raw_images
WHERE created_at > NOW() - INTERVAL '7 days';
```

### Проверка связи изображений с чанками
```sql
SELECT 
    c.chunk_index,
    COUNT(i.id) as image_count,
    STRING_AGG(i.yandex_disk_path, ', ') as paths  -- НЕ yandex_full_path!
FROM paper_chunks c
LEFT JOIN raw_images i ON i.chunk_id = c.id
WHERE c.paper_id = (SELECT id FROM raw_papers WHERE arxiv_id = '2401.12345')
GROUP BY c.chunk_index
ORDER BY c.chunk_index;
```

---

## 🚨 Памятка для разработчика

1. **ВСЕГДА** используй `yandex_disk_path` для пути на Яндекс.Диске
2. **ВСЕГДА** используй `yandex_disk_url` для публичной ссылки
3. **НИКОГДА** не используй `yandex_full_path` - его НЕТ!
4. **ПРОВЕРЯЙ** названия полей перед использованием
5. **ЧИТАЙ** эту документацию когда сомневаешься

---

## 📝 История изменений

### v4.1.0 (2025-08-29)
- ✅ Исправлена путаница с полями
- ✅ `yandex_disk_path` - правильное поле для пути
- ✅ `yandex_disk_url` - правильное поле для URL
- ❌ Удалены упоминания несуществующего `yandex_full_path`

### v4.0.0 (2025-08-28)
- Добавлена интеграция с Яндекс.Диском
- Созданы поля yandex_disk_path и yandex_disk_url

---

## 🔗 Связанная документация

- [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md) - Архитектура системы
- [DATABASE_SCHEMA.md](DATABASE_SCHEMA.md) - Схема БД
- [IMAGE_SYSTEM.md](IMAGE_SYSTEM.md) - Система изображений
- [BENCHMARKS.md](BENCHMARKS.md) - Валидация и тесты