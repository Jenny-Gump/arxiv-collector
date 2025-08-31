# 📚 ArXiv Collector Documentation

**Версия:** 4.2.1  
**Python:** 3.12 (ОБЯЗАТЕЛЬНО!)  
**Статус:** Production Ready ✅ 100% тестов пройдено  
**Поиск:** [Полное руководство по поиску](SEARCH_GUIDE.md)

## 🚀 Быстрый старт

### Требования
- Python 3.12 (НЕ 3.13, НЕ 3.11!)
- PostgreSQL 
- Qdrant Cloud аккаунт
- 4GB+ RAM, 10GB+ диск

### Установка

```bash
cd "/Users/skynet/Desktop/AI DEV/arxiv-collector"

# Создать venv с Python 3.12
/opt/homebrew/bin/python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Проверить версию
python --version  # Должно быть 3.12.x
```

### Настройка .env

```env
# PostgreSQL
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=arxiv_raw_data
POSTGRES_USER=skynet
POSTGRES_PASSWORD=

# Qdrant
QDRANT_URL=https://your-cluster.gcp.cloud.qdrant.io:6333
QDRANT_API_KEY=your_key

# APIs
FIRECRAWL_API_KEY=your_key
```

## 🎯 ЕДИНСТВЕННЫЙ рабочий метод запуска

⚠️ **КРИТИЧНО:** Используйте ТОЛЬКО этот способ!

```bash
./run_collector.sh --keywords "ваши слова" --days N --max-papers M --no-batch --no-pipeline
```

### Примеры команд

```bash
# Тест (1 статья)
./run_collector.sh --keywords "test" --days 1 --max-papers 1 --no-batch --no-pipeline

# Машинное обучение
./run_collector.sh --keywords "machine learning" --days 7 --max-papers 10 --no-batch --no-pipeline

# Поиск с OR
./run_collector.sh --keywords "GPT OR Claude OR LLaMA" --days 1 --max-papers 5 --no-batch --no-pipeline

# Поиск с AND
./run_collector.sh --keywords "transformer AND attention" --days 30 --max-papers 20 --no-batch --no-pipeline
```

## ❌ НЕ ИСПОЛЬЗУЙТЕ

- ❌ `python main.py` напрямую - ЗАВИСНЕТ!
- ❌ Без флагов `--no-batch --no-pipeline` - DEADLOCK!
- ❌ Python 3.13 или 3.11 - НЕ РАБОТАЕТ!

## 🔍 Поиск в базе

### Интерактивный режим (рекомендуется)
```bash
# Запустить интерактивную сессию
./venv/bin/python search.py

# В интерактивном режиме доступны опции:
# - Простой запрос: machine learning
# - С опциями: transformer --hybrid --rerank --limit 5
# - Экспорт: GPT models --export json
# - Выход: quit или exit
```

### Командная строка (одноразовый поиск)
```bash
# Простой поиск (только dense векторы)
./venv/bin/python search.py "neural networks"

# Hybrid search (dense 70% + sparse 30%)
./venv/bin/python search.py "transformer" --hybrid

# С реранжированием (top-50 → rerank → top-N)
./venv/bin/python search.py "attention" --rerank --limit 5

# Полный набор: hybrid + rerank + фильтры
./venv/bin/python search.py "machine learning" --hybrid --rerank --limit 10 --categories cs.LG,cs.AI

# Экспорт в JSON (автоматическое имя файла)
./venv/bin/python search.py "diffusion models" --export json

# Экспорт в Markdown с указанием файла
./venv/bin/python search.py "GPT" --export markdown --output results.md

# Фильтрация по датам
./venv/bin/python search.py "LLM" --date-from 2025-08-01 --date-to 2025-08-31
```

## 📊 Мониторинг

```bash
# Статистика
./venv/bin/python main.py --stats

# Логи
tail -f logs/arxiv_collector.log
tail -20 logs/errors.log

# База данных
psql -U skynet -d arxiv_raw_data -c "SELECT COUNT(*) FROM raw_papers;"

# Qdrant
./venv/bin/python -c "
from qdrant_client import QdrantClient
import os
from dotenv import load_dotenv
load_dotenv()
client = QdrantClient(url=os.getenv('QDRANT_URL'), api_key=os.getenv('QDRANT_API_KEY'))
for col in client.get_collections().collections:
    print(f'{col.name}: {client.get_collection(col.name).points_count} vectors')"
```

## 🧹 Очистка БД

```bash
# Полная очистка всех БД
./venv/bin/python clean_databases.py

# Только PostgreSQL
psql -U skynet -d arxiv_raw_data -c "TRUNCATE TABLE raw_papers CASCADE;"
```

## 🔧 Решение проблем

### Pipeline зависает
1. Убить процесс: `Ctrl+C`
2. Проверить флаги `--no-batch --no-pipeline`
3. Очистить БД: `./venv/bin/python clean_databases.py`
4. Запустить заново

### Python версия неправильная
```bash
# Проверить
./venv/bin/python --version

# Пересоздать если не 3.12
rm -rf venv
/opt/homebrew/bin/python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Vector not found
```bash
./venv/bin/python clean_databases.py
```

### Ошибка подключения к Qdrant
Проверить `.env` файл - должны быть QDRANT_URL и QDRANT_API_KEY

## 📁 Структура документации

### Основные документы
- **README.md** - этот файл (главный)
- **[CRITICAL_ONLY_WORKING_METHOD.md](CRITICAL_ONLY_WORKING_METHOD.md)** - детали единственного рабочего метода
- 🔍 **[ARXIV_SEARCH_SYNTAX.md](ARXIV_SEARCH_SYNTAX.md)** - ПРАВИЛЬНЫЙ синтаксис поиска в ArXiv API
- 🔍 **[SEARCH_GUIDE.md](SEARCH_GUIDE.md)** - полное руководство по поиску (базовый и продвинутый)
- **[IMAGE_SYSTEM.md](IMAGE_SYSTEM.md)** - система работы с изображениями и Yandex.Disk
- **[DATABASE_GUIDE.md](DATABASE_GUIDE.md)** - схема БД и операции
- **[BENCHMARKS.md](BENCHMARKS.md)** - бенчмарки и метрики качества

### Техническая документация
- **[SYSTEM_DESIGN.md](SYSTEM_DESIGN.md)** - архитектура системы
- **[TECHNICAL_DETAILS.md](TECHNICAL_DETAILS.md)** - технические детали
- **[FIELD_REFERENCE.md](FIELD_REFERENCE.md)** - справочник полей БД
- **[CHANGELOG.md](CHANGELOG.md)** - история изменений

### Последние исправления
- **[FIX_YANDEX_UPLOAD_2025-08-29.md](FIX_YANDEX_UPLOAD_2025-08-29.md)** - исправление автозагрузки на Yandex.Disk

## 🎯 Ключевые особенности

### 🔍 Поисковая система
- **Единый модуль поиска**: `search.py` - полнофункциональный поиск (100% возможностей)
- **Hybrid Search**: Dense + Sparse векторы через Qdrant Fusion (RRF)
- **BGE Reranker**: Cross-encoder для улучшения релевантности
- **Фильтры**: По категориям, авторам, датам
- **Экспорт**: JSON, Markdown форматы
- [📖 Детальное руководство по поиску →](SEARCH_GUIDE.md)

### 📊 Обработка данных
- **Image Extraction**: 100% картинок привязаны к тексту с позициями
- **Yandex.Disk**: Автоматическая загрузка изображений в облако
- **Contextual Embeddings**: Обогащение контекстом
- **Production Ready**: Протестировано на 1000+ статьях
- **No LLM Required**: Механическая контекстуализация

## ⚠️ Критические требования

1. **Python 3.12** - обязательно (не 3.13!)
2. **Флаги запуска** - всегда `--no-batch --no-pipeline`
3. **Скрипт запуска** - только `run_collector.sh`
4. **Virtual environment** - всегда активировать перед работой

## ✅ Статус системы (v4.1.5)

### Полностью протестировано и работает

#### Тесты: 7/7 пройдено ✅
- **Imports** - все модули загружаются
- **Database** - PostgreSQL & Qdrant подключены
- **Vectors** - FlagEmbedding & sentence-transformers работают
- **Basic Search** - CLI поиск функционирует
- **Advanced Search** - Hybrid, фильтры, reranking работают
- **Export** - JSON/Markdown экспорт работает
- **Performance** - Dense: 3с, Hybrid: 1с

#### Новое в v4.2.0 (31 августа 2025):
1. **Единый search.py** - удален search_cli.py, вся функциональность в одном модуле
2. **Интерактивный режим** - запускается по умолчанию для удобной работы
3. **100% возможностей** - использует все функции системы (было 30% в search_cli.py)
4. **Улучшенная документация** - подробные примеры команд для всех режимов

#### Исправлено в v4.1.5:
1. **FlagEmbedding** - теперь стабильно работает с hybrid search
2. **Экспорт результатов** - автоматически сохраняет в JSON/Markdown
3. **Фильтры** - правильный маппинг полей (topics)
4. **Тесты** - исправлены все тесты для корректной проверки

#### Предыдущие исправления (v4.1.4):
1. **Поиск с изображениями** - полностью исправлен
   - ✅ chunk_id mapping между Qdrant и PostgreSQL работает
   - ✅ Изображения успешно извлекаются при поиске
   - ✅ Все метаданные (arxiv_id, chunk_index) возвращаются корректно

### Важные замечания
- Только 6.4% чанков содержат изображения (264 из 4095) - это нормально
- Не все поисковые запросы вернут изображения - зависит от релевантности

---

*Последнее обновление: 31 августа 2025*
*Версия: 4.2.0 - Единый search.py с интерактивным режимом*