# 🔧 FIX: Автоматическая загрузка на Яндекс.Диск

**Дата исправления:** 29 августа 2025  
**Проблема:** Изображения не загружались на Яндекс.Диск при обработке статей  
**Статус:** ✅ ИСПРАВЛЕНО

## Проблема

При запуске pipeline изображения извлекались и сохранялись локально, но НЕ загружались на Яндекс.Диск. В базе данных:
- `upload_status` = 'pending' для всех изображений
- `yandex_disk_url` = NULL
- 0 из 169 изображений были загружены

## Причина

В файле `config.py` переменная `YANDEX_DISK_ENABLED` по умолчанию была установлена в `"false"`:

```python
# До исправления (строка 101)
YANDEX_DISK_ENABLED = os.getenv("YANDEX_DISK_ENABLED", "false").lower() == "true"
```

Из-за этого класс `YandexDiskStorage` не инициализировался в `ImageStorage`, и загрузка не происходила.

## Исправление

### 1. config.py (строка 101)
```python
# После исправления
YANDEX_DISK_ENABLED = os.getenv("YANDEX_DISK_ENABLED", "true").lower() == "true"
```

### 2. config.py (строка 99) - обновлён путь
```python
# До
YANDEX_DISK_FOLDER = os.getenv("YANDEX_DISK_FOLDER", "/ArxivCollector/images")
# После
YANDEX_DISK_FOLDER = os.getenv("YANDEX_DISK_FOLDER", "/Приложения/arxiv")
```

### 3. image_manager.py (строки 62-76) - добавлено логирование
```python
# Добавлена диагностика инициализации
logger.info(f"🔍 YANDEX_DISK_ENABLED = {config.YANDEX_DISK_ENABLED}")
logger.info(f"🔍 YANDEX_DISK_TOKEN exists = {bool(config.YANDEX_DISK_TOKEN)}")
```

## Как работает теперь

1. При запуске pipeline инициализируется `ImageStorage` с активным `YandexDiskStorage`
2. При обработке каждого изображения в `process_image()`:
   - Изображение сохраняется локально
   - Автоматически вызывается `upload_image_data()` 
   - Генерируется публичная ссылка
   - URL и статус сохраняются в БД

## Результаты тестирования

### До исправления:
- 169 изображений с `upload_status = 'pending'`
- 0 изображений на Яндекс.Диск

### После исправления:
- ✅ Статья 2508.21060: 7 изображений обработано
- ✅ Все загружены на Яндекс.Диск
- ✅ Публичные ссылки сгенерированы
- ✅ `upload_status = 'completed'` в БД

### Пример вывода:
```
📤 Calling upload_image_data with: remote_name=479f67...png, category=figure
✅ Uploaded image data to Yandex.Disk: /Приложения/arxiv/by_paper/2508.21060/479f67...png
📥 Yandex upload returned: {'public_url': 'https://yadi.sk/d/sBNQctjmj9naPQ'}
☁️ Image uploaded to Yandex.Disk
```

## Проверка работоспособности

```bash
# Запустить обработку одной статьи
./run_collector.sh --keywords "transformer" --days 1 --max-papers 1 --no-batch --no-pipeline

# Проверить в БД
psql -U skynet -d arxiv_raw_data -c "
SELECT 
    COUNT(*) as total,
    COUNT(yandex_disk_url) as with_url,
    COUNT(CASE WHEN upload_status = 'completed' THEN 1 END) as completed
FROM raw_images
WHERE created_at > NOW() - INTERVAL '1 hour';"
```

## Важные файлы

- `/config.py` - конфигурация (YANDEX_DISK_ENABLED, YANDEX_DISK_FOLDER)
- `/image_manager.py` - класс ImageStorage с инициализацией YandexDiskStorage
- `/yandex_disk_storage.py` - класс для работы с Яндекс.Диск API
- `/main.py` - вызов process_image() с arxiv_id для правильной структуры папок

## Структура на Яндекс.Диск

```
/Приложения/arxiv/
└── by_paper/
    └── {arxiv_id}/
        └── {image_hash}.png
```

Пример: `/Приложения/arxiv/by_paper/2508.21060/479f6715a2f388ad...png`