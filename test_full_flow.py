#!/usr/bin/env python3
"""
ПОЛНЫЙ ТЕСТ ФЛОУ ИЗОБРАЖЕНИЙ
1. Создаем тестовое изображение
2. Сохраняем через ImageManager
3. Проверяем что загрузилось на Яндекс
4. Проверяем что записалось в БД
"""

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import logging
logging.basicConfig(level=logging.INFO)

from image_manager import ImageManager
from postgres_manager import PostgresManager
import hashlib

print("=" * 60)
print("ТЕСТ ПОЛНОГО ФЛОУ ИЗОБРАЖЕНИЙ")
print("=" * 60)

# 1. Создаем тестовые данные
test_image_data = b"TEST IMAGE DATA FOR FLOW TEST"
test_hash = hashlib.sha256(test_image_data).hexdigest()
test_arxiv_id = "test.flow.123"
test_paper_id = "test-paper-id-123"

print(f"\n1️⃣ Тестовые данные:")
print(f"   Hash: {test_hash[:16]}...")
print(f"   ArXiv ID: {test_arxiv_id}")

# 2. Создаем ImageManager
manager = ImageManager()
postgres = PostgresManager()

# 3. Обрабатываем изображение
print(f"\n2️⃣ Обрабатываем через ImageManager...")
image_info = {
    'caption': 'Test Flow Image',
    'type': 'figure',
    'context': 'Test context',
    'data': test_image_data  # Правильное поле
}

# Вызываем process_image
result_hash = manager.process_image(
    image_info=image_info,
    paper_id=test_paper_id,
    arxiv_id=test_arxiv_id
)

if result_hash:
    print(f"   ✅ Обработано, hash: {result_hash[:16]}...")
else:
    print(f"   ❌ Ошибка обработки")
    sys.exit(1)

# 4. Проверяем что сохранилось в image_info
print(f"\n3️⃣ Проверяем image_info:")
print(f"   yandex_disk_url: {image_info.get('yandex_disk_url', 'НЕТ')}")
print(f"   yandex_disk_path: {image_info.get('yandex_disk_path', 'НЕТ')}")

# 5. Проверяем БД
print(f"\n4️⃣ Проверяем БД:")
with postgres.get_connection() as conn:
    with conn.cursor() as cur:
        cur.execute("""
            SELECT 
                image_hash,
                yandex_disk_url,
                yandex_disk_path,
                yandex_full_path,
                upload_status
            FROM raw_images
            WHERE image_hash = %s
        """, (test_hash,))
        
        row = cur.fetchone()
        if row:
            hash, url, path, full_path, status = row
            print(f"   ✅ Найдено в БД")
            print(f"   yandex_disk_url: {url}")
            print(f"   yandex_disk_path: {path}")
            print(f"   yandex_full_path: {full_path}")
            print(f"   upload_status: {status}")
        else:
            print(f"   ❌ НЕ найдено в БД")

# 6. Проверяем Яндекс.Диск
print(f"\n5️⃣ Проверяем Яндекс.Диск:")
if manager.storage.yandex_storage:
    expected_path = f"/Приложения/arxiv/by_paper/{test_arxiv_id}/{test_hash}.png"
    exists = manager.storage.yandex_storage.check_exists(expected_path)
    if exists:
        print(f"   ✅ Файл существует: {expected_path}")
    else:
        print(f"   ❌ Файл НЕ найден: {expected_path}")
else:
    print(f"   ❌ Yandex storage не инициализирован")

print("=" * 60)