#!/usr/bin/env python3
"""
Тест полного pipeline обработки изображений
"""

import sys
sys.path.insert(0, '/Users/skynet/Desktop/AI DEV/arxiv-collector')

from image_manager import ImageManager
from yandex_disk_storage import YandexDiskStorage
import config
import requests

print("="*60)
print("ТЕСТ PIPELINE ОБРАБОТКИ ИЗОБРАЖЕНИЙ")
print("="*60)

# ШАГ 1: Инициализация компонентов
print("\n📌 ШАГ 1: Инициализация ImageManager")
try:
    image_manager = ImageManager()
    print("✅ ImageManager инициализирован")
    print(f"   Yandex storage: {image_manager.storage.yandex_storage is not None}")
except Exception as e:
    print(f"❌ Ошибка инициализации: {e}")
    sys.exit(1)

# ШАГ 2: Скачиваем тестовое изображение
print("\n📌 ШАГ 2: Скачивание изображения с ArXiv")
test_url = "https://arxiv.org/html/2508.19896v1/output_phase1.png"
print(f"   URL: {test_url}")

try:
    response = requests.get(test_url, timeout=10)
    if response.status_code == 200:
        img_data = response.content
        print(f"✅ Изображение скачано: {len(img_data)} байт")
    else:
        print(f"❌ Не удалось скачать: {response.status_code}")
        sys.exit(1)
except Exception as e:
    print(f"❌ Ошибка скачивания: {e}")
    sys.exit(1)

# ШАГ 3: Обрабатываем изображение через process_image
print("\n📌 ШАГ 3: Обработка изображения через process_image")

image_info = {
    'url': test_url,
    'caption': 'Test image from ArXiv',
    'type': 'figure'
}

try:
    result = image_manager.process_image(
        image_info=image_info,
        paper_id='test_2508_19896',
        arxiv_id='2508.19896'
    )
    
    if result:
        print(f"✅ Изображение обработано. Hash: {result}")
        
        # Проверяем, что данные добавлены в image_info
        if 'yandex_disk_url' in image_info:
            print(f"✅ Яндекс.Диск URL: {image_info['yandex_disk_url']}")
        else:
            print("⚠️ Яндекс.Диск URL не найден в image_info")
            
        if 'stored_path' in image_info:
            print(f"✅ Локальный путь: {image_info['stored_path']}")
        else:
            print("⚠️ Локальный путь не найден")
    else:
        print("❌ process_image вернул None")
        
except Exception as e:
    print(f"❌ Ошибка обработки: {e}")
    import traceback
    traceback.print_exc()

# ШАГ 4: Проверяем прямую загрузку через YandexDiskStorage
print("\n📌 ШАГ 4: Прямой тест YandexDiskStorage.upload_image_data")
try:
    import os
    from dotenv import load_dotenv
    load_dotenv()
    token = os.getenv('YANDEX_DISK_TOKEN')
    yandex = YandexDiskStorage(access_token=token)
    result = yandex.upload_image_data(
        image_data=img_data,
        remote_name="direct_test.png",
        category="test",
        make_public=True
    )
    
    if result:
        print(f"✅ Прямая загрузка успешна!")
        print(f"   Remote path: {result.get('remote_path')}")
        print(f"   Public URL: {result.get('public_url')}")
    else:
        print("❌ Прямая загрузка не удалась")
        
except Exception as e:
    print(f"❌ Ошибка прямой загрузки: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*60)
print("ИТОГИ ТЕСТА:")
print("="*60)