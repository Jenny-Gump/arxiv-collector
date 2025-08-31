#!/usr/bin/env python3
"""
Тест с новым изображением для проверки полного pipeline
"""

import sys
sys.path.insert(0, '/Users/skynet/Desktop/AI DEV/arxiv-collector')

from image_manager import ImageManager
import requests

print("="*60)
print("ТЕСТ С НОВЫМ ИЗОБРАЖЕНИЕМ")
print("="*60)

# Инициализация
print("\n📌 Инициализация ImageManager")
image_manager = ImageManager()
print("✅ ImageManager готов")

# Новое изображение с ArXiv
test_url = "https://raw.githubusercontent.com/pytorch/pytorch/main/docs/source/_static/img/pytorch-logo-dark.png"
print(f"\n📌 Обработка нового изображения")
print(f"   URL: {test_url}")

# Обрабатываем изображение
image_info = {
    'url': test_url,
    'caption': 'Result visualization from ArXiv paper',
    'type': 'figure'
}

result = image_manager.process_image(
    image_info=image_info,
    paper_id='test_2508_19896_new',
    arxiv_id='2508.19896'
)

if result:
    print(f"✅ Изображение обработано. Hash: {result}")
    
    if 'yandex_disk_url' in image_info:
        print(f"✅ Яндекс.Диск URL: {image_info['yandex_disk_url']}")
        print(f"✅ Яндекс.Диск путь: {image_info.get('yandex_disk_path', 'N/A')}")
    else:
        print("❌ Яндекс.Диск URL не найден в image_info")
        
    if 'stored_path' in image_info:
        print(f"✅ Локальный путь: {image_info['stored_path']}")
    else:
        print("❌ Локальный путь не найден")
else:
    print("❌ Не удалось обработать изображение")

print("\n" + "="*60)
print("ТЕСТ ЗАВЕРШЕН")
print("="*60)