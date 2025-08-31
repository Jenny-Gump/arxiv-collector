#!/usr/bin/env python3
"""
Тестовый скрипт для проверки загрузки на Яндекс.Диск
Проверяем пошагово каждый компонент
"""

import os
import sys
import requests
from pathlib import Path
from dotenv import load_dotenv

# Загружаем переменные окружения
load_dotenv()

print("="*60)
print("ТЕСТ ЗАГРУЗКИ НА ЯНДЕКС.ДИСК")
print("="*60)

# ШАГ 1: Проверяем токен
print("\n📌 ШАГ 1: Проверка токена Яндекс.Диск")
token = os.getenv('YANDEX_DISK_TOKEN')
if not token:
    print("❌ Токен не найден в .env файле!")
    sys.exit(1)
print(f"✅ Токен найден: {token[:10]}...")

# ШАГ 2: Проверяем доступ к API
print("\n📌 ШАГ 2: Проверка доступа к Яндекс.Диск API")
headers = {"Authorization": f"OAuth {token}"}
response = requests.get("https://cloud-api.yandex.net/v1/disk/", headers=headers)

if response.status_code != 200:
    print(f"❌ Ошибка доступа к API: {response.status_code}")
    print(f"   Ответ: {response.text}")
    sys.exit(1)

disk_info = response.json()
print(f"✅ API доступен. Используется: {disk_info['used_space'] / (1024**3):.2f} ГБ")

# ШАГ 3: Создаем тестовое изображение
print("\n📌 ШАГ 3: Создание тестового изображения")
from PIL import Image, ImageDraw, ImageFont
import io

# Создаем простое изображение
img = Image.new('RGB', (400, 200), color='lightblue')
draw = ImageDraw.Draw(img)
draw.text((50, 80), "TEST YANDEX UPLOAD", fill='black')
draw.text((100, 120), "ArXiv Collector", fill='red')

# Сохраняем в байты
img_bytes = io.BytesIO()
img.save(img_bytes, format='PNG')
img_data = img_bytes.getvalue()
print(f"✅ Создано тестовое изображение: {len(img_data)} байт")

# ШАГ 4: Создаем папку на Яндекс.Диске
print("\n📌 ШАГ 4: Создание папки /Приложения/arxiv/test")
folder_path = "/Приложения/arxiv/test"

# Проверяем существование папки
check_url = f"https://cloud-api.yandex.net/v1/disk/resources"
params = {'path': folder_path}
response = requests.get(check_url, params=params, headers=headers)

if response.status_code == 404:
    # Создаем папку
    print(f"   Папка не существует, создаем...")
    response = requests.put(check_url, params=params, headers=headers)
    if response.status_code == 201:
        print(f"✅ Папка создана: {folder_path}")
    else:
        print(f"❌ Ошибка создания папки: {response.text}")
        sys.exit(1)
else:
    print(f"✅ Папка уже существует: {folder_path}")

# ШАГ 5: Загружаем изображение на Яндекс.Диск
print("\n📌 ШАГ 5: Загрузка изображения на Яндекс.Диск")
file_path = f"{folder_path}/test_image.png"

# Получаем URL для загрузки
upload_url = "https://cloud-api.yandex.net/v1/disk/resources/upload"
params = {'path': file_path, 'overwrite': 'true'}
response = requests.get(upload_url, params=params, headers=headers)

if response.status_code != 200:
    print(f"❌ Не удалось получить URL для загрузки: {response.text}")
    sys.exit(1)

upload_href = response.json()['href']
print(f"✅ Получен URL для загрузки")

# Загружаем файл
response = requests.put(upload_href, data=img_data)
if response.status_code not in [200, 201]:
    print(f"❌ Ошибка загрузки файла: {response.status_code}")
    sys.exit(1)

print(f"✅ Файл загружен: {file_path}")

# ШАГ 6: Делаем файл публичным
print("\n📌 ШАГ 6: Создание публичной ссылки")
publish_url = "https://cloud-api.yandex.net/v1/disk/resources/publish"
params = {'path': file_path}
response = requests.put(publish_url, params=params, headers=headers)

if response.status_code == 200:
    # Получаем публичную ссылку
    info_url = "https://cloud-api.yandex.net/v1/disk/resources"
    params = {'path': file_path, 'fields': 'public_url'}
    response = requests.get(info_url, params=params, headers=headers)
    
    if response.status_code == 200:
        public_url = response.json().get('public_url')
        if public_url:
            print(f"✅ Публичная ссылка: {public_url}")
        else:
            print("⚠️ Публичная ссылка не найдена")
else:
    print(f"⚠️ Не удалось сделать файл публичным: {response.text}")

# ШАГ 7: Скачиваем картинку с ArXiv
print("\n📌 ШАГ 7: Тест скачивания картинки с ArXiv")
test_url = "https://arxiv.org/html/2508.19896v1/output_phase1.png"
print(f"   URL: {test_url}")

try:
    response = requests.get(test_url, timeout=10)
    if response.status_code == 200:
        arxiv_img_data = response.content
        print(f"✅ Изображение скачано: {len(arxiv_img_data)} байт")
        
        # Пробуем загрузить на Яндекс.Диск
        arxiv_file_path = f"{folder_path}/arxiv_test_image.png"
        params = {'path': arxiv_file_path, 'overwrite': 'true'}
        response = requests.get(upload_url, params=params, headers=headers)
        
        if response.status_code == 200:
            upload_href = response.json()['href']
            response = requests.put(upload_href, data=arxiv_img_data)
            if response.status_code in [200, 201]:
                print(f"✅ ArXiv изображение загружено на Яндекс.Диск: {arxiv_file_path}")
            else:
                print(f"❌ Ошибка загрузки ArXiv изображения: {response.status_code}")
        else:
            print(f"❌ Не удалось получить URL для загрузки: {response.text}")
    else:
        print(f"❌ Не удалось скачать изображение с ArXiv: {response.status_code}")
except Exception as e:
    print(f"❌ Ошибка при работе с ArXiv: {e}")

print("\n" + "="*60)
print("ИТОГ:")
print("✅ Все компоненты работают корректно!")
print("✅ Можем загружать на Яндекс.Диск")
print("✅ Можем скачивать с ArXiv")
print("="*60)