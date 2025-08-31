#!/usr/bin/env python3
"""
Скрипт для загрузки всех изображений со статусом pending на Яндекс.Диск
"""

import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv
import psycopg2
from psycopg2.extras import RealDictCursor
from yandex_disk_storage import YandexDiskStorage
import logging

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Загружаем переменные окружения
load_dotenv()

def get_pending_images():
    """Получаем все изображения со статусом pending или без статуса uploaded"""
    conn = psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=os.getenv('POSTGRES_PORT', 5432),
        database=os.getenv('POSTGRES_DATABASE', 'arxiv_raw_data'),
        user=os.getenv('POSTGRES_USER', 'skynet'),
        password=os.getenv('POSTGRES_PASSWORD', '')
    )
    
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT 
                    i.id,
                    i.paper_id,
                    i.image_url,
                    i.image_data,
                    i.image_hash,
                    i.yandex_disk_path,
                    i.upload_status,
                    p.arxiv_id
                FROM raw_images i
                JOIN raw_papers p ON i.paper_id = p.id
                WHERE i.upload_status IS NULL 
                   OR i.upload_status != 'uploaded'
                ORDER BY i.id
            """)
            return cur.fetchall()
    finally:
        conn.close()

def update_image_status(image_id, yandex_url, status='uploaded'):
    """Обновляем статус загрузки изображения"""
    conn = psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=os.getenv('POSTGRES_PORT', 5432),
        database=os.getenv('POSTGRES_DATABASE', 'arxiv_raw_data'),
        user=os.getenv('POSTGRES_USER', 'skynet'),
        password=os.getenv('POSTGRES_PASSWORD', '')
    )
    
    try:
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE raw_images 
                SET upload_status = %s,
                    yandex_disk_url = %s,
                    upload_date = NOW()
                WHERE id = %s
            """, (status, yandex_url, image_id))
            conn.commit()
    finally:
        conn.close()

def main():
    """Основная функция загрузки"""
    print("="*60)
    print("ЗАГРУЗКА ИЗОБРАЖЕНИЙ НА ЯНДЕКС.ДИСК")
    print("="*60)
    
    # Получаем изображения для загрузки
    images = get_pending_images()
    print(f"\n📊 Найдено изображений для загрузки: {len(images)}")
    
    if not images:
        print("✅ Все изображения уже загружены!")
        return
    
    # Инициализируем хранилище
    storage = YandexDiskStorage()
    
    # Счетчики
    uploaded = 0
    failed = 0
    skipped = 0
    
    # Обрабатываем каждое изображение
    for i, img in enumerate(images, 1):
        print(f"\n[{i}/{len(images)}] Обработка изображения ID={img['id']}")
        print(f"  ArXiv ID: {img['arxiv_id']}")
        print(f"  Hash: {img['image_hash'][:16]}...")
        
        # Проверяем, есть ли данные изображения
        if not img['image_data']:
            print(f"  ⚠️ Нет данных изображения, пропускаем")
            skipped += 1
            continue
        
        try:
            # Загружаем на Яндекс.Диск
            yandex_path = img['yandex_disk_path']
            if not yandex_path:
                # Генерируем путь если его нет
                yandex_path = f"/Приложения/arxiv/by_paper/{img['arxiv_id']}/{img['image_hash'][:16]}.jpg"
            
            print(f"  📤 Загрузка на путь: {yandex_path}")
            
            # Загружаем изображение
            public_url = storage.upload_image(
                image_data=img['image_data'],
                file_path=yandex_path,
                make_public=True
            )
            
            if public_url:
                print(f"  ✅ Загружено! URL: {public_url[:50]}...")
                update_image_status(img['id'], public_url, 'uploaded')
                uploaded += 1
            else:
                print(f"  ❌ Ошибка загрузки")
                failed += 1
                
        except Exception as e:
            print(f"  ❌ Ошибка: {str(e)}")
            failed += 1
        
        # Небольшая пауза чтобы не перегружать API
        if i % 10 == 0:
            print(f"\n⏸️ Пауза 2 секунды...")
            time.sleep(2)
    
    # Итоговая статистика
    print("\n" + "="*60)
    print("РЕЗУЛЬТАТЫ ЗАГРУЗКИ:")
    print(f"  ✅ Успешно загружено: {uploaded}")
    print(f"  ❌ Ошибок: {failed}")
    print(f"  ⚠️ Пропущено: {skipped}")
    print(f"  📊 Всего обработано: {len(images)}")
    print("="*60)

if __name__ == "__main__":
    main()