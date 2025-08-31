#!/usr/bin/env python3
"""
Загрузка всех изображений на Яндекс.Диск
"""

import os
import sys
import psycopg2
from psycopg2.extras import RealDictCursor
from yandex_disk_storage import YandexDiskStorage
from dotenv import load_dotenv
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

def main():
    # Подключение к БД
    conn = psycopg2.connect(
        host='localhost',
        port=5432,
        database='arxiv_raw_data',
        user='skynet'
    )
    
    # Инициализация Yandex.Disk
    token = os.getenv('YANDEX_DISK_TOKEN')
    if not token:
        print("❌ Токен YANDEX_DISK_TOKEN не найден в .env")
        sys.exit(1)
    
    storage = YandexDiskStorage(access_token=token, base_folder="/Приложения/arxiv")
    
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        # Получаем изображения без yandex_disk_url
        cur.execute("""
            SELECT 
                i.id,
                i.image_hash,
                i.image_data,
                i.yandex_disk_path,
                i.upload_status,
                p.arxiv_id
            FROM raw_images i
            JOIN raw_papers p ON i.paper_id = p.id
            WHERE (i.upload_status != 'completed' OR i.upload_status IS NULL)
                AND i.image_data IS NOT NULL
            LIMIT 10
        """)
        
        images = cur.fetchall()
        print(f"📊 Найдено {len(images)} изображений для загрузки")
        
        for img in images:
            try:
                arxiv_id = img['arxiv_id']
                image_hash = img['image_hash'][:16]
                
                # Путь на Яндекс.Диск
                remote_path = f"by_paper/{arxiv_id}/{image_hash}.jpg"
                
                print(f"📤 Загружаю {arxiv_id}/{image_hash}.jpg...")
                
                # Загружаем изображение
                result = storage.upload_image_data(
                    image_data=img['image_data'],
                    remote_name=f"{image_hash}.jpg",
                    arxiv_id=arxiv_id,
                    category="by_paper",
                    make_public=True
                )
                public_url = result.get('public_url') if result else None
                
                if public_url:
                    # Обновляем статус в БД
                    cur.execute("""
                        UPDATE raw_images 
                        SET upload_status = 'completed',
                            yandex_disk_url = %s,
                            yandex_disk_path = %s,
                            upload_date = NOW()
                        WHERE id = %s
                    """, (public_url, f"/Приложения/arxiv/{remote_path}", img['id']))
                    conn.commit()
                    print(f"  ✅ Загружено: {public_url[:50]}...")
                else:
                    print(f"  ❌ Не удалось загрузить")
                    
            except Exception as e:
                print(f"  ❌ Ошибка: {str(e)}")
                continue
    
    conn.close()
    print("✅ Загрузка завершена")

if __name__ == "__main__":
    main()