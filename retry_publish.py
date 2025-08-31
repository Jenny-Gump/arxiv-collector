#!/usr/bin/env python3
"""
🔄 Повторная публикация файлов на Яндекс.Диск
Находит файлы со статусом 'pending' и пытается опубликовать их снова
"""

import os
import sys
import psycopg2
from psycopg2.extras import RealDictCursor
from pathlib import Path
from dotenv import load_dotenv
from datetime import datetime
import time
import argparse

# Добавляем корневую директорию в path
sys.path.insert(0, str(Path(__file__).parent))

from yandex_disk_storage import YandexDiskStorage
import logging

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Загружаем переменные окружения
load_dotenv()

# Цвета для вывода
RED = '\033[91m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
BLUE = '\033[94m'
RESET = '\033[0m'
BOLD = '\033[1m'

def get_pending_images(conn, limit=None):
    """Получить изображения без публичных ссылок"""
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            query = """
                SELECT 
                    i.id,
                    i.paper_id,
                    i.image_hash,
                    i.yandex_disk_path,
                    i.upload_status,
                    p.arxiv_id
                FROM raw_images i
                JOIN raw_papers p ON i.paper_id = p.id
                WHERE i.upload_status = 'pending' 
                    AND i.yandex_disk_path IS NOT NULL
                    AND (i.yandex_disk_url IS NULL OR i.yandex_disk_url = '')
                ORDER BY i.created_at DESC
            """
            
            if limit:
                query += f" LIMIT {limit}"
            
            cur.execute(query)
            return cur.fetchall()
            
    except Exception as e:
        logger.error(f"Failed to get pending images: {e}")
        return []

def update_image_url(conn, image_id, public_url):
    """Обновить публичную ссылку в БД"""
    try:
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE raw_images 
                SET yandex_disk_url = %s,
                    upload_status = 'completed'
                WHERE id = %s
            """, (public_url, image_id))
            conn.commit()
            return True
    except Exception as e:
        logger.error(f"Failed to update image URL: {e}")
        conn.rollback()
        return False

def retry_publish_images(limit=None, delay_between=0.5):
    """
    Основная функция повторной публикации
    
    Args:
        limit: Максимальное количество изображений для обработки
        delay_between: Задержка между запросами (секунды)
    """
    print(f"\n{BOLD}🔄 ПОВТОРНАЯ ПУБЛИКАЦИЯ ФАЙЛОВ НА ЯНДЕКС.ДИСК{RESET}")
    print(f"{BOLD}{'='*60}{RESET}\n")
    
    # Подключение к БД
    try:
        conn = psycopg2.connect(
            host=os.getenv('POSTGRES_HOST', 'localhost'),
            port=os.getenv('POSTGRES_PORT', 5432),
            database=os.getenv('POSTGRES_DATABASE', 'arxiv_raw_data'),
            user=os.getenv('POSTGRES_USER', 'skynet'),
            password=os.getenv('POSTGRES_PASSWORD', '')
        )
    except Exception as e:
        print(f"{RED}❌ Не удалось подключиться к БД: {e}{RESET}")
        return
    
    # Инициализация Yandex.Disk
    token = os.getenv('YANDEX_DISK_TOKEN')
    if not token:
        print(f"{RED}❌ YANDEX_DISK_TOKEN не настроен{RESET}")
        conn.close()
        return
    
    try:
        yandex = YandexDiskStorage(token, base_folder="/Приложения/arxiv")
    except Exception as e:
        print(f"{RED}❌ Не удалось инициализировать Yandex.Disk: {e}{RESET}")
        conn.close()
        return
    
    # Получаем изображения для публикации
    pending_images = get_pending_images(conn, limit)
    
    if not pending_images:
        print(f"{GREEN}✅ Нет изображений для повторной публикации{RESET}")
        conn.close()
        return
    
    print(f"{BLUE}📊 Найдено изображений для публикации: {len(pending_images)}{RESET}\n")
    
    # Счётчики
    success_count = 0
    fail_count = 0
    skip_count = 0
    
    # Обрабатываем каждое изображение
    for idx, img in enumerate(pending_images, 1):
        arxiv_id = img['arxiv_id']
        image_hash = img['image_hash']
        yandex_path = img['yandex_disk_path']
        
        print(f"[{idx}/{len(pending_images)}] ArXiv {arxiv_id} - {image_hash[:8]}...")
        
        # Проверяем существование файла на Яндекс.Диск
        if not yandex.check_exists(yandex_path):
            print(f"  {YELLOW}⚠️ Файл не найден на Яндекс.Диск, пропускаем{RESET}")
            skip_count += 1
            continue
        
        # Пытаемся опубликовать
        public_url = yandex.make_public(yandex_path, max_retries=3)
        
        if public_url:
            # Обновляем БД
            if update_image_url(conn, img['id'], public_url):
                print(f"  {GREEN}✅ Опубликовано: {public_url}{RESET}")
                success_count += 1
            else:
                print(f"  {YELLOW}⚠️ Опубликовано, но не удалось обновить БД{RESET}")
                fail_count += 1
        else:
            print(f"  {RED}❌ Не удалось опубликовать{RESET}")
            fail_count += 1
        
        # Задержка между запросами
        if idx < len(pending_images):
            time.sleep(delay_between)
    
    # Итоговый отчёт
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}📊 ИТОГОВЫЙ ОТЧЁТ{RESET}")
    print(f"{BOLD}{'='*60}{RESET}\n")
    
    print(f"  ✅ Успешно опубликовано: {GREEN}{success_count}{RESET}")
    print(f"  ❌ Не удалось опубликовать: {RED}{fail_count}{RESET}")
    print(f"  ⚠️ Пропущено (файл не найден): {YELLOW}{skip_count}{RESET}")
    print(f"  📊 Всего обработано: {success_count + fail_count + skip_count}")
    
    success_rate = (success_count / len(pending_images) * 100) if pending_images else 0
    print(f"\n  📈 Успешность: {GREEN if success_rate >= 80 else YELLOW}{success_rate:.1f}%{RESET}")
    
    conn.close()

def main():
    """Основная функция с обработкой аргументов"""
    parser = argparse.ArgumentParser(
        description='Повторная публикация файлов на Яндекс.Диск'
    )
    parser.add_argument(
        '--limit', 
        type=int, 
        help='Максимальное количество файлов для обработки'
    )
    parser.add_argument(
        '--delay', 
        type=float, 
        default=0.5,
        help='Задержка между запросами в секундах (по умолчанию: 0.5)'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Проверить без реальной публикации'
    )
    
    args = parser.parse_args()
    
    if args.dry_run:
        print(f"{YELLOW}🔍 РЕЖИМ ПРОВЕРКИ (без реальной публикации){RESET}")
        # Только показываем что будет сделано
        try:
            conn = psycopg2.connect(
                host=os.getenv('POSTGRES_HOST', 'localhost'),
                port=os.getenv('POSTGRES_PORT', 5432),
                database=os.getenv('POSTGRES_DATABASE', 'arxiv_raw_data'),
                user=os.getenv('POSTGRES_USER', 'skynet'),
                password=os.getenv('POSTGRES_PASSWORD', '')
            )
            pending_images = get_pending_images(conn, args.limit)
            print(f"\n{BLUE}Будет обработано изображений: {len(pending_images)}{RESET}")
            
            if pending_images and len(pending_images) <= 10:
                print("\nСписок файлов:")
                for img in pending_images:
                    print(f"  • {img['arxiv_id']}: {img['image_hash'][:16]}...")
            
            conn.close()
        except Exception as e:
            print(f"{RED}❌ Ошибка: {e}{RESET}")
    else:
        retry_publish_images(limit=args.limit, delay_between=args.delay)

if __name__ == "__main__":
    main()