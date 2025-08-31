#!/usr/bin/env python3
"""
🔧 Исправление image_positions в существующих векторах Qdrant
Заменяет числовые позиции на полные объекты с метаданными изображений
"""

import os
import sys
import psycopg2
from psycopg2.extras import RealDictCursor
from qdrant_client import QdrantClient
from dotenv import load_dotenv
import logging
from tqdm import tqdm
import time

# Загружаем переменные окружения
load_dotenv()

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Цвета для вывода
RED = '\033[91m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
BLUE = '\033[94m'
RESET = '\033[0m'
BOLD = '\033[1m'


def get_postgres_connection():
    """Подключение к PostgreSQL"""
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=os.getenv('POSTGRES_PORT', 5432),
        database=os.getenv('POSTGRES_DATABASE', 'arxiv_raw_data'),
        user=os.getenv('POSTGRES_USER', 'skynet'),
        password=os.getenv('POSTGRES_PASSWORD', '')
    )


def get_qdrant_client():
    """Подключение к Qdrant"""
    return QdrantClient(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY')
    )


def get_images_for_chunk(conn, chunk_id):
    """Получить все изображения для чанка из PostgreSQL"""
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("""
            SELECT 
                image_hash,
                caption,
                alt_text,
                position_in_doc,
                text_position,
                yandex_disk_url,
                yandex_disk_path,
                image_type
            FROM raw_images
            WHERE chunk_id = %s
            ORDER BY COALESCE(text_position, position_in_doc, 0)
        """, (chunk_id,))
        return cur.fetchall()


def fix_image_positions(dry_run=False):
    """
    Основная функция исправления image_positions
    
    Args:
        dry_run: Если True, только показывает что будет сделано
    """
    print(f"\n{BOLD}🔧 ИСПРАВЛЕНИЕ IMAGE_POSITIONS В QDRANT{RESET}")
    print(f"{BOLD}{'='*60}{RESET}\n")
    
    if dry_run:
        print(f"{YELLOW}🔍 РЕЖИМ ПРОВЕРКИ (без изменений){RESET}\n")
    
    # Подключения
    try:
        conn = get_postgres_connection()
        client = get_qdrant_client()
    except Exception as e:
        print(f"{RED}❌ Ошибка подключения: {e}{RESET}")
        return
    
    collection_name = 'arxiv_bge_m3'
    
    # Получаем все векторы
    print(f"{BLUE}📊 Получение векторов из Qdrant...{RESET}")
    
    try:
        # Получаем все точки пакетами
        all_points = []
        offset = None
        batch_size = 100
        
        while True:
            batch, next_offset = client.scroll(
                collection_name=collection_name,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
            
            all_points.extend(batch)
            
            if next_offset is None:
                break
            offset = next_offset
        
        print(f"✅ Получено {len(all_points)} векторов\n")
        
    except Exception as e:
        print(f"{RED}❌ Ошибка получения векторов: {e}{RESET}")
        conn.close()
        return
    
    # Анализируем и исправляем
    vectors_to_fix = []
    vectors_with_correct_format = 0
    vectors_with_no_images = 0
    vectors_with_numeric_positions = 0
    
    print(f"{BLUE}📋 Анализ векторов...{RESET}")
    
    for point in tqdm(all_points, desc="Анализ"):
        payload = point.payload
        image_positions = payload.get('image_positions', [])
        
        if not image_positions:
            vectors_with_no_images += 1
            continue
        
        # Проверяем формат
        if isinstance(image_positions[0], (int, float)):
            # Старый формат - только числа
            vectors_with_numeric_positions += 1
            
            # Получаем chunk_id из payload
            chunk_id = payload.get('postgres_chunk_id')
            if not chunk_id:
                logger.warning(f"Point {point.id} has no postgres_chunk_id")
                continue
            
            vectors_to_fix.append({
                'point_id': point.id,
                'chunk_id': chunk_id,
                'old_positions': image_positions,
                'payload': payload
            })
        else:
            # Правильный формат - объекты
            vectors_with_correct_format += 1
    
    # Статистика
    print(f"\n{BOLD}📊 РЕЗУЛЬТАТЫ АНАЛИЗА:{RESET}")
    print(f"  ✅ Корректный формат: {GREEN}{vectors_with_correct_format}{RESET}")
    print(f"  ❌ Числовой формат: {RED}{vectors_with_numeric_positions}{RESET}")
    print(f"  ⚪ Без изображений: {vectors_with_no_images}")
    print(f"  📝 Требуют исправления: {YELLOW}{len(vectors_to_fix)}{RESET}\n")
    
    if not vectors_to_fix:
        print(f"{GREEN}✅ Нет векторов требующих исправления!{RESET}")
        conn.close()
        return
    
    if dry_run:
        # Показываем примеры
        print(f"{YELLOW}Примеры векторов для исправления:{RESET}")
        for vec in vectors_to_fix[:3]:
            print(f"\n  Point ID: {vec['point_id']}")
            print(f"  Chunk ID: {vec['chunk_id']}")
            print(f"  Старые позиции: {vec['old_positions']}")
        
        conn.close()
        return
    
    # Исправляем векторы
    print(f"{BLUE}🔧 Исправление векторов...{RESET}")
    
    fixed_count = 0
    failed_count = 0
    
    for vec in tqdm(vectors_to_fix, desc="Исправление"):
        try:
            # Получаем изображения из PostgreSQL
            images = get_images_for_chunk(conn, vec['chunk_id'])
            
            if not images:
                logger.warning(f"No images found for chunk {vec['chunk_id']}")
                failed_count += 1
                continue
            
            # Создаем новые image_positions
            new_positions = []
            for img in images:
                position = img['text_position'] or img['position_in_doc'] or 0
                if position > 0:
                    new_positions.append({
                        'hash': img['image_hash'],
                        'position': position,
                        'caption': img['caption'] or '',
                        'url': img['yandex_disk_url'] or '',
                        'type': img['image_type'] or 'other'
                    })
            
            if not new_positions:
                logger.warning(f"No valid positions for chunk {vec['chunk_id']}")
                failed_count += 1
                continue
            
            # Обновляем payload
            updated_payload = vec['payload'].copy()
            updated_payload['image_positions'] = new_positions
            
            # Обновляем точку в Qdrant
            client.set_payload(
                collection_name=collection_name,
                payload=updated_payload,
                points=[vec['point_id']]
            )
            
            fixed_count += 1
            
            # Небольшая задержка чтобы не перегружать API
            if fixed_count % 10 == 0:
                time.sleep(0.1)
            
        except Exception as e:
            logger.error(f"Failed to fix point {vec['point_id']}: {e}")
            failed_count += 1
    
    # Итоговый отчет
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}📊 ИТОГОВЫЙ ОТЧЕТ{RESET}")
    print(f"{BOLD}{'='*60}{RESET}\n")
    
    print(f"  ✅ Успешно исправлено: {GREEN}{fixed_count}{RESET}")
    print(f"  ❌ Не удалось исправить: {RED}{failed_count}{RESET}")
    
    success_rate = (fixed_count / len(vectors_to_fix) * 100) if vectors_to_fix else 0
    color = GREEN if success_rate >= 90 else YELLOW if success_rate >= 70 else RED
    print(f"  📈 Успешность: {color}{success_rate:.1f}%{RESET}\n")
    
    conn.close()
    
    # Проверка результата
    if fixed_count > 0:
        print(f"{BLUE}🔍 Проверка результатов...{RESET}")
        verify_fixes(client, collection_name, limit=5)


def verify_fixes(client, collection_name, limit=5):
    """Проверка что исправления применились"""
    # Получаем несколько исправленных векторов
    sample, _ = client.scroll(
        collection_name=collection_name,
        limit=limit,
        with_payload=True,
        with_vectors=False
    )
    
    print(f"\n{CYAN}Примеры исправленных векторов:{RESET}")
    
    for point in sample:
        image_positions = point.payload.get('image_positions', [])
        if image_positions and isinstance(image_positions[0], dict):
            print(f"\n  ✅ Point {point.id}:")
            print(f"     Изображений: {len(image_positions)}")
            if image_positions:
                first = image_positions[0]
                print(f"     Пример: hash={first.get('hash', 'N/A')[:16]}...")
                print(f"            caption={first.get('caption', 'N/A')[:50]}")
                print(f"            url={first.get('url', 'N/A')[:50]}")


def main():
    """Основная функция"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Исправление image_positions в векторах Qdrant'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Проверить без внесения изменений'
    )
    
    args = parser.parse_args()
    
    try:
        fix_image_positions(dry_run=args.dry_run)
    except KeyboardInterrupt:
        print(f"\n{YELLOW}⚠️ Прервано пользователем{RESET}")
        sys.exit(1)
    except Exception as e:
        print(f"\n{RED}❌ Критическая ошибка: {e}{RESET}")
        sys.exit(1)


if __name__ == "__main__":
    main()