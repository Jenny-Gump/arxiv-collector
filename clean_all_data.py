#!/usr/bin/env python3
"""
🧹 Полная очистка тестовых данных из всех систем
Очищает: PostgreSQL, Qdrant, Yandex.Disk, локальные изображения
НЕ удаляет: таблицы, коллекции, структуру
"""

import os
import sys
import psycopg2
from pathlib import Path
from dotenv import load_dotenv
import requests
from qdrant_client import QdrantClient
import shutil
from datetime import datetime
import time

# Загружаем переменные окружения
load_dotenv()

# Цвета для вывода
RED = '\033[91m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
BLUE = '\033[94m'
RESET = '\033[0m'
BOLD = '\033[1m'

def print_header():
    """Выводит заголовок скрипта"""
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}🧹 ПОЛНАЯ ОЧИСТКА ТЕСТОВЫХ ДАННЫХ ArXiv Collector{RESET}")
    print(f"{BOLD}{'='*60}{RESET}\n")
    
    print(f"{YELLOW}⚠️  ВНИМАНИЕ: Этот скрипт удалит:{RESET}")
    print(f"  • Все статьи из PostgreSQL")
    print(f"  • Все векторы из Qdrant")
    print(f"  • Все изображения с Яндекс.Диск")
    print(f"  • Все локальные изображения")
    print(f"\n{GREEN}✅ НЕ будут удалены:{RESET}")
    print(f"  • Структура таблиц PostgreSQL")
    print(f"  • Коллекции Qdrant")
    print(f"  • Папки на Яндекс.Диск\n")

def confirm_action():
    """Запрашивает подтверждение от пользователя"""
    print(f"{RED}{BOLD}Вы уверены что хотите удалить ВСЕ данные? {RESET}")
    response = input("Введите 'yes' для подтверждения: ")
    if response.lower() != 'yes':
        print(f"{YELLOW}❌ Отменено пользователем{RESET}")
        sys.exit(0)
    
    # Двойное подтверждение
    print(f"\n{RED}{BOLD}Последний шанс! Данные будут удалены БЕЗВОЗВРАТНО!{RESET}")
    response = input("Введите 'DELETE ALL' для окончательного подтверждения: ")
    if response != 'DELETE ALL':
        print(f"{YELLOW}❌ Отменено пользователем{RESET}")
        sys.exit(0)

def clean_postgresql():
    """Очищает все данные из PostgreSQL (но сохраняет структуру)"""
    print(f"\n{BLUE}📊 Очистка PostgreSQL...{RESET}")
    
    try:
        conn = psycopg2.connect(
            host=os.getenv('POSTGRES_HOST', 'localhost'),
            port=os.getenv('POSTGRES_PORT', 5432),
            database=os.getenv('POSTGRES_DATABASE', 'arxiv_raw_data'),
            user=os.getenv('POSTGRES_USER', 'skynet'),
            password=os.getenv('POSTGRES_PASSWORD', '')
        )
        cur = conn.cursor()
        
        # Получаем количество записей до удаления
        cur.execute("SELECT COUNT(*) FROM raw_papers")
        papers_count = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM raw_images")
        images_count = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM paper_chunks")
        chunks_count = cur.fetchone()[0]
        
        # Проверяем processing_status
        try:
            cur.execute("SELECT COUNT(*) FROM processing_status")
            status_count = cur.fetchone()[0]
        except:
            status_count = 0
        
        # Проверяем qdrant_sync
        try:
            cur.execute("SELECT COUNT(*) FROM qdrant_sync")
            sync_count = cur.fetchone()[0]
        except:
            sync_count = 0
        
        print(f"  Найдено для удаления:")
        print(f"    • {papers_count} статей в raw_papers")
        print(f"    • {images_count} изображений в raw_images")
        print(f"    • {chunks_count} чанков в paper_chunks")
        print(f"    • {status_count} записей в processing_status")
        print(f"    • {sync_count} записей в qdrant_sync")
        
        total_records = papers_count + images_count + chunks_count + status_count + sync_count
        
        if total_records > 0:
            # Очищаем ВСЕ таблицы
            print(f"  Удаление данных...")
            
            # Очищаем processing_status ПЕРВОЙ (нет зависимостей)
            if status_count > 0:
                cur.execute("TRUNCATE TABLE processing_status")
                print(f"    • Очищена processing_status")
            
            # Очищаем qdrant_sync
            if sync_count > 0:
                cur.execute("TRUNCATE TABLE qdrant_sync CASCADE")
                print(f"    • Очищена qdrant_sync")
            
            # Очищаем основные таблицы (CASCADE удалит связанные записи)
            if papers_count > 0 or images_count > 0 or chunks_count > 0:
                cur.execute("TRUNCATE TABLE raw_papers CASCADE")
                print(f"    • Очищены raw_papers и связанные таблицы")
            
            conn.commit()
            print(f"  {GREEN}✅ PostgreSQL полностью очищен{RESET}")
        else:
            print(f"  {YELLOW}ℹ️ PostgreSQL уже пустой{RESET}")
        
        cur.close()
        conn.close()
        return True
        
    except Exception as e:
        print(f"  {RED}❌ Ошибка при очистке PostgreSQL: {e}{RESET}")
        return False

def clean_qdrant():
    """Очищает все векторы из Qdrant (но сохраняет коллекцию)"""
    print(f"\n{BLUE}🔮 Очистка Qdrant...{RESET}")
    
    try:
        client = QdrantClient(
            url=os.getenv('QDRANT_URL'),
            api_key=os.getenv('QDRANT_API_KEY')
        )
        
        collection_name = 'arxiv_bge_m3'
        
        # Получаем информацию о коллекции
        collection_info = client.get_collection(collection_name)
        points_count = collection_info.points_count
        
        print(f"  Коллекция: {collection_name}")
        print(f"  Векторов для удаления: {points_count}")
        
        if points_count > 0:
            # Удаляем все точки из коллекции
            print(f"  Удаление векторов...")
            
            # Получаем все ID точек и удаляем их
            # Qdrant не имеет TRUNCATE, поэтому используем scroll для получения всех ID
            all_points = []
            offset = None
            
            while True:
                records, offset = client.scroll(
                    collection_name=collection_name,
                    limit=100,
                    offset=offset,
                    with_payload=False,
                    with_vectors=False
                )
                
                if records:
                    all_points.extend([p.id for p in records])
                
                if offset is None:
                    break
            
            if all_points:
                # Удаляем батчами по 100
                for i in range(0, len(all_points), 100):
                    batch = all_points[i:i+100]
                    client.delete(
                        collection_name=collection_name,
                        points_selector=batch
                    )
                    print(f"    Удалено {min(i+100, len(all_points))}/{len(all_points)} векторов...")
            
            print(f"  {GREEN}✅ Qdrant очищен{RESET}")
        else:
            print(f"  {YELLOW}ℹ️ Qdrant уже пустой{RESET}")
        
        return True
        
    except Exception as e:
        print(f"  {RED}❌ Ошибка при очистке Qdrant: {e}{RESET}")
        return False

def clean_yandex_disk():
    """Очищает изображения с Яндекс.Диск"""
    print(f"\n{BLUE}☁️ Очистка Яндекс.Диск...{RESET}")
    
    token = os.getenv('YANDEX_DISK_TOKEN')
    if not token:
        print(f"  {YELLOW}⚠️ Яндекс.Диск токен не найден, пропускаем{RESET}")
        return True
    
    try:
        headers = {"Authorization": f"OAuth {token}"}
        base_path = "/Приложения/arxiv/by_paper"
        
        # Получаем список папок
        response = requests.get(
            "https://cloud-api.yandex.net/v1/disk/resources",
            headers=headers,
            params={"path": base_path, "limit": 1000}
        )
        
        if response.status_code == 404:
            print(f"  {YELLOW}ℹ️ Папка {base_path} не существует{RESET}")
            return True
        
        if response.status_code != 200:
            print(f"  {RED}❌ Ошибка доступа к Яндекс.Диск: {response.status_code}{RESET}")
            return False
        
        data = response.json()
        items = data.get('_embedded', {}).get('items', [])
        
        print(f"  Найдено папок для удаления: {len(items)}")
        
        if items:
            deleted = 0
            for item in items:
                if item['type'] == 'dir':
                    # Удаляем папку со всем содержимым
                    delete_response = requests.delete(
                        "https://cloud-api.yandex.net/v1/disk/resources",
                        headers=headers,
                        params={"path": item['path'], "permanently": True}
                    )
                    
                    if delete_response.status_code in [202, 204]:
                        deleted += 1
                        if deleted % 10 == 0:
                            print(f"    Удалено {deleted}/{len(items)} папок...")
                    else:
                        print(f"  {YELLOW}⚠️ Не удалось удалить {item['name']}{RESET}")
                    
                    # Небольшая задержка чтобы не перегружать API
                    time.sleep(0.1)
            
            print(f"  {GREEN}✅ Яндекс.Диск очищен ({deleted} папок){RESET}")
        else:
            print(f"  {YELLOW}ℹ️ Яндекс.Диск уже пустой{RESET}")
        
        return True
        
    except Exception as e:
        print(f"  {RED}❌ Ошибка при очистке Яндекс.Диск: {e}{RESET}")
        return False

def clean_local_images():
    """Очищает локальные изображения"""
    print(f"\n{BLUE}🖼️ Очистка локальных изображений...{RESET}")
    
    images_dir = Path(__file__).parent / "images"
    
    if not images_dir.exists():
        print(f"  {YELLOW}ℹ️ Папка images не существует{RESET}")
        return True
    
    try:
        # Считаем файлы
        total_files = sum(1 for _ in images_dir.rglob("*.png"))
        total_size = sum(f.stat().st_size for f in images_dir.rglob("*.png"))
        
        print(f"  Найдено файлов: {total_files}")
        print(f"  Общий размер: {total_size / (1024*1024):.2f} MB")
        
        if total_files > 0:
            # Удаляем все поддиректории
            for subdir in images_dir.iterdir():
                if subdir.is_dir():
                    shutil.rmtree(subdir)
                    print(f"    Удалена папка: {subdir.name}")
            
            # Пересоздаем структуру папок
            subdirs = ['figures', 'tables', 'equations', 'diagrams', 'plots', 'other']
            for subdir_name in subdirs:
                (images_dir / subdir_name).mkdir(exist_ok=True)
            
            print(f"  {GREEN}✅ Локальные изображения очищены{RESET}")
        else:
            print(f"  {YELLOW}ℹ️ Локальные изображения уже очищены{RESET}")
        
        return True
        
    except Exception as e:
        print(f"  {RED}❌ Ошибка при очистке локальных изображений: {e}{RESET}")
        return False

def main():
    """Основная функция"""
    print_header()
    confirm_action()
    
    print(f"\n{BOLD}🚀 Начинаем очистку...{RESET}")
    
    # Счетчики успешных операций
    results = {
        'PostgreSQL': clean_postgresql(),
        'Qdrant': clean_qdrant(),
        'Yandex.Disk': clean_yandex_disk(),
        'Local Images': clean_local_images()
    }
    
    # Итоговый отчет
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}📊 ИТОГОВЫЙ ОТЧЕТ{RESET}")
    print(f"{BOLD}{'='*60}{RESET}\n")
    
    success_count = sum(1 for v in results.values() if v)
    total_count = len(results)
    
    for system, success in results.items():
        status = f"{GREEN}✅ Успешно{RESET}" if success else f"{RED}❌ Ошибка{RESET}"
        print(f"  {system}: {status}")
    
    print(f"\n{BOLD}Результат: {success_count}/{total_count} систем очищено{RESET}")
    
    if success_count == total_count:
        print(f"\n{GREEN}{BOLD}✅ ВСЕ ДАННЫЕ УСПЕШНО УДАЛЕНЫ!{RESET}")
        print(f"{GREEN}Можете запускать pipeline с чистыми данными.{RESET}")
    else:
        print(f"\n{YELLOW}{BOLD}⚠️ Некоторые системы не были очищены.{RESET}")
        print(f"{YELLOW}Проверьте ошибки выше и запустите скрипт снова.{RESET}")
    
    print(f"\n{BLUE}Для запуска pipeline используйте:{RESET}")
    print(f"./run_collector.sh --keywords \"your keywords\" --days 30 --max-papers 50 --no-batch --no-pipeline\n")

if __name__ == "__main__":
    main()