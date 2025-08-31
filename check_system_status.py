#!/usr/bin/env python3
"""
📊 Проверка состояния системы ArXiv Collector
Показывает текущие данные во всех хранилищах
"""

import os
import sys
import psycopg2
from pathlib import Path
from dotenv import load_dotenv
import requests
from qdrant_client import QdrantClient
from datetime import datetime
from tabulate import tabulate
from postgres_manager import PostgresManager
import argparse

# Загружаем переменные окружения
load_dotenv()

# Цвета для вывода
RED = '\033[91m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
BLUE = '\033[94m'
MAGENTA = '\033[95m'
CYAN = '\033[96m'
RESET = '\033[0m'
BOLD = '\033[1m'

def print_header():
    """Выводит заголовок"""
    print(f"\n{BOLD}{'='*80}{RESET}")
    print(f"{BOLD}📊 СОСТОЯНИЕ СИСТЕМЫ ArXiv Collector{RESET}")
    print(f"{BOLD}{'='*80}{RESET}")
    print(f"{CYAN}Время проверки: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}{RESET}\n")

def check_postgresql():
    """Проверяет состояние PostgreSQL"""
    print(f"\n{BLUE}{BOLD}🐘 PostgreSQL{RESET}")
    print(f"{BLUE}{'─'*60}{RESET}")
    
    try:
        conn = psycopg2.connect(
            host=os.getenv('POSTGRES_HOST', 'localhost'),
            port=os.getenv('POSTGRES_PORT', 5432),
            database=os.getenv('POSTGRES_DATABASE', 'arxiv_raw_data'),
            user=os.getenv('POSTGRES_USER', 'skynet'),
            password=os.getenv('POSTGRES_PASSWORD', '')
        )
        cur = conn.cursor()
        
        # Общая статистика
        cur.execute("SELECT COUNT(*) FROM raw_papers")
        papers_count = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM raw_images")
        images_count = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM paper_chunks")
        chunks_count = cur.fetchone()[0]
        
        print(f"📄 Статей: {GREEN}{papers_count}{RESET}")
        print(f"🖼️  Изображений: {GREEN}{images_count}{RESET}")
        print(f"📝 Чанков: {GREEN}{chunks_count}{RESET}")
        
        if papers_count > 0:
            # Детали по каждой статье
            print(f"\n{CYAN}Детали по статьям:{RESET}")
            cur.execute("""
                SELECT 
                    p.arxiv_id,
                    p.title,
                    COUNT(DISTINCT i.id) as image_count,
                    COUNT(DISTINCT c.id) as chunk_count,
                    COUNT(DISTINCT CASE WHEN i.upload_status = 'completed' THEN i.id END) as uploaded_images,
                    MAX(p.created_at) as created_at
                FROM raw_papers p
                LEFT JOIN raw_images i ON p.id = i.paper_id
                LEFT JOIN paper_chunks c ON p.id = c.paper_id
                GROUP BY p.arxiv_id, p.title
                ORDER BY created_at DESC
            """)
            
            papers_data = []
            for row in cur.fetchall():
                arxiv_id, title, img_count, chunk_count, uploaded, created_at = row
                # Обрезаем длинные заголовки
                if len(title) > 40:
                    title = title[:37] + "..."
                papers_data.append([
                    arxiv_id,
                    title,
                    f"{img_count}",
                    f"{uploaded}/{img_count}",
                    chunk_count
                ])
            
            if papers_data:
                headers = ["ArXiv ID", "Заголовок", "Изображений", "Загружено", "Чанков"]
                print(tabulate(papers_data, headers=headers, tablefmt="simple"))
        
        cur.close()
        conn.close()
        return True
        
    except Exception as e:
        print(f"{RED}❌ Ошибка подключения к PostgreSQL: {e}{RESET}")
        return False

def check_keyword_density(keywords=None, top_n=10):
    """Проверяет плотность ключевых слов в статьях"""
    print(f"\n{GREEN}{BOLD}🔍 Анализ ключевых слов{RESET}")
    print(f"{GREEN}{'─'*60}{RESET}")
    
    if not keywords:
        print(f"{YELLOW}ℹ️ Анализ ключевых слов пропущен (не указаны ключевые слова){RESET}")
        print(f"  Используйте: --keywords 'word1,word2' или --keywords-preset prompt")
        return True
    
    try:
        conn = psycopg2.connect(
            host=os.getenv('POSTGRES_HOST', 'localhost'),
            port=os.getenv('POSTGRES_PORT', 5432),
            database=os.getenv('POSTGRES_DATABASE', 'arxiv_raw_data'),
            user=os.getenv('POSTGRES_USER', 'skynet'),
            password=os.getenv('POSTGRES_PASSWORD', '')
        )
        cur = conn.cursor()
        
        # Получаем статьи с полным текстом
        cur.execute("""
            SELECT arxiv_id, title, full_text 
            FROM raw_papers 
            WHERE full_text IS NOT NULL AND LENGTH(full_text) > 1000
            ORDER BY created_at DESC
        """)
        
        papers = cur.fetchall()
        
        if not papers:
            print(f"{YELLOW}⚠️ Нет статей с полным текстом{RESET}")
            cur.close()
            conn.close()
            return True
        
        print(f"📄 Анализируем {len(papers)} статей")
        print(f"🔑 Ключевые слова: {', '.join(keywords)}")
        
        # Анализируем каждую статью
        papers_with_density = []
        total_density_sum = 0
        keyword_stats = {kw: {'count': 0, 'total_mentions': 0} for kw in keywords}
        
        for arxiv_id, title, full_text in papers:
            if not full_text:
                continue
                
            full_text_lower = full_text.lower()
            word_count = len(full_text_lower.split())
            
            # Считаем вхождения каждого ключевого слова
            keyword_counts = {}
            total_keyword_words = 0
            
            for keyword in keywords:
                keyword_lower = keyword.lower()
                
                # Для COT и других аббревиатур проверяем как отдельное слово
                if len(keyword) <= 3 and keyword.upper() == keyword:
                    count = full_text_lower.split().count(keyword_lower)
                    word_impact = count
                else:
                    # Для остальных считаем все вхождения подстроки
                    count = full_text_lower.count(keyword_lower)
                    words_in_keyword = len(keyword_lower.split())
                    word_impact = count * words_in_keyword
                
                keyword_counts[keyword] = count
                total_keyword_words += word_impact
                
                # Обновляем общую статистику
                if count > 0:
                    keyword_stats[keyword]['count'] += 1
                    keyword_stats[keyword]['total_mentions'] += count
            
            # Рассчитываем плотность
            density = (total_keyword_words / word_count * 100) if word_count > 0 else 0
            total_density_sum += density
            
            # Находим самое частое ключевое слово
            top_keyword = max(keyword_counts.items(), key=lambda x: x[1]) if keyword_counts else (None, 0)
            
            papers_with_density.append({
                'arxiv_id': arxiv_id,
                'title': title[:50] + '...' if len(title) > 50 else title,
                'word_count': word_count,
                'density': density,
                'top_keyword': top_keyword[0] if top_keyword[1] > 0 else None,
                'top_keyword_count': top_keyword[1]
            })
        
        # Сортируем по плотности
        papers_with_density.sort(key=lambda x: x['density'], reverse=True)
        
        # Выводим топ статей
        print(f"\n{CYAN}Топ-{min(top_n, len(papers_with_density))} статей по плотности ключевых слов:{RESET}")
        
        table_data = []
        for i, paper in enumerate(papers_with_density[:top_n], 1):
            top_kw = f"{paper['top_keyword']} ({paper['top_keyword_count']})" if paper['top_keyword'] else "—"
            table_data.append([
                paper['arxiv_id'],
                paper['title'],
                paper['word_count'],
                f"{paper['density']:.2f}%",
                top_kw
            ])
        
        headers = ["ArXiv ID", "Заголовок", "Слов", "Плотность", "Топ слово"]
        print(tabulate(table_data, headers=headers, tablefmt="simple"))
        
        # Общая статистика
        avg_density = total_density_sum / len(papers_with_density) if papers_with_density else 0
        
        print(f"\n{CYAN}Статистика по ключевым словам:{RESET}")
        for keyword in keywords:
            stats = keyword_stats[keyword]
            coverage = (stats['count'] / len(papers) * 100) if len(papers) > 0 else 0
            avg_mentions = stats['total_mentions'] / stats['count'] if stats['count'] > 0 else 0
            
            color = GREEN if coverage > 50 else YELLOW if coverage > 20 else RED
            print(f"  • {keyword}: {color}{coverage:.1f}%{RESET} статей " +
                  f"(в среднем {avg_mentions:.1f} раз на статью)")
        
        print(f"\n📊 Средняя плотность ключевых слов: {GREEN if avg_density > 2 else YELLOW}{avg_density:.2f}%{RESET}")
        
        # Оценка релевантности
        if avg_density >= 3:
            print(f"{GREEN}✅ Отличная релевантность коллекции{RESET}")
        elif avg_density >= 1.5:
            print(f"{YELLOW}⚠️ Хорошая релевантность коллекции{RESET}")
        else:
            print(f"{RED}❌ Низкая релевантность коллекции{RESET}")
        
        cur.close()
        conn.close()
        return True
        
    except Exception as e:
        print(f"{RED}❌ Ошибка при анализе ключевых слов: {e}{RESET}")
        return False

def check_qdrant():
    """Проверяет состояние Qdrant"""
    print(f"\n{MAGENTA}{BOLD}🔮 Qdrant Vector Database{RESET}")
    print(f"{MAGENTA}{'─'*60}{RESET}")
    
    try:
        client = QdrantClient(
            url=os.getenv('QDRANT_URL'),
            api_key=os.getenv('QDRANT_API_KEY')
        )
        
        collection_name = 'arxiv_bge_m3'
        
        # Получаем информацию о коллекции
        try:
            collection_info = client.get_collection(collection_name)
            points_count = collection_info.points_count
            vectors_config = collection_info.config.params.vectors
            
            print(f"📦 Коллекция: {GREEN}{collection_name}{RESET}")
            print(f"🔢 Векторов: {GREEN}{points_count}{RESET}")
            
            # Информация о конфигурации
            if hasattr(vectors_config, 'size'):
                print(f"📏 Размерность: {vectors_config.size}")
            
            # Статус индексации
            if hasattr(collection_info, 'status'):
                status_color = GREEN if collection_info.status == 'green' else YELLOW
                print(f"🚦 Статус: {status_color}{collection_info.status}{RESET}")
            
            # ПРОВЕРКА IMAGE_POSITIONS (согласно BENCHMARKS.md)
            print(f"\n{CYAN}Проверка image_positions в payload:{RESET}")
            
            # Получаем sample векторов для анализа
            # Если векторов мало, проверяем все, если много - берем sample
            check_limit = min(points_count, 500) if points_count > 0 else 100
            sample_points, _ = client.scroll(
                collection_name=collection_name,
                limit=check_limit,
                with_payload=True,
                with_vectors=False
            )
            
            vectors_with_images = 0
            vectors_with_correct_format = 0
            vectors_with_numeric_format = 0
            total_images_in_positions = 0
            
            for point in sample_points:
                image_positions = point.payload.get('image_positions', [])
                if image_positions:
                    vectors_with_images += 1
                    total_images_in_positions += len(image_positions)
                    
                    # Проверяем формат
                    if isinstance(image_positions[0], dict):
                        # Правильный формат - объекты с hash, position, caption, url
                        vectors_with_correct_format += 1
                    elif isinstance(image_positions[0], (int, float)):
                        # Неправильный формат - только числа
                        vectors_with_numeric_format += 1
            
            print(f"  📊 Из {len(sample_points)} проверенных векторов (sample из {points_count} total):")
            print(f"     С изображениями: {vectors_with_images}")
            print(f"     ✅ Корректный формат (объекты): {GREEN}{vectors_with_correct_format}{RESET}")
            print(f"     ❌ Некорректный формат (числа): {RED}{vectors_with_numeric_format}{RESET}")
            
            if vectors_with_images > 0:
                avg_images = total_images_in_positions / vectors_with_images
                print(f"     📷 Среднее изображений на chunk: {avg_images:.1f}")
                
            # Если векторов не слишком много, проверяем ВСЕ для точной статистики
            if points_count <= 2000 and points_count > len(sample_points):
                print(f"\n  🔍 Полная проверка всех {points_count} векторов...")
                all_vectors_with_images = 0
                offset = None
                
                while True:
                    batch, offset = client.scroll(
                        collection_name=collection_name,
                        limit=100,
                        offset=offset,
                        with_payload=['image_positions'],
                        with_vectors=False
                    )
                    
                    for point in batch:
                        if point.payload.get('image_positions'):
                            all_vectors_with_images += 1
                    
                    if offset is None:
                        break
                
                print(f"     ВСЕГО векторов с изображениями: {all_vectors_with_images}/{points_count}")
                percentage = (all_vectors_with_images / points_count * 100) if points_count > 0 else 0
                print(f"     Процент векторов с изображениями: {percentage:.1f}%")
            
            # Проверка соответствия с PostgreSQL
            try:
                conn = psycopg2.connect(
                    host=os.getenv('POSTGRES_HOST', 'localhost'),
                    port=os.getenv('POSTGRES_PORT', 5432),
                    database=os.getenv('POSTGRES_DATABASE', 'arxiv_raw_data'),
                    user=os.getenv('POSTGRES_USER', 'skynet'),
                    password=os.getenv('POSTGRES_PASSWORD', '')
                )
                cur = conn.cursor()
                
                # Считаем chunks с изображениями в PostgreSQL
                cur.execute("""
                    SELECT COUNT(DISTINCT chunk_id) 
                    FROM raw_images 
                    WHERE chunk_id IS NOT NULL
                """)
                pg_chunks_with_images = cur.fetchone()[0]
                
                print(f"\n  🔄 Сравнение с PostgreSQL:")
                print(f"     Chunks с изображениями в БД: {pg_chunks_with_images}")
                print(f"     Vectors с image_positions в Qdrant: {vectors_with_images}/{len(sample_points)} (проверено из {points_count} total)")
                
                if vectors_with_correct_format < vectors_with_images:
                    print(f"\n  {YELLOW}⚠️ ВНИМАНИЕ: Обнаружены векторы с некорректным форматом image_positions!{RESET}")
                    print(f"     Запустите: ./venv/bin/python fix_existing_vectors.py")
                
                cur.close()
                conn.close()
                
            except Exception as e:
                print(f"  {YELLOW}⚠️ Не удалось сравнить с PostgreSQL: {e}{RESET}")
                
        except Exception as e:
            print(f"{YELLOW}⚠️ Коллекция {collection_name} не найдена или пустая{RESET}")
        
        return True
        
    except Exception as e:
        print(f"{RED}❌ Ошибка подключения к Qdrant: {e}{RESET}")
        return False

def check_yandex_disk():
    """Проверяет состояние Яндекс.Диск"""
    print(f"\n{YELLOW}{BOLD}☁️ Яндекс.Диск{RESET}")
    print(f"{YELLOW}{'─'*60}{RESET}")
    
    token = os.getenv('YANDEX_DISK_TOKEN')
    if not token:
        print(f"{YELLOW}⚠️ Токен Яндекс.Диск не настроен{RESET}")
        return False
    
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
            print(f"{YELLOW}📁 Папка {base_path} не существует (нет загруженных данных){RESET}")
            return True
        
        if response.status_code != 200:
            print(f"{RED}❌ Ошибка доступа к Яндекс.Диск: {response.status_code}{RESET}")
            return False
        
        data = response.json()
        items = data.get('_embedded', {}).get('items', [])
        
        folders = [item for item in items if item['type'] == 'dir']
        print(f"📁 Папок со статьями: {GREEN}{len(folders)}{RESET}")
        
        if folders:
            total_files = 0
            folder_details = []
            
            # Получаем детали по каждой папке
            for folder in folders[:10]:  # Показываем первые 10
                folder_response = requests.get(
                    "https://cloud-api.yandex.net/v1/disk/resources",
                    headers=headers,
                    params={"path": folder['path'], "limit": 100}
                )
                
                if folder_response.status_code == 200:
                    folder_data = folder_response.json()
                    files = folder_data.get('_embedded', {}).get('items', [])
                    file_count = len([f for f in files if f['type'] == 'file'])
                    total_files += file_count
                    
                    # Считаем размер
                    total_size = sum(f.get('size', 0) for f in files if f['type'] == 'file')
                    size_mb = total_size / (1024 * 1024)
                    
                    folder_details.append([
                        folder['name'],
                        file_count,
                        f"{size_mb:.2f} MB"
                    ])
            
            print(f"📸 Всего файлов: {GREEN}{total_files}{RESET}")
            
            if folder_details:
                print(f"\n{CYAN}Детали по папкам (первые 10):{RESET}")
                headers = ["ArXiv ID", "Файлов", "Размер"]
                print(tabulate(folder_details, headers=headers, tablefmt="simple"))
            
            if len(folders) > 10:
                print(f"\n{CYAN}... и ещё {len(folders) - 10} папок{RESET}")
        
        return True
        
    except Exception as e:
        print(f"{RED}❌ Ошибка при проверке Яндекс.Диск: {e}{RESET}")
        return False

def check_local_files():
    """Проверяет локальные файлы"""
    print(f"\n{CYAN}{BOLD}💾 Локальные файлы{RESET}")
    print(f"{CYAN}{'─'*60}{RESET}")
    
    images_dir = Path(__file__).parent / "images"
    
    if not images_dir.exists():
        print(f"{YELLOW}📁 Папка images не существует{RESET}")
        return True
    
    try:
        # Считаем файлы по категориям
        categories = ['figures', 'tables', 'equations', 'diagrams', 'plots', 'other']
        total_files = 0
        total_size = 0
        category_stats = []
        
        for category in categories:
            cat_dir = images_dir / category
            if cat_dir.exists():
                files = list(cat_dir.rglob("*.png")) + list(cat_dir.rglob("*.jpg"))
                count = len(files)
                size = sum(f.stat().st_size for f in files)
                total_files += count
                total_size += size
                
                if count > 0:
                    category_stats.append([
                        category.capitalize(),
                        count,
                        f"{size / (1024*1024):.2f} MB"
                    ])
        
        print(f"📁 Папка: {images_dir}")
        print(f"🖼️  Всего изображений: {GREEN}{total_files}{RESET}")
        print(f"💿 Общий размер: {GREEN}{total_size / (1024*1024):.2f} MB{RESET}")
        
        if category_stats:
            print(f"\n{CYAN}По категориям:{RESET}")
            headers = ["Категория", "Файлов", "Размер"]
            print(tabulate(category_stats, headers=headers, tablefmt="simple"))
        
        return True
        
    except Exception as e:
        print(f"{RED}❌ Ошибка при проверке локальных файлов: {e}{RESET}")
        return False

def check_search_functionality():
    """Проверка работоспособности поиска чанков с изображениями"""
    print(f"\n{BOLD}5. ПРОВЕРКА ПОИСКА ИЗОБРАЖЕНИЙ{RESET}")
    print("-" * 40)
    
    try:
        from image_search_system import ImageSearchSystem
        
        # Инициализация системы поиска
        search_system = ImageSearchSystem()
        
        # Тестовый поиск - ищем что-то связанное с изображениями
        test_query = "figure image visualization chart graph neural network"
        results = search_system.search_with_images(test_query, limit=20)
        
        # Статистика результатов
        chunks_with_images = sum(1 for r in results if r.images)
        total_images = sum(len(r.images) for r in results)
        
        print(f"🔍 Тестовый поиск: '{test_query[:40]}...'")
        print(f"  • Найдено чанков: {len(results)}")
        print(f"  • Чанков с изображениями: {GREEN if chunks_with_images > 0 else YELLOW}{chunks_with_images}{RESET}")
        print(f"  • Всего изображений найдено: {GREEN if total_images > 0 else YELLOW}{total_images}{RESET}")
        
        # Проверяем работу цепочки
        if chunks_with_images > 0:
            # Берем первый чанк с изображениями
            chunk_with_img = next(r for r in results if r.images)
            first_img = chunk_with_img.images[0]
            
            print(f"\n📸 Пример найденного изображения:")
            print(f"  • ArXiv ID: {chunk_with_img.arxiv_id}")
            print(f"  • Chunk: {chunk_with_img.chunk_index}")
            print(f"  • Caption: {first_img.caption[:60]}..." if first_img.caption else "  • Caption: Нет")
            print(f"  • URL: {GREEN}✓{RESET} Есть" if first_img.yandex_disk_url else f"  • URL: {RED}✗{RESET} Нет")
            
            print(f"\n{GREEN}✅ ПОИСК РАБОТАЕТ! Система находит чанки с изображениями{RESET}")
            print(f"  • Qdrant → postgres_chunk_id → PostgreSQL → изображения")
        else:
            print(f"\n{YELLOW}⚠️ В найденных чанках нет изображений{RESET}")
            print(f"  • Это нормально - только ~6% чанков содержат изображения")
            print(f"  • Попробуйте другой поисковый запрос")
        
        # Общая статистика по системе
        postgres = PostgresManager()
        with postgres.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT 
                        (SELECT COUNT(*) FROM raw_images) as total_images,
                        (SELECT COUNT(DISTINCT chunk_id) FROM raw_images WHERE chunk_id IS NOT NULL) as chunks_with_images,
                        (SELECT COUNT(*) FROM paper_chunks) as total_chunks
                """)
                stats = cur.fetchone()
                
        print(f"\n📊 Статистика системы:")
        print(f"  • Всего изображений в БД: {stats[0]}")
        print(f"  • Чанков с изображениями: {stats[1]} из {stats[2]} ({stats[1]*100//stats[2]}%)") 
        
        return True
        
    except Exception as e:
        print(f"{RED}❌ Ошибка при проверке поиска: {e}{RESET}")
        return False

def print_summary(results):
    """Выводит итоговую сводку"""
    print(f"\n{BOLD}{'='*80}{RESET}")
    print(f"{BOLD}📋 ИТОГОВАЯ СВОДКА{RESET}")
    print(f"{BOLD}{'='*80}{RESET}\n")
    
    all_ok = all(results.values())
    
    for system, status in results.items():
        icon = "✅" if status else "❌"
        color = GREEN if status else RED
        print(f"  {icon} {system}: {color}{'Работает' if status else 'Ошибка'}{RESET}")
    
    if all_ok:
        print(f"\n{GREEN}{BOLD}✅ Все системы работают нормально{RESET}")
    else:
        print(f"\n{YELLOW}{BOLD}⚠️ Некоторые системы требуют внимания{RESET}")

def parse_arguments():
    """Парсит аргументы командной строки"""
    parser = argparse.ArgumentParser(
        description='Проверка состояния системы ArXiv Collector с анализом ключевых слов'
    )
    
    # Группа для ключевых слов
    keyword_group = parser.add_mutually_exclusive_group()
    keyword_group.add_argument(
        '--keywords',
        type=str,
        help='Ключевые слова через запятую (например: "prompt,llm,gpt")'
    )
    keyword_group.add_argument(
        '--keywords-preset',
        choices=['prompt', 'llm', 'rag', 'vision', 'ml'],
        help='Готовый набор ключевых слов'
    )
    
    parser.add_argument(
        '--top',
        type=int,
        default=10,
        help='Количество топ статей для показа (по умолчанию: 10)'
    )
    
    parser.add_argument(
        '--skip-checks',
        action='store_true',
        help='Пропустить проверку систем, показать только анализ ключевых слов'
    )
    
    return parser.parse_args()

def get_keywords_from_preset(preset):
    """Возвращает список ключевых слов для заданного пресета"""
    presets = {
        'prompt': ['prompt', 'prompting', 'few-shot', 'zero-shot', 'in-context', 
                   'chain-of-thought', 'COT', 'instruction'],
        'llm': ['llm', 'language model', 'gpt', 'claude', 'chatgpt', 'transformer',
                'attention', 'bert', 'fine-tuning'],
        'rag': ['retrieval', 'augmented', 'generation', 'vector', 'embedding', 
                'search', 'knowledge base', 'context'],
        'vision': ['image', 'visual', 'vision', 'multimodal', 'clip', 'detection',
                   'segmentation', 'caption'],
        'ml': ['neural', 'network', 'deep learning', 'machine learning', 'training',
               'model', 'dataset', 'accuracy']
    }
    return presets.get(preset, [])

def main():
    """Основная функция"""
    args = parse_arguments()
    
    # Определяем ключевые слова
    keywords = None
    if args.keywords:
        keywords = [k.strip() for k in args.keywords.split(',')]
    elif args.keywords_preset:
        keywords = get_keywords_from_preset(args.keywords_preset)
    
    print_header()
    
    results = {}
    
    if not args.skip_checks:
        # Проверяем все системы
        results = {
            'PostgreSQL': check_postgresql(),
            'Qdrant': check_qdrant(),
            'Яндекс.Диск': check_yandex_disk(),
            'Локальные файлы': check_local_files(),
            'Поиск изображений': check_search_functionality()
        }
    
    # Добавляем анализ ключевых слов если указаны
    if keywords:
        results['Анализ ключевых слов'] = check_keyword_density(keywords, args.top)
    
    # Выводим сводку только если были проверки
    if results:
        print_summary(results)
    
    if not args.skip_checks:
        print(f"\n{BLUE}Для очистки всех данных используйте:{RESET}")
        print(f"./venv/bin/python clean_all_data.py\n")
    
    # Подсказка по использованию ключевых слов
    if not keywords and not args.skip_checks:
        print(f"{CYAN}💡 Совет: Добавьте анализ ключевых слов:{RESET}")
        print(f"  ./venv/bin/python check_system_status.py --keywords-preset prompt")
        print(f"  ./venv/bin/python check_system_status.py --keywords 'neural,network'")
        print()

if __name__ == "__main__":
    main()