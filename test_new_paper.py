#!/usr/bin/env python3
"""
Тест обработки ОДНОЙ новой статьи с проверкой изображений
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from main import ArxivCollector
import logging

logging.basicConfig(level=logging.INFO)

print("=" * 60)
print("ТЕСТ: Обработка одной статьи")
print("=" * 60)

# Создаем коллектор
collector = ArxivCollector()

# Ищем одну свежую статью
print("\n🔍 Ищем свежую статью...")
papers = collector.arxiv_client.search_papers(
    keywords="deep learning",
    max_results=1,
    days_back=1
)

if not papers:
    print("❌ Не найдено свежих статей")
    sys.exit(1)

paper = papers[0]
print(f"✅ Найдена: {paper['arxiv_id']} - {paper['title'][:50]}...")

# Обрабатываем
print(f"\n📥 Обрабатываем статью...")
success = collector.process_single_paper(paper)

if success:
    print(f"✅ Статья обработана успешно")
    
    # Проверяем изображения
    from postgres_manager import PostgresManager
    postgres = PostgresManager()
    
    with postgres.get_connection() as conn:
        with conn.cursor() as cur:
            # Получаем paper_id
            cur.execute("SELECT id FROM raw_papers WHERE arxiv_id = %s", (paper['arxiv_id'],))
            paper_id = cur.fetchone()[0]
            
            # Проверяем изображения
            cur.execute("""
                SELECT 
                    COUNT(*) as total,
                    COUNT(chunk_id) as with_chunks,
                    COUNT(yandex_full_path) as with_path
                FROM raw_images
                WHERE paper_id = %s
            """, (paper_id,))
            
            total, with_chunks, with_path = cur.fetchone()
            
            print(f"\n📊 Результаты для {paper['arxiv_id']}:")
            print(f"  Извлечено изображений: {total}")
            print(f"  Привязано к чанкам: {with_chunks}")
            print(f"  С Yandex путем: {with_path}")
            
            if with_path > 0:
                # Проверяем структуру пути
                cur.execute("""
                    SELECT yandex_full_path 
                    FROM raw_images 
                    WHERE paper_id = %s AND yandex_full_path IS NOT NULL
                    LIMIT 1
                """, (paper_id,))
                path = cur.fetchone()[0]
                print(f"  Пример пути: {path}")
                
                if f"/by_paper/{paper['arxiv_id']}/" in path:
                    print(f"  ✅ Используется НОВАЯ структура!")
                else:
                    print(f"  ❌ Старая структура")
else:
    print(f"❌ Ошибка обработки")

print("=" * 60)