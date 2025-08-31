#!/usr/bin/env python3
"""
Полный тест pipeline поиска с изображениями
Проверяет всю цепочку: запрос -> Qdrant -> PostgreSQL -> изображения
"""

from image_search_system import ImageSearchSystem
from postgres_manager import PostgresManager
from qdrant_manager import QdrantManager
from sentence_transformers import SentenceTransformer
import os
from dotenv import load_dotenv

load_dotenv()

print("🔬 ПОЛНЫЙ ТЕСТ SEARCH PIPELINE С ИЗОБРАЖЕНИЯМИ")
print("=" * 70)

# Инициализация
postgres = PostgresManager()
qdrant = QdrantManager()
search_system = ImageSearchSystem(postgres, qdrant)

# Тестовые данные
test_queries = [
    "machine learning algorithms",
    "attention transformer neural network",
    "image classification deep learning",
    "quantum computing"
]

print("\n📊 Статистика системы:")
print("-" * 70)

# Проверяем общую статистику
with postgres.get_connection() as conn:
    with conn.cursor() as cur:
        # Количество статей
        cur.execute("SELECT COUNT(*) FROM raw_papers")
        paper_count = cur.fetchone()[0]
        print(f"📄 Статей в БД: {paper_count}")
        
        # Количество чанков
        cur.execute("SELECT COUNT(*) FROM paper_chunks")
        chunk_count = cur.fetchone()[0]
        print(f"📦 Чанков в БД: {chunk_count}")
        
        # Количество изображений
        cur.execute("SELECT COUNT(*) FROM raw_images")
        image_count = cur.fetchone()[0]
        print(f"🖼️ Изображений в БД: {image_count}")
        
        # Чанки с изображениями
        cur.execute("""
            SELECT COUNT(DISTINCT chunk_id) 
            FROM raw_images 
            WHERE chunk_id IS NOT NULL
        """)
        chunks_with_images = cur.fetchone()[0]
        print(f"📦 Чанков с изображениями: {chunks_with_images} ({chunks_with_images/chunk_count*100:.1f}%)")

print("\n" + "=" * 70)
print("ТЕСТИРОВАНИЕ ПОИСКА")
print("=" * 70)

for query_idx, query in enumerate(test_queries, 1):
    print(f"\n🔍 Запрос {query_idx}: '{query}'")
    print("-" * 70)
    
    try:
        # Используем ImageSearchSystem
        results = search_system.search_with_images(query, limit=3)
        
        if not results:
            print("❌ Результатов не найдено")
            continue
        
        print(f"✅ Найдено {len(results)} результатов")
        
        for i, result in enumerate(results, 1):
            print(f"\n📄 Результат {i}:")
            print(f"   ArXiv ID: {result.arxiv_id or 'НЕТ'}")
            print(f"   Chunk Index: {result.chunk_index}")
            print(f"   Score: {result.score:.3f}")
            print(f"   Text preview: {(result.chunk_text or '')[:100]}...")
            print(f"   🖼️ Изображений: {len(result.images)}")
            
            if result.images:
                print("   ✅✅✅ ИЗОБРАЖЕНИЯ НАЙДЕНЫ!")
                for j, img in enumerate(result.images[:3], 1):
                    print(f"      {j}. Caption: {img.caption[:60]}...")
                    print(f"         URL: {img.yandex_disk_url[:50]}...")
            else:
                print("   ⚠️ Изображений нет")
    
    except Exception as e:
        print(f"❌ Ошибка при поиске: {e}")

print("\n" + "=" * 70)
print("ТЕСТ КОНКРЕТНОГО ЧАНКА С ИЗОБРАЖЕНИЯМИ")
print("=" * 70)

# Находим чанк с изображениями
with postgres.get_connection() as conn:
    with conn.cursor() as cur:
        cur.execute("""
            SELECT DISTINCT c.id, c.chunk_text, p.arxiv_id, c.chunk_index, COUNT(i.id) as img_count
            FROM paper_chunks c
            JOIN raw_papers p ON c.paper_id = p.id
            JOIN raw_images i ON i.chunk_id = c.id
            GROUP BY c.id, c.chunk_text, p.arxiv_id, c.chunk_index
            ORDER BY img_count DESC
            LIMIT 1
        """)
        row = cur.fetchone()
        
        if row:
            test_chunk_id = row[0]
            test_chunk_text = row[1]
            test_arxiv_id = row[2]
            test_chunk_index = row[3]
            test_img_count = row[4]
            
            print(f"\n📍 Тестовый чанк:")
            print(f"   ArXiv ID: {test_arxiv_id}")
            print(f"   Chunk Index: {test_chunk_index}")
            print(f"   Chunk ID: {test_chunk_id}")
            print(f"   Изображений в БД: {test_img_count}")
            print(f"   Текст (первые 100): {test_chunk_text[:100]}...")
            
            # Ищем этот чанк через поиск
            print(f"\n🔍 Поиск по тексту из этого чанка...")
            search_text = ' '.join(test_chunk_text.split()[:30])
            
            results = search_system.search_with_images(search_text, limit=5)
            
            found_target = False
            for i, result in enumerate(results, 1):
                if result.arxiv_id == test_arxiv_id and result.chunk_index == test_chunk_index:
                    print(f"\n🎯 ЦЕЛЕВОЙ ЧАНК НАЙДЕН на позиции {i}!")
                    print(f"   Score: {result.score:.3f}")
                    print(f"   Изображений найдено: {len(result.images)}")
                    
                    if len(result.images) == test_img_count:
                        print(f"   ✅✅✅ ВСЕ {test_img_count} ИЗОБРАЖЕНИЙ НАЙДЕНЫ!")
                    elif len(result.images) > 0:
                        print(f"   ⚠️ Найдено {len(result.images)} из {test_img_count} изображений")
                    else:
                        print(f"   ❌ ИЗОБРАЖЕНИЯ НЕ НАЙДЕНЫ (должно быть {test_img_count})")
                    
                    found_target = True
                    break
            
            if not found_target:
                print("❌ Целевой чанк НЕ найден в результатах поиска")

print("\n" + "=" * 70)
print("ИТОГОВАЯ ДИАГНОСТИКА")
print("=" * 70)

# Проверяем работу через прямой вызов QdrantManager
print("\n🔧 Проверка прямого вызова QdrantManager.search_similar()...")

model = SentenceTransformer('BAAI/bge-m3')
test_query = "machine learning"
query_vector = model.encode(test_query, convert_to_tensor=False)

direct_results = qdrant.search_similar(query_vector, limit=3)
print(f"Найдено {len(direct_results)} результатов")

if direct_results:
    first_result = direct_results[0]
    print(f"\nПервый результат:")
    
    if isinstance(first_result, dict):
        print(f"  Тип: dict")
        print(f"  Ключи: {list(first_result.keys())}")
        print(f"  postgres_chunk_id: {first_result.get('postgres_chunk_id', 'ОТСУТСТВУЕТ')}")
        print(f"  image_positions: {len(first_result.get('image_positions', []))} позиций")
    else:
        print(f"  Тип: {type(first_result)}")

# Итоговый вердикт
print("\n" + "=" * 70)
print("ФИНАЛЬНЫЙ ВЕРДИКТ:")
print("-" * 70)

success_count = 0
for query in test_queries[:2]:  # Проверяем первые 2 запроса
    results = search_system.search_with_images(query, limit=3)
    if results and any(r.images for r in results):
        success_count += 1

if success_count > 0:
    print(f"✅ СИСТЕМА РАБОТАЕТ! Изображения найдены в {success_count} из 2 тестовых запросов")
else:
    print("❌ ПРОБЛЕМА: Изображения НЕ возвращаются при поиске")
    print("\nВозможные причины:")
    print("1. qdrant_manager._format_search_result не сохраняет postgres_chunk_id")
    print("2. ImageSearchSystem неправильно обрабатывает результаты")
    print("3. Нет векторов с изображениями в Qdrant")