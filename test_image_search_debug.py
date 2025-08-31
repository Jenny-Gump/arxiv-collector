#!/usr/bin/env python3
"""
Детальная отладка поиска изображений
"""

from image_search_system import ImageSearchSystem
from postgres_manager import PostgresManager
from qdrant_manager import QdrantManager
from sentence_transformers import SentenceTransformer
import os
from dotenv import load_dotenv

load_dotenv()

print("🔬 ДЕТАЛЬНАЯ ОТЛАДКА ПОИСКА ИЗОБРАЖЕНИЙ")
print("=" * 70)

# Инициализация
postgres = PostgresManager()
qdrant = QdrantManager()
model = SentenceTransformer('BAAI/bge-m3')

# Целевой чанк с изображениями
target_chunk_id = '9a2967fa-74cd-4a88-86c6-345ca84670a4'
target_arxiv_id = '2508.19999'
target_chunk_index = 29

print(f"\n📍 Целевой чанк для тестирования:")
print(f"   ArXiv ID: {target_arxiv_id}")
print(f"   Chunk Index: {target_chunk_index}")
print(f"   Chunk ID: {target_chunk_id}")

# Шаг 1: Проверяем изображения в PostgreSQL
print("\n" + "="*70)
print("ШАГ 1: Проверка изображений в PostgreSQL")
print("-" * 70)

with postgres.get_connection() as conn:
    with conn.cursor() as cur:
        cur.execute("""
            SELECT COUNT(*), STRING_AGG(caption, '; ')
            FROM raw_images 
            WHERE chunk_id = %s
        """, (target_chunk_id,))
        img_count, captions = cur.fetchone()
        print(f"✅ Найдено {img_count} изображений в БД")
        if captions:
            print(f"   Captions: {captions[:200]}...")

# Шаг 2: Проверяем чанк в Qdrant
print("\n" + "="*70)
print("ШАГ 2: Поиск чанка в Qdrant по chunk_index и arxiv_id")
print("-" * 70)

from qdrant_client import QdrantClient
client = QdrantClient(url=os.getenv('QDRANT_URL'), api_key=os.getenv('QDRANT_API_KEY'))

# Ищем конкретный чанк
from qdrant_client.models import Filter, FieldCondition, MatchValue

try:
    results = client.scroll(
        collection_name='arxiv_bge_m3',
        scroll_filter=Filter(
            must=[
                FieldCondition(key="arxiv_id", match=MatchValue(value=target_arxiv_id)),
                FieldCondition(key="chunk_index", match=MatchValue(value=target_chunk_index))
            ]
        ),
        limit=1,
        with_payload=True,
        with_vectors=False
    )
    
    if results[0]:
        point = results[0][0]
        payload = point.payload
        print(f"✅ Чанк найден в Qdrant!")
        print(f"   Point ID: {point.id}")
        print(f"   postgres_chunk_id: {payload.get('postgres_chunk_id')}")
        print(f"   chunk_id: {payload.get('chunk_id')}")
        print(f"   image_positions: {len(payload.get('image_positions', []))} позиций")
        print(f"   chunk_text (первые 100): {payload.get('chunk_text', '')[:100]}...")
        
        # Проверяем соответствие chunk_id
        if payload.get('postgres_chunk_id') == target_chunk_id:
            print("   ✅ postgres_chunk_id совпадает с целевым!")
        else:
            print(f"   ❌ postgres_chunk_id НЕ совпадает! Ожидали: {target_chunk_id}")
    else:
        print("❌ Чанк НЕ найден в Qdrant")
        
except Exception as e:
    print(f"❌ Ошибка при поиске в Qdrant: {e}")

# Шаг 3: Делаем векторный поиск
print("\n" + "="*70)
print("ШАГ 3: Векторный поиск по тексту из чанка")
print("-" * 70)

# Получаем текст чанка
with postgres.get_connection() as conn:
    with conn.cursor() as cur:
        cur.execute("SELECT chunk_text FROM paper_chunks WHERE id = %s", (target_chunk_id,))
        chunk_text = cur.fetchone()[0]
        # Берем первые 50 слов для поиска
        search_text = ' '.join(chunk_text.split()[:50])
        print(f"Поисковый текст: {search_text[:200]}...")

# Кодируем и ищем
query_vector = model.encode(search_text, convert_to_tensor=False)
search_results = qdrant.search_similar(query_vector, limit=5)

print(f"\n✅ Найдено {len(search_results)} результатов")

for i, result in enumerate(search_results[:3], 1):
    if isinstance(result, dict):
        payload = result.get('payload', {})
        score = result.get('score', 0)
    else:
        payload = result.payload if hasattr(result, 'payload') else {}
        score = result.score if hasattr(result, 'score') else 0
    
    print(f"\n📄 Результат {i} (Score: {score:.3f}):")
    print(f"   arxiv_id: {payload.get('arxiv_id')}")
    print(f"   chunk_index: {payload.get('chunk_index')}")
    print(f"   postgres_chunk_id: {payload.get('postgres_chunk_id')}")
    print(f"   chunk_text: {payload.get('chunk_text', '')[:100]}...")
    
    # Проверяем, нашли ли мы наш целевой чанк
    if payload.get('arxiv_id') == target_arxiv_id and payload.get('chunk_index') == target_chunk_index:
        print(f"   🎯 ЭТО НАШ ЦЕЛЕВОЙ ЧАНК!")

# Шаг 4: Тестируем ImageSearchSystem
print("\n" + "="*70)
print("ШАГ 4: Тестируем ImageSearchSystem")
print("-" * 70)

search_system = ImageSearchSystem()
results = search_system.search_with_images(search_text[:200], limit=3)

print(f"\n✅ ImageSearchSystem вернул {len(results)} результатов")

for i, result in enumerate(results, 1):
    print(f"\n📄 Результат {i}:")
    print(f"   arxiv_id: {result.arxiv_id}")
    print(f"   chunk_index: {result.chunk_index}")
    print(f"   score: {result.score:.3f}")
    print(f"   chunk_text: {result.chunk_text[:100] if result.chunk_text else 'ПУСТО'}...")
    print(f"   🖼️ Изображений: {len(result.images)}")
    
    if result.images:
        print("   ✅✅✅ УСПЕХ! ИЗОБРАЖЕНИЯ НАЙДЕНЫ!")
        for j, img in enumerate(result.images[:2], 1):
            print(f"      {j}. {img.get('caption', 'No caption')[:80]}...")
    
    # Проверяем, нашли ли целевой чанк
    if result.arxiv_id == target_arxiv_id and result.chunk_index == target_chunk_index:
        print(f"   🎯 ЭТО НАШ ЦЕЛЕВОЙ ЧАНК!")
        if len(result.images) == 0:
            print(f"   ❌ НО ИЗОБРАЖЕНИЯ НЕ НАЙДЕНЫ!")

print("\n" + "="*70)
print("ИТОГОВАЯ ДИАГНОСТИКА:")
print("-" * 70)

if len(results) > 0 and any(r.images for r in results):
    print("✅ СИСТЕМА РАБОТАЕТ! Изображения найдены через поиск.")
else:
    print("❌ ПРОБЛЕМА: Изображения НЕ найдены через поиск.")
    print("\nВозможные причины:")
    print("1. search_similar() не возвращает правильные поля в payload")
    print("2. ImageSearchSystem неправильно обрабатывает результаты")
    print("3. Проблема с маппингом chunk_id между системами")