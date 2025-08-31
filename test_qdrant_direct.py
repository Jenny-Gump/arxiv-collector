#!/usr/bin/env python3
"""
Прямой тест Qdrant для проверки структуры данных
"""

import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
import json

load_dotenv()

print("🔬 ПРЯМОЙ ТЕСТ QDRANT")
print("=" * 70)

# Подключение к Qdrant
client = QdrantClient(
    url=os.getenv('QDRANT_URL'),
    api_key=os.getenv('QDRANT_API_KEY')
)

# Проверяем коллекцию
collection_info = client.get_collection('arxiv_bge_m3')
print(f"📊 Коллекция: arxiv_bge_m3")
print(f"   Vectors: {collection_info.points_count}")
print(f"   Vector size: {collection_info.config.params.vectors}")

# Берем несколько точек для анализа
print("\n" + "=" * 70)
print("АНАЛИЗ СТРУКТУРЫ PAYLOAD")
print("-" * 70)

# Scroll для получения точек
results = client.scroll(
    collection_name='arxiv_bge_m3',
    limit=10,
    with_payload=True,
    with_vectors=False
)

print(f"\nПолучено {len(results[0])} точек")

# Анализируем первые 3 точки
for i, point in enumerate(results[0][:3], 1):
    print(f"\n📍 Точка {i}:")
    print(f"   ID: {point.id}")
    
    payload = point.payload
    print(f"   Payload ключи: {list(payload.keys())}")
    
    # Проверяем наличие ключевых полей
    print(f"   arxiv_id: {payload.get('arxiv_id', 'НЕТ')}")
    print(f"   chunk_index: {payload.get('chunk_index', 'НЕТ')}")
    print(f"   postgres_chunk_id: {payload.get('postgres_chunk_id', 'НЕТ')}")
    print(f"   chunk_id: {payload.get('chunk_id', 'НЕТ')}")
    print(f"   image_positions: {len(payload.get('image_positions', []))} позиций")

# Находим точки с изображениями
print("\n" + "=" * 70)
print("ПОИСК ТОЧЕК С ИЗОБРАЖЕНИЯМИ")
print("-" * 70)

points_with_images = 0
points_with_postgres_chunk_id = 0
total_checked = 0

# Проходим по всем точкам
offset = None
while True:
    results = client.scroll(
        collection_name='arxiv_bge_m3',
        limit=100,
        offset=offset,
        with_payload=True,
        with_vectors=False
    )
    
    if not results[0]:
        break
    
    for point in results[0]:
        total_checked += 1
        payload = point.payload
        
        if payload.get('postgres_chunk_id'):
            points_with_postgres_chunk_id += 1
            
        if payload.get('image_positions'):
            points_with_images += 1
            
            # Выводим первую точку с изображениями
            if points_with_images == 1:
                print(f"\n✅ Найдена точка с изображениями!")
                print(f"   ID: {point.id}")
                print(f"   arxiv_id: {payload.get('arxiv_id')}")
                print(f"   chunk_index: {payload.get('chunk_index')}")
                print(f"   postgres_chunk_id: {payload.get('postgres_chunk_id')}")
                print(f"   image_positions: {len(payload.get('image_positions', []))} позиций")
                
                # Показываем первое изображение
                if payload.get('image_positions'):
                    img = payload['image_positions'][0]
                    print(f"   Первое изображение:")
                    print(f"      caption: {img.get('caption', '')[:60]}...")
                    print(f"      hash: {img.get('hash', '')[:20]}...")
    
    offset = results[1]
    if offset is None:
        break

print(f"\n📊 СТАТИСТИКА:")
print(f"   Всего точек проверено: {total_checked}")
print(f"   С postgres_chunk_id: {points_with_postgres_chunk_id} ({points_with_postgres_chunk_id/total_checked*100:.1f}%)")
print(f"   С изображениями: {points_with_images} ({points_with_images/total_checked*100:.1f}%)")

# Теперь делаем векторный поиск
print("\n" + "=" * 70)
print("ВЕКТОРНЫЙ ПОИСК")
print("-" * 70)

from sentence_transformers import SentenceTransformer
model = SentenceTransformer('BAAI/bge-m3')

query = "machine learning neural network"
print(f"\n🔍 Запрос: '{query}'")

# Кодируем запрос
embeddings = model.encode(query, convert_to_tensor=False)
query_vector = embeddings.tolist()

# Поиск
search_result = client.query_points(
    collection_name='arxiv_bge_m3',
    query=query_vector,
    limit=3
)

print(f"\n✅ Найдено {len(search_result.points)} результатов")

for i, point in enumerate(search_result.points, 1):
    print(f"\n📄 Результат {i}:")
    print(f"   Score: {point.score:.3f}")
    print(f"   ID: {point.id}")
    
    payload = point.payload
    print(f"   Payload ключи: {list(payload.keys())}")
    print(f"   arxiv_id: {payload.get('arxiv_id', 'НЕТ')}")
    print(f"   chunk_index: {payload.get('chunk_index', 'НЕТ')}")
    print(f"   postgres_chunk_id: {payload.get('postgres_chunk_id', 'НЕТ')}")
    print(f"   image_positions: {len(payload.get('image_positions', []))} позиций")