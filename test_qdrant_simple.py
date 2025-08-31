#!/usr/bin/env python3
"""
Простой тест Qdrant - проверка поискового запроса
"""

import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
import json

load_dotenv()

print("🔬 ПРОСТОЙ ТЕСТ QDRANT SEARCH")
print("=" * 70)

# Подключение к Qdrant
client = QdrantClient(
    url=os.getenv('QDRANT_URL'),
    api_key=os.getenv('QDRANT_API_KEY')
)

# Делаем векторный поиск
model = SentenceTransformer('BAAI/bge-m3')
query = "machine learning neural network"
print(f"🔍 Запрос: '{query}'")

# Кодируем запрос
embeddings = model.encode(query, convert_to_tensor=False)
query_vector = embeddings.tolist()

# Поиск напрямую через Qdrant client
print("\n1️⃣ ПРЯМОЙ ПОИСК ЧЕРЕЗ QDRANT CLIENT")
print("-" * 70)

search_result = client.query_points(
    collection_name='arxiv_bge_m3',
    query=query_vector,
    limit=3,
    with_payload=True
)

print(f"Найдено {len(search_result.points)} результатов\n")

for i, point in enumerate(search_result.points, 1):
    print(f"📄 Результат {i}:")
    print(f"   Score: {point.score:.3f}")
    payload = point.payload
    print(f"   Payload ключи: {list(payload.keys())}")
    print(f"   postgres_chunk_id: {'✅ ЕСТЬ' if payload.get('postgres_chunk_id') else '❌ НЕТ'}")
    print(f"   image_positions: {len(payload.get('image_positions', []))} шт.")
    print()

# Теперь через QdrantManager
print("\n2️⃣ ПОИСК ЧЕРЕЗ QDRANTMANAGER")
print("-" * 70)

from qdrant_manager import QdrantManager
qdrant = QdrantManager()

results = qdrant.search_similar(query_vector, limit=3)
print(f"Найдено {len(results)} результатов\n")

for i, result in enumerate(results, 1):
    print(f"📄 Результат {i}:")
    
    if isinstance(result, dict):
        print(f"   Тип: dict")
        print(f"   Ключи: {list(result.keys())}")
        print(f"   postgres_chunk_id: {'✅ ЕСТЬ' if result.get('postgres_chunk_id') else '❌ НЕТ'}")
        print(f"   image_positions: {len(result.get('image_positions', []))} шт.")
    else:
        print(f"   Тип: {type(result)}")
    print()

print("\n" + "=" * 70)
print("ВЫВОД:")
if search_result.points and search_result.points[0].payload.get('postgres_chunk_id'):
    print("✅ Qdrant хранит postgres_chunk_id в payload")
else:
    print("❌ Qdrant НЕ хранит postgres_chunk_id в payload")

if results and results[0].get('postgres_chunk_id'):
    print("✅ QdrantManager возвращает postgres_chunk_id")
else:
    print("❌ QdrantManager НЕ возвращает postgres_chunk_id")