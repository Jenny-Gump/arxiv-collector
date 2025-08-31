#!/usr/bin/env python3
"""
Отладка: проверяем что возвращает QdrantManager
"""

from qdrant_manager import QdrantManager
from sentence_transformers import SentenceTransformer

print("Тест QdrantManager.search_similar()")
print("-" * 40)

# Инициализация
qdrant = QdrantManager()
model = SentenceTransformer('BAAI/bge-m3')

# Простой запрос
query = "test"
vector = model.encode(query, convert_to_tensor=False).tolist()

# Поиск
results = qdrant.search_similar(vector, limit=1)

if results:
    result = results[0]
    print(f"Тип результата: {type(result)}")
    
    if isinstance(result, dict):
        print(f"Ключи: {list(result.keys())}")
        
        # Проверяем наличие postgres_chunk_id
        if 'postgres_chunk_id' in result:
            print(f"✅ postgres_chunk_id: {result['postgres_chunk_id']}")
        else:
            print("❌ postgres_chunk_id отсутствует")
            
        # Проверяем наличие image_positions
        if 'image_positions' in result:
            print(f"✅ image_positions: {len(result['image_positions'])} шт.")
        else:
            print("❌ image_positions отсутствует")
else:
    print("Результатов не найдено")