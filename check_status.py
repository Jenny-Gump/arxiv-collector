#!/usr/bin/env python3
"""Проверка статуса обработки чанков"""

from qdrant_client import QdrantClient
import config

client = QdrantClient(
    url=config.QDRANT_URL,
    api_key=config.QDRANT_API_KEY
)

# Общее количество
total_count = client.count(
    collection_name=config.QDRANT_COLLECTION_NAME
).count

# Подсчёт обработанных
processed = 0
unprocessed = 0
offset = None

while True:
    points, offset = client.scroll(
        collection_name=config.QDRANT_COLLECTION_NAME,
        limit=100,
        offset=offset,
        with_payload=True,
        with_vectors=False
    )
    
    if not points:
        break
        
    for point in points:
        if point.payload.get('section_context_added', False):
            processed += 1
        else:
            unprocessed += 1
    
    if offset is None:
        break

print(f"📊 СТАТУС БАЗЫ ДАННЫХ:")
print(f"Всего чанков: {total_count}")
print(f"Обработано (с контекстом): {processed}")
print(f"Не обработано: {unprocessed}")
print(f"Процент готовности: {processed/total_count*100:.1f}%")

# Примеры обработанных
print("\n📝 Примеры обработанных чанков:")
points, _ = client.scroll(
    collection_name=config.QDRANT_COLLECTION_NAME,
    limit=5,
    with_payload=True,
    with_vectors=False
)

for point in points:
    if point.payload.get('section_context_added'):
        print(f"- ID: {point.id}")
        print(f"  ArXiv: {point.payload.get('arxiv_id', 'unknown')}")
        print(f"  Метод: {point.payload.get('enrichment_method', 'unknown')}")
        print(f"  Expansion ratio: {point.payload.get('expansion_ratio', 0):.2f}")
        break