#!/usr/bin/env python3
"""
Удаление дубликатов из Qdrant коллекции
"""

import os
from qdrant_client import QdrantClient
from dotenv import load_dotenv
import logging
from collections import defaultdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

def remove_duplicates():
    """Удаление дубликатов из Qdrant"""
    
    client = QdrantClient(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY')
    )
    
    collection_name = "arxiv_bge_m3"
    
    logger.info("Сканирование коллекции для поиска дубликатов...")
    
    # Получаем все точки
    all_points = []
    offset = None
    while True:
        result, next_offset = client.scroll(
            collection_name=collection_name,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )
        all_points.extend(result)
        offset = next_offset
        if offset is None:
            break
    
    logger.info(f"Всего точек в коллекции: {len(all_points)}")
    
    # Находим дубликаты по arxiv_id + chunk_index
    seen = {}
    duplicates = []
    
    for point in all_points:
        if point.payload:
            arxiv_id = point.payload.get('arxiv_id')
            chunk_index = point.payload.get('chunk_index')
            
            if arxiv_id and chunk_index is not None:
                key = f"{arxiv_id}_{chunk_index}"
                
                if key in seen:
                    # Это дубликат
                    duplicates.append(point.id)
                    logger.info(f"Найден дубликат: {arxiv_id} chunk {chunk_index}, ID: {point.id}")
                else:
                    seen[key] = point.id
    
    logger.info(f"Найдено дубликатов: {len(duplicates)}")
    
    if duplicates:
        logger.info(f"Удаление {len(duplicates)} дубликатов...")
        
        # Удаляем дубликаты батчами
        batch_size = 100
        for i in range(0, len(duplicates), batch_size):
            batch = duplicates[i:i+batch_size]
            client.delete(
                collection_name=collection_name,
                points_selector=batch
            )
            logger.info(f"Удалено {min(i+batch_size, len(duplicates))}/{len(duplicates)}")
        
        logger.info("✅ Дубликаты удалены")
    else:
        logger.info("✅ Дубликатов не найдено")
    
    # Проверяем результат
    info = client.get_collection(collection_name)
    logger.info(f"Точек после очистки: {info.points_count}")


if __name__ == "__main__":
    remove_duplicates()