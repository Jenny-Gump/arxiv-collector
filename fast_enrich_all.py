#!/usr/bin/env python3
"""
Быстрое обогащение всех чанков БЕЗ LLM
Использует простую эвристику для определения секций
"""

import json
import logging
import time
import re
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from FlagEmbedding import BGEM3FlagModel
import config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FastEnricher:
    def __init__(self):
        self.client = QdrantClient(
            url=config.QDRANT_URL,
            api_key=config.QDRANT_API_KEY
        )
        
        logger.info("Инициализация BGE-M3 модели...")
        self.bge_model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
        logger.info("Модель загружена")
        
        # Паттерны для определения секций
        self.section_patterns = {
            'Introduction': r'(?i)(introduction|overview|background)',
            'Methods': r'(?i)(method|approach|technique|algorithm|model)',
            'Results': r'(?i)(result|experiment|evaluation|performance)',
            'Discussion': r'(?i)(discussion|analysis|implication)',
            'Conclusion': r'(?i)(conclusion|summary|future work)',
            'Related Work': r'(?i)(related work|prior work|literature)',
            'References': r'(?i)(reference|bibliography|citation)'
        }
    
    def detect_section(self, text: str) -> List[str]:
        """Простое определение секции по ключевым словам"""
        text_lower = text.lower()[:500]  # Проверяем первые 500 символов
        
        for section, pattern in self.section_patterns.items():
            if re.search(pattern, text_lower):
                return [section]
        
        return ["Content"]  # Дефолтная секция
    
    def create_enriched_text(self, chunk_text: str, title: str, abstract: str, section_path: List[str]) -> str:
        """Создать enriched_text в требуемом формате"""
        # Формат: title + "\n" + abstract + "\n" + section_path + "\n\n" + chunk
        section_str = " > ".join(section_path) if section_path else ""
        
        # Ограничиваем abstract
        abstract_short = abstract[:500] if abstract else ""
        
        enriched = f"{title}\n{abstract_short}\n{section_str}\n\n{chunk_text}"
        
        # Лимит на общую длину
        if len(enriched) > 8000:
            # Обрезаем chunk_text
            prefix_len = len(title) + len(abstract_short) + len(section_str) + 4
            max_chunk_len = 8000 - prefix_len
            enriched = f"{title}\n{abstract_short}\n{section_str}\n\n{chunk_text[:max_chunk_len]}"
        
        return enriched
    
    def process_batch(self, batch: List[tuple]) -> int:
        """Обработать батч чанков"""
        success_count = 0
        
        for point_id, payload in batch:
            try:
                # Извлекаем данные
                chunk_text = payload.get('chunk_text', '')
                title = payload.get('title', 'Unknown')
                abstract = payload.get('abstract', '')
                
                # Определяем секцию (быстрая эвристика)
                section_path = self.detect_section(chunk_text)
                
                # Создаём enriched_text
                enriched_text = self.create_enriched_text(chunk_text, title, abstract, section_path)
                
                # Вычисляем expansion_ratio
                expansion_ratio = len(enriched_text) / len(chunk_text) if len(chunk_text) > 0 else 1.0
                
                # Генерируем векторы
                embeddings = self.bge_model.encode(
                    [enriched_text],
                    return_dense=True,
                    return_sparse=True,
                    return_colbert_vecs=False
                )
                
                dense_vector = embeddings['dense_vecs'][0]
                sparse_dict = embeddings['lexical_weights'][0]
                
                sparse_vector = {
                    "indices": [int(idx) for idx in sparse_dict.keys()],
                    "values": [float(val) for val in sparse_dict.values()]
                }
                
                # Обновляем payload
                updated_payload = payload.copy()
                updated_payload.update({
                    'section_context_added': True,
                    'sparse_uses_enriched_text': True,
                    'section_path': section_path,
                    'expansion_ratio': expansion_ratio,
                    'enriched_text_preview': enriched_text[:300],
                    'enrichment_method': 'heuristic_fast',
                    'processed_at': time.strftime("%Y-%m-%d %H:%M:%S")
                })
                
                # Создаём точку
                point = PointStruct(
                    id=point_id,
                    vector={
                        "dense": dense_vector.tolist(),
                        "sparse": sparse_vector
                    },
                    payload=updated_payload
                )
                
                # Upsert
                self.client.upsert(
                    collection_name=config.QDRANT_COLLECTION_NAME,
                    points=[point]
                )
                
                success_count += 1
                
            except Exception as e:
                logger.error(f"Ошибка обработки {point_id}: {e}")
                continue
        
        return success_count
    
    def run(self, limit: int = None):
        """Запустить быструю обработку"""
        logger.info("🚀 ЗАПУСК БЫСТРОГО ОБОГАЩЕНИЯ")
        start_time = time.time()
        
        total_processed = 0
        batch_size = 100
        offset = None
        
        while True:
            # Получаем батч
            points, offset = self.client.scroll(
                collection_name=config.QDRANT_COLLECTION_NAME,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
            
            if not points:
                break
            
            # Фильтруем необработанные
            to_process = []
            for point in points:
                if not point.payload.get('section_context_added', False):
                    to_process.append((point.id, point.payload))
            
            if to_process:
                logger.info(f"Обработка батча: {len(to_process)} чанков...")
                processed = self.process_batch(to_process)
                total_processed += processed
                logger.info(f"Обработано: {processed}/{len(to_process)}")
            
            # Проверка лимита
            if limit and total_processed >= limit:
                break
            
            if offset is None:
                break
        
        elapsed = time.time() - start_time
        
        # Статистика
        logger.info(f"\n📊 ИТОГОВАЯ СТАТИСТИКА:")
        logger.info(f"Обработано чанков: {total_processed}")
        logger.info(f"Время: {elapsed:.1f} сек")
        logger.info(f"Скорость: {total_processed/elapsed:.1f} чанков/сек" if elapsed > 0 else "")
        
        # Проверка
        self.verify()
    
    def verify(self):
        """Проверить результаты"""
        # Получаем примеры
        points, _ = self.client.scroll(
            collection_name=config.QDRANT_COLLECTION_NAME,
            limit=10,
            with_payload=True,
            with_vectors=False
        )
        
        enriched = sum(1 for p in points if p.payload.get('section_context_added'))
        with_sparse = sum(1 for p in points if p.payload.get('sparse_uses_enriched_text'))
        
        logger.info(f"\n✅ Проверка (первые 10):")
        logger.info(f"С контекстом: {enriched}/10")
        logger.info(f"Со sparse: {with_sparse}/10")

if __name__ == "__main__":
    import sys
    
    limit = None
    if len(sys.argv) > 1:
        limit = int(sys.argv[1])
    
    enricher = FastEnricher()
    enricher.run(limit=limit)