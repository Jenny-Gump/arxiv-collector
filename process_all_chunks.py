#!/usr/bin/env python3
"""
Полная обработка всех чанков в Qdrant:
1. Получение всех чанков
2. LLM контекстуализация 
3. Обновление с dense и sparse векторами
"""

import json
import logging
import time
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from contextual_embedder import ContextualEmbedder
from FlagEmbedding import BGEM3FlagModel
import config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FullPipelineProcessor:
    def __init__(self):
        """Инициализация клиентов и моделей"""
        self.client = QdrantClient(
            url=config.QDRANT_URL,
            api_key=config.QDRANT_API_KEY
        )
        
        self.embedder = ContextualEmbedder()
        
        logger.info("Инициализация BGE-M3 модели...")
        self.bge_model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
        logger.info("BGE-M3 модель загружена")
    
    def get_all_chunks(self, limit: int = None) -> List[Dict]:
        """Получить все чанки из Qdrant"""
        logger.info("Получение чанков из Qdrant...")
        
        all_chunks = []
        offset = None
        batch_size = 100
        
        while True:
            points, offset = self.client.scroll(
                collection_name=config.QDRANT_COLLECTION_NAME,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
            
            if not points:
                break
            
            for point in points:
                payload = point.payload
                # Пропускаем уже обработанные
                if payload.get('section_context_added', False):
                    continue
                    
                chunk_data = {
                    'chunk_id': str(point.id),
                    'arxiv_id': payload.get('arxiv_id', 'unknown'),
                    'title': payload.get('title', 'Unknown'),
                    'abstract': payload.get('abstract', ''),
                    'chunk_text': payload.get('chunk_text', ''),
                    'chunk_index': payload.get('chunk_index', 0),
                    'payload': payload
                }
                all_chunks.append(chunk_data)
            
            if limit and len(all_chunks) >= limit:
                all_chunks = all_chunks[:limit]
                break
            
            if offset is None:
                break
        
        logger.info(f"Получено {len(all_chunks)} необработанных чанков")
        return all_chunks
    
    def process_batch(self, chunks: List[Dict]) -> List[Dict]:
        """Обработать батч чанков через LLM"""
        logger.info(f"Обработка батча из {len(chunks)} чанков...")
        
        enriched_batch = []
        
        for chunk in chunks:
            try:
                # Подготовка данных для enrichment
                paper_metadata = {
                    'title': chunk['title'],
                    'abstract': chunk['abstract']
                }
                
                # LLM анализ для определения секции
                llm_analysis = self.embedder._analyze_chunk_with_llm(
                    chunk['chunk_text'],
                    chunk['title'],
                    chunk['abstract']
                )
                
                # Создание enriched версии
                enriched_result = self.embedder.create_enriched_chunk_anthropic(
                    chunk_text=chunk['chunk_text'],
                    paper_title=chunk['title'],
                    paper_abstract=chunk['abstract'],
                    section_path=llm_analysis.get('section_path', []),
                    chunk_index=chunk['chunk_index'],
                    total_chunks=1  # Упрощение для батча
                )
                
                # Добавляем метаданные
                enriched_result['chunk_id'] = chunk['chunk_id']
                enriched_result['arxiv_id'] = chunk['arxiv_id']
                enriched_result['original_payload'] = chunk['payload']
                enriched_result['content_description'] = llm_analysis.get('description', '')
                
                enriched_batch.append(enriched_result)
                
            except Exception as e:
                logger.error(f"Ошибка обработки чанка {chunk['chunk_id']}: {e}")
                continue
        
        logger.info(f"Успешно обработано {len(enriched_batch)} чанков")
        return enriched_batch
    
    def update_vectors_batch(self, enriched_chunks: List[Dict]) -> int:
        """Обновить векторы для батча чанков"""
        logger.info(f"Обновление векторов для {len(enriched_chunks)} чанков...")
        
        success_count = 0
        
        for chunk in enriched_chunks:
            try:
                # Генерация dense и sparse векторов
                embeddings = self.bge_model.encode(
                    [chunk['enriched_text']],
                    return_dense=True,
                    return_sparse=True,
                    return_colbert_vecs=False
                )
                
                dense_vector = embeddings['dense_vecs'][0]
                sparse_dict = embeddings['lexical_weights'][0]
                
                # Преобразование для Qdrant
                sparse_vector = {
                    "indices": [int(idx) for idx in sparse_dict.keys()],
                    "values": [float(val) for val in sparse_dict.values()]
                }
                
                # Обновление payload
                updated_payload = chunk['original_payload'].copy()
                updated_payload.update({
                    'section_context_added': True,
                    'sparse_uses_enriched_text': True,
                    'section_path': chunk.get('section_path', []),
                    'content_description': chunk.get('content_description', ''),
                    'expansion_ratio': chunk.get('expansion_ratio', 1.0),
                    'enriched_text_preview': chunk['enriched_text'][:500],
                    'llm_analyzed': True,
                    'enrichment_method': 'deepseek_chat_api',
                    'processed_at': time.strftime("%Y-%m-%d %H:%M:%S")
                })
                
                # Upsert в Qdrant
                from qdrant_client.models import PointStruct
                
                point = PointStruct(
                    id=int(chunk['chunk_id']),
                    vector={
                        "dense": dense_vector.tolist(),
                        "sparse": sparse_vector
                    },
                    payload=updated_payload
                )
                
                self.client.upsert(
                    collection_name=config.QDRANT_COLLECTION_NAME,
                    points=[point]
                )
                
                success_count += 1
                
            except Exception as e:
                logger.error(f"Ошибка обновления чанка {chunk['chunk_id']}: {e}")
                continue
        
        logger.info(f"Успешно обновлено {success_count}/{len(enriched_chunks)} чанков")
        return success_count
    
    def run_full_pipeline(self, max_chunks: int = None, batch_size: int = 50):
        """Запустить полный пайплайн обработки"""
        logger.info("🚀 ЗАПУСК ПОЛНОГО ПАЙПЛАЙНА ОБРАБОТКИ")
        
        start_time = time.time()
        
        # Получение необработанных чанков
        chunks = self.get_all_chunks(limit=max_chunks)
        
        if not chunks:
            logger.info("Нет необработанных чанков")
            return
        
        total_processed = 0
        total_updated = 0
        
        # Обработка батчами
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i+batch_size]
            logger.info(f"\n📦 Батч {i//batch_size + 1}/{(len(chunks)-1)//batch_size + 1}")
            
            # LLM обработка
            enriched = self.process_batch(batch)
            total_processed += len(enriched)
            
            # Обновление векторов
            updated = self.update_vectors_batch(enriched)
            total_updated += updated
            
            # Пауза между батчами
            if i + batch_size < len(chunks):
                time.sleep(2)  # Небольшая пауза для API
        
        elapsed = time.time() - start_time
        
        # Статистика
        logger.info(f"\n📊 ИТОГОВАЯ СТАТИСТИКА:")
        logger.info(f"Всего чанков: {len(chunks)}")
        logger.info(f"Обработано через LLM: {total_processed}")
        logger.info(f"Обновлено в Qdrant: {total_updated}")
        logger.info(f"Время выполнения: {elapsed:.1f} сек")
        logger.info(f"Средняя скорость: {total_updated/elapsed:.1f} чанков/сек" if elapsed > 0 else "")
        
        # Проверка результатов
        self.verify_results()
    
    def verify_results(self):
        """Проверить результаты обработки"""
        logger.info("\n🔍 ПРОВЕРКА РЕЗУЛЬТАТОВ")
        
        # Подсчет обработанных чанков
        count_response = self.client.count(
            collection_name=config.QDRANT_COLLECTION_NAME
        )
        total_count = count_response.count
        
        # Получить примеры обработанных
        points, _ = self.client.scroll(
            collection_name=config.QDRANT_COLLECTION_NAME,
            limit=5,
            with_payload=True,
            with_vectors=False
        )
        
        enriched_count = 0
        has_sparse = 0
        
        for point in points[:100]:  # Проверяем первые 100
            if point.payload.get('section_context_added'):
                enriched_count += 1
            if point.payload.get('sparse_uses_enriched_text'):
                has_sparse += 1
        
        logger.info(f"Всего чанков в базе: {total_count}")
        logger.info(f"С контекстом (из первых 100): {enriched_count}")
        logger.info(f"Со sparse векторами (из первых 100): {has_sparse}")
        
        # Сохранить отчет
        report = {
            'total_chunks': total_count,
            'enriched_sample': enriched_count,
            'sparse_sample': has_sparse,
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        with open('/Users/skynet/Desktop/pipeline_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info("📄 Отчет сохранен: /Users/skynet/Desktop/pipeline_report.json")

def main():
    """Главная функция"""
    import sys
    
    # Параметры
    max_chunks = None  # None = все чанки
    if len(sys.argv) > 1:
        max_chunks = int(sys.argv[1])
        logger.info(f"Ограничение: {max_chunks} чанков")
    
    processor = FullPipelineProcessor()
    processor.run_full_pipeline(max_chunks=max_chunks, batch_size=50)

if __name__ == "__main__":
    main()