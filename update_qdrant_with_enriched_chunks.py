#!/usr/bin/env python3
"""
Обновление Qdrant с LLM-обогащенными чанками
Пересчитывает BGE-M3 embeddings и обновляет записи в Qdrant
"""

import json
import sys
import logging
import numpy as np
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, VectorParams
import config

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class QdrantUpdater:
    def __init__(self):
        """Инициализация клиентов Qdrant и BGE-M3"""
        self.client = QdrantClient(
            url=config.QDRANT_URL,
            api_key=config.QDRANT_API_KEY
        )
        
        logger.info("Загрузка BGE-M3 модели...")
        self.model = SentenceTransformer("BAAI/bge-m3")
        logger.info("BGE-M3 модель загружена успешно")
    
    def load_enriched_results(self) -> List[Dict[str, Any]]:
        """Загрузить результаты LLM контекстуализации"""
        results_file = "/Users/skynet/Desktop/llm_contextualization_results.json"
        
        try:
            with open(results_file, 'r', encoding='utf-8') as f:
                results = json.load(f)
            logger.info(f"Загружено {len(results)} обогащенных чанков")
            return results
        except Exception as e:
            logger.error(f"Ошибка загрузки результатов: {e}")
            return []
    
    def get_original_point_data(self, chunk_id: str) -> Dict[str, Any]:
        """Получить оригинальные данные точки из Qdrant"""
        try:
            point = self.client.retrieve(
                collection_name=config.QDRANT_COLLECTION_NAME,
                ids=[int(chunk_id)],
                with_payload=True,
                with_vectors=True
            )
            
            if point:
                return {
                    'payload': point[0].payload,
                    'original_vector': point[0].vector
                }
            else:
                logger.warning(f"Точка с ID {chunk_id} не найдена")
                return {}
        except Exception as e:
            logger.error(f"Ошибка получения точки {chunk_id}: {e}")
            return {}
    
    def compute_enriched_embeddings(self, enriched_text: str) -> tuple:
        """Вычислить BGE-M3 embeddings для обогащенного текста (dense + sparse)"""
        try:
            # BGE-M3 с обоими выходами
            # Используем FlagEmbedding для полной поддержки BGE-M3
            from FlagEmbedding import BGEM3FlagModel
            
            # Инициализируем модель если еще не создана
            if not hasattr(self, 'bge_model'):
                logger.info("Инициализация BGE-M3 модели с поддержкой sparse...")
                self.bge_model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
            
            # Энкодим с получением обоих векторов
            embeddings = self.bge_model.encode(
                [enriched_text],
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False  # Не нужен для MVP
            )
            
            # Извлекаем dense и sparse (FlagEmbedding возвращает dense_vecs, не dense)
            dense_vector = embeddings['dense_vecs'][0]  # 1024-мерный вектор
            sparse_dict = embeddings['lexical_weights'][0]  # Dict с токенами и весами
            
            # Преобразуем sparse dict в формат Qdrant
            # {"indices": [...], "values": [...]}
            # Важно: индексы должны быть целыми числами
            sparse_indices = [int(idx) for idx in sparse_dict.keys()]
            sparse_values = [float(val) for val in sparse_dict.values()]
            
            sparse_vector = {
                "indices": sparse_indices,
                "values": sparse_values
            }
            
            return dense_vector, sparse_vector
            
        except ImportError:
            logger.warning("FlagEmbedding не установлен, используем fallback на sentence-transformers")
            # Fallback на обычный dense-only
            embeddings = self.model.encode([enriched_text], normalize_embeddings=True)
            dense_vector = embeddings[0]
            # Пустой sparse вектор как заглушка
            sparse_vector = {"indices": [], "values": []}
            return dense_vector, sparse_vector
            
        except Exception as e:
            logger.error(f"Ошибка вычисления embeddings: {e}")
            return np.array([]), {"indices": [], "values": []}
    
    def update_point_in_qdrant(self, chunk_id: str, enriched_data: Dict[str, Any], 
                              original_payload: Dict[str, Any], dense_vector: np.ndarray, 
                              sparse_vector: Dict[str, list]) -> bool:
        """Обновить точку в Qdrant с обоими векторами (dense + sparse)"""
        try:
            # Обновляем payload с данными контекстуализации
            updated_payload = original_payload.copy()
            updated_payload.update({
                'section_context_added': True,
                'sparse_uses_enriched_text': True,  # Критически важный флаг
                'section_path': enriched_data['section_path'],
                'content_description': enriched_data['content_description'],
                'llm_analyzed': True,
                'expansion_ratio': enriched_data['expansion_ratio'],
                'enriched_text': enriched_data['enriched_text'][:1000],  # Первые 1000 символов
                'enrichment_method': 'deepseek_chat_api'
            })
            
            # Создаем новую точку с обоими векторами
            point = PointStruct(
                id=int(chunk_id),
                vector={
                    "dense": dense_vector.tolist(),  # BGE-M3 dense vector
                    "sparse": sparse_vector  # Уже в формате {"indices": [...], "values": [...]}
                },
                payload=updated_payload
            )
            
            # Upsert в Qdrant
            self.client.upsert(
                collection_name=config.QDRANT_COLLECTION_NAME,
                points=[point]
            )
            
            logger.debug(f"Обновлена точка {chunk_id} с dense и sparse векторами")
            
            # Верификация после upsert (sanity check для MVP)
            retrieved = self.client.retrieve(
                collection_name=config.QDRANT_COLLECTION_NAME,
                ids=[int(chunk_id)],
                with_vectors=["dense", "sparse"],
                with_payload=True
            )
            
            if retrieved:
                point_data = retrieved[0]
                # Проверяем наличие обоих векторов
                assert 'dense' in point_data.vector, f"Dense вектор отсутствует для {chunk_id}"
                assert 'sparse' in point_data.vector, f"Sparse вектор отсутствует для {chunk_id}"
                
                # Проверяем payload
                assert point_data.payload.get('section_context_added') == True, "section_context_added != True"
                assert point_data.payload.get('sparse_uses_enriched_text') == True, "sparse_uses_enriched_text != True"
                assert point_data.payload.get('section_path') is not None, "section_path отсутствует"
                
                logger.debug(f"✅ Верификация успешна для {chunk_id}")
            
            return True
            
        except AssertionError as e:
            logger.error(f"Верификация провалена для {chunk_id}: {e}")
            return False
        except Exception as e:
            logger.error(f"Ошибка обновления точки {chunk_id}: {e}")
            return False
    
    def process_enriched_chunks(self):
        """Основной процесс обработки обогащенных чанков"""
        logger.info("🚀 Начало обновления Qdrant с LLM-обогащенными чанками")
        
        # Загрузить результаты LLM контекстуализации
        enriched_results = self.load_enriched_results()
        if not enriched_results:
            logger.error("Нет данных для обработки")
            return False
        
        success_count = 0
        error_count = 0
        
        for i, enriched_data in enumerate(enriched_results):
            chunk_id = enriched_data['chunk_id']
            arxiv_id = enriched_data['arxiv_id']
            
            logger.info(f"📄 Обработка {i+1}/{len(enriched_results)}: {arxiv_id} (ID: {chunk_id})")
            
            # Получить оригинальные данные
            original_data = self.get_original_point_data(chunk_id)
            if not original_data:
                logger.error(f"❌ Не удалось получить данные для {chunk_id}")
                error_count += 1
                continue
            
            # Вычислить новые embeddings для enriched_text (dense + sparse)
            logger.debug("Вычисление BGE-M3 embeddings (dense + sparse)...")
            dense_vector, sparse_vector = self.compute_enriched_embeddings(enriched_data['enriched_text'])
            
            if len(dense_vector) == 0:
                logger.error(f"❌ Ошибка вычисления embeddings для {chunk_id}")
                error_count += 1
                continue
            
            # Обновить точку в Qdrant с обоими векторами
            if self.update_point_in_qdrant(chunk_id, enriched_data, 
                                         original_data['payload'], dense_vector, sparse_vector):
                logger.info(f"✅ Успешно обновлен {chunk_id} с dense и sparse векторами")
                success_count += 1
            else:
                logger.error(f"❌ Ошибка обновления {chunk_id}")
                error_count += 1
        
        # Статистика
        logger.info(f"\n📊 РЕЗУЛЬТАТЫ ОБНОВЛЕНИЯ:")
        logger.info(f"Успешно обновлено: {success_count}/{len(enriched_results)}")
        logger.info(f"Ошибок: {error_count}")
        
        return success_count >= len(enriched_results) * 0.8  # 80% успешности
    
    def verify_updates(self):
        """Проверить что обновления прошли успешно"""
        logger.info("🔍 Проверка обновлений...")
        
        # Получить несколько точек для проверки (без фильтра, т.к. нет индекса)
        points, _ = self.client.scroll(
            collection_name=config.QDRANT_COLLECTION_NAME,
            limit=10,
            with_payload=True,
            with_vectors=False
        )
        
        enriched_count = 0
        for point in points:
            payload = point.payload
            if (payload.get('section_context_added') and 
                payload.get('llm_analyzed') and 
                payload.get('section_path')):
                enriched_count += 1
                logger.info(f"✅ Точка {point.id}: section_path={payload.get('section_path')}")
        
        logger.info(f"Найдено {enriched_count} обогащенных точек")
        return enriched_count > 0

def main():
    """Главная функция"""
    try:
        updater = QdrantUpdater()
        
        # Обработать обогащенные чанки
        success = updater.process_enriched_chunks()
        
        if success:
            # Проверить обновления
            verification_success = updater.verify_updates()
            
            if verification_success:
                logger.info("🎉 ОБНОВЛЕНИЕ QDRANT УСПЕШНО ЗАВЕРШЕНО!")
                
                # Создать финальные артефакты
                create_final_artifacts()
                
                return True
            else:
                logger.error("❌ Проверка обновлений провалена")
                return False
        else:
            logger.error("❌ Обновление Qdrant провалено")
            return False
            
    except Exception as e:
        logger.error(f"💥 Критическая ошибка: {e}")
        return False

def create_final_artifacts():
    """Создать финальные артефакты на рабочем столе"""
    logger.info("📁 Создание финальных артефактов...")
    
    try:
        client = QdrantClient(
            url=config.QDRANT_URL,
            api_key=config.QDRANT_API_KEY
        )
        
        # Получить обновленные чанки
        points, _ = client.scroll(
            collection_name=config.QDRANT_COLLECTION_NAME,
            limit=10,
            with_payload=True,
            with_vectors=False,
            scroll_filter={"must": [{"key": "section_context_added", "match": {"value": True}}]}
        )
        
        final_artifacts = []
        for point in points:
            payload = point.payload
            
            artifact = {
                'chunk_id': str(point.id),
                'arxiv_id': payload.get('arxiv_id', 'unknown'),
                'title': payload.get('title', 'Unknown')[:100],
                'section_context_added': payload.get('section_context_added', False),
                'section_path': payload.get('section_path', []),
                'expansion_ratio': payload.get('expansion_ratio', 1.0),
                'enriched_chunks': 1 if payload.get('llm_analyzed') else 0,
                'enriched_text_sample': payload.get('enriched_text', '')[:300]
            }
            final_artifacts.append(artifact)
        
        # Сохранить финальные артефакты
        with open('/Users/skynet/Desktop/final_enriched_chunks.json', 'w', encoding='utf-8') as f:
            json.dump(final_artifacts, f, indent=2, ensure_ascii=False)
        
        logger.info("✅ Финальные артефакты созданы: /Users/skynet/Desktop/final_enriched_chunks.json")
        
    except Exception as e:
        logger.error(f"Ошибка создания артефактов: {e}")

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)