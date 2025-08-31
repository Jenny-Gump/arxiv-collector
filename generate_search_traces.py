#!/usr/bin/env python3
"""
Генерация трейсов гибридного поиска с RRF fusion
MVP версия для проверки enriched chunks
"""

import json
import time
import logging
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.models import SparseVector, NamedSparseVector
import config
import numpy as np

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SearchTraceGenerator:
    def __init__(self):
        """Инициализация клиента и модели"""
        self.client = QdrantClient(
            url=config.QDRANT_URL,
            api_key=config.QDRANT_API_KEY
        )
        
        # Попробуем использовать FlagEmbedding для полной поддержки
        try:
            from FlagEmbedding import BGEM3FlagModel
            logger.info("Использование FlagEmbedding BGE-M3...")
            self.model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
            self.use_flag = True
        except ImportError:
            logger.warning("FlagEmbedding не установлен, используем sentence-transformers")
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("BAAI/bge-m3")
            self.use_flag = False
    
    def encode_query(self, query: str) -> tuple:
        """Энкодить запрос в dense и sparse векторы"""
        if self.use_flag:
            embeddings = self.model.encode(
                [query],
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False
            )
            
            dense_vector = embeddings['dense_vecs'][0]  # FlagEmbedding uses 'dense_vecs'
            sparse_dict = embeddings['lexical_weights'][0]
            
            # Преобразуем в формат Qdrant (индексы должны быть int)
            sparse_vector = {
                "indices": [int(idx) for idx in sparse_dict.keys()],
                "values": [float(val) for val in sparse_dict.values()]
            }
        else:
            # Fallback - только dense
            dense_vector = self.model.encode([query], normalize_embeddings=True)[0]
            sparse_vector = {"indices": [], "values": []}
        
        return dense_vector, sparse_vector
    
    def rrf_fusion(self, dense_results: List, sparse_results: List, k: int = 60) -> List[Dict]:
        """
        Reciprocal Rank Fusion (RRF) - простой метод без весов для MVP
        
        Score = Σ 1/(k + rank_i)
        где k=60 - стандартная константа
        """
        fusion_scores = {}
        
        # Обработка dense результатов
        for rank, result in enumerate(dense_results):
            doc_id = result.id
            rrf_score = 1.0 / (k + rank + 1)
            fusion_scores[doc_id] = fusion_scores.get(doc_id, 0) + rrf_score
        
        # Обработка sparse результатов
        for rank, result in enumerate(sparse_results):
            doc_id = result.id
            rrf_score = 1.0 / (k + rank + 1)
            fusion_scores[doc_id] = fusion_scores.get(doc_id, 0) + rrf_score
        
        # Сортировка по RRF score
        sorted_results = sorted(fusion_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Получение полных данных для топ результатов
        top_ids = [doc_id for doc_id, _ in sorted_results[:10]]
        
        if top_ids:
            retrieved = self.client.retrieve(
                collection_name=config.QDRANT_COLLECTION_NAME,
                ids=top_ids,
                with_payload=True
            )
            
            # Добавляем RRF score к результатам
            results_with_scores = []
            for point in retrieved:
                rrf_score = fusion_scores.get(point.id, 0)
                results_with_scores.append({
                    'id': point.id,
                    'score': rrf_score,
                    'payload': point.payload
                })
            
            # Сортируем по RRF score
            results_with_scores.sort(key=lambda x: x['score'], reverse=True)
            return results_with_scores
        
        return []
    
    def generate_trace(self, query: str) -> Dict[str, Any]:
        """Генерация одного трейса поиска"""
        logger.info(f"Генерация трейса для запроса: '{query}'")
        
        # Энкодинг запроса
        start_encode = time.time()
        dense_vector, sparse_vector = self.encode_query(query)
        encode_ms = (time.time() - start_encode) * 1000
        
        # Dense поиск
        start_dense = time.time()
        dense_results = self.client.search(
            collection_name=config.QDRANT_COLLECTION_NAME,
            query_vector=("dense", dense_vector.tolist()),
            limit=10
        )
        dense_ms = (time.time() - start_dense) * 1000
        
        # Sparse поиск
        start_sparse = time.time()
        if sparse_vector['indices']:  # Если есть sparse вектор
            # Создаем SparseVector объект для Qdrant
            sparse_vec = SparseVector(
                indices=sparse_vector['indices'],
                values=sparse_vector['values']
            )
            sparse_results = self.client.search(
                collection_name=config.QDRANT_COLLECTION_NAME,
                query_vector=NamedSparseVector(name="sparse", vector=sparse_vec),
                limit=10
            )
        else:
            sparse_results = []
        sparse_ms = (time.time() - start_sparse) * 1000
        
        # RRF fusion
        start_fusion = time.time()
        hybrid_results = self.rrf_fusion(dense_results, sparse_results)
        fusion_ms = (time.time() - start_fusion) * 1000
        
        # Подсчет enriched_chunks
        enriched_count = sum(
            1 for r in hybrid_results 
            if r['payload'].get('section_context_added') == True
        )
        
        # Формирование трейса
        trace = {
            "query": query,
            "dense_topK": [
                {
                    "id": r.id,
                    "score": r.score,
                    "has_context": r.payload.get('section_context_added', False)
                } for r in dense_results[:5]
            ],
            "sparse_topK": [
                {
                    "id": r.id,
                    "score": r.score,
                    "has_context": r.payload.get('section_context_added', False)
                } for r in sparse_results[:5]
            ] if sparse_results else [],
            "fusion": {
                "method": "RRF",
                "k_parameter": 60
            },
            "hybrid_topK": [
                {
                    "id": r['id'],
                    "rrf_score": r['score'],
                    "section_path": r['payload'].get('section_path', []),
                    "expansion_ratio": r['payload'].get('expansion_ratio', 1.0),
                    "section_context_added": r['payload'].get('section_context_added', False),
                    "sparse_uses_enriched_text": r['payload'].get('sparse_uses_enriched_text', False)
                } for r in hybrid_results[:5]
            ],
            "metrics": {
                "encode_ms": round(encode_ms, 2),
                "dense_search_ms": round(dense_ms, 2),
                "sparse_search_ms": round(sparse_ms, 2),
                "fusion_ms": round(fusion_ms, 2),
                "total_search_ms": round(dense_ms + sparse_ms + fusion_ms, 2)
            },
            "enriched_chunks": enriched_count,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        return trace
    
    def run(self):
        """Запуск генерации трейсов"""
        # 3 осмысленных запроса для MVP
        queries = [
            "neural network architectures for computer vision",
            "machine learning optimization algorithms",
            "deep learning transformers attention mechanisms"
        ]
        
        all_traces = []
        
        for i, query in enumerate(queries, 1):
            logger.info(f"\n📍 Трейс {i}/3")
            trace = self.generate_trace(query)
            all_traces.append(trace)
            
            # Вывод статистики
            logger.info(f"✅ Dense результатов: {len(trace['dense_topK'])}")
            logger.info(f"✅ Sparse результатов: {len(trace['sparse_topK'])}")
            logger.info(f"✅ Hybrid результатов: {len(trace['hybrid_topK'])}")
            logger.info(f"✅ Enriched chunks: {trace['enriched_chunks']}")
            logger.info(f"⏱️ Общее время поиска: {trace['metrics']['total_search_ms']:.2f} ms")
        
        # Сохранение трейсов
        output_file = "/Users/skynet/Desktop/search_traces.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_traces, f, indent=2, ensure_ascii=False)
        
        logger.info(f"\n💾 Трейсы сохранены: {output_file}")
        
        # Итоговая статистика
        total_enriched = sum(t['enriched_chunks'] for t in all_traces)
        avg_search_time = sum(t['metrics']['total_search_ms'] for t in all_traces) / len(all_traces)
        
        print(f"\n📊 ИТОГОВАЯ СТАТИСТИКА:")
        print(f"Сгенерировано трейсов: {len(all_traces)}")
        print(f"Всего enriched_chunks: {total_enriched}")
        print(f"Среднее время поиска: {avg_search_time:.2f} ms")
        print(f"RRF fusion method: используется для всех")
        
        # Проверка критерия enriched_chunks > 0
        if all(t['enriched_chunks'] > 0 for t in all_traces):
            print("✅ Все трейсы имеют enriched_chunks > 0")
        else:
            print("⚠️ Не все трейсы имеют enriched_chunks > 0")
        
        return all_traces

if __name__ == "__main__":
    generator = SearchTraceGenerator()
    traces = generator.run()
    
    # Проверка критериев MVP
    success = all(t['enriched_chunks'] > 0 for t in traces)
    if success:
        print("\n🎉 MVP КРИТЕРИИ ВЫПОЛНЕНЫ!")
    else:
        print("\n⚠️ Требуется доработка - не все трейсы имеют enriched_chunks > 0")