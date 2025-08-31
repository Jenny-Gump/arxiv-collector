#!/usr/bin/env python3
"""
Создание финальных артефактов с контекстуализацией
"""

import json
import logging
from qdrant_client import QdrantClient
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_final_artifacts():
    """Создать финальные артефакты контекстуализации"""
    
    client = QdrantClient(
        url=config.QDRANT_URL,
        api_key=config.QDRANT_API_KEY
    )
    
    logger.info("Получение обновленных чанков из Qdrant...")
    
    # Получить чанки с нашими обновленными ID
    enriched_ids = [
        4199414338201015, 7662330081092188, 13506413374371479, 18027771053225030,
        18327923948097684, 21256379181332615, 32244806201797400, 35088418386624017,
        37887056023087020, 42331473311185584
    ]
    
    points = client.retrieve(
        collection_name=config.QDRANT_COLLECTION_NAME,
        ids=enriched_ids,
        with_payload=True,
        with_vectors=False
    )
    
    final_artifacts = []
    
    for point in points:
        payload = point.payload
        
        artifact = {
            'chunk_id': str(point.id),
            'arxiv_id': payload.get('arxiv_id', 'unknown'),
            'title': payload.get('title', 'Unknown')[:100] + "...",
            'section_context_added': payload.get('section_context_added', False),
            'section_path': payload.get('section_path', []),
            'expansion_ratio': payload.get('expansion_ratio', 1.0),
            'enriched_chunks': 1 if payload.get('llm_analyzed') else 0,
            'llm_analyzed': payload.get('llm_analyzed', False),
            'content_description': payload.get('content_description', ''),
            'enrichment_method': payload.get('enrichment_method', 'unknown'),
            'enriched_text_sample': payload.get('enriched_text', '')[:300] + "..."
        }
        final_artifacts.append(artifact)
    
    # Сохранить на рабочий стол
    output_file = '/Users/skynet/Desktop/final_enriched_chunks.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(final_artifacts, f, indent=2, ensure_ascii=False)
    
    logger.info(f"✅ Финальные артефакты созданы: {output_file}")
    
    # Статистика
    enriched_count = sum(1 for a in final_artifacts if a['section_context_added'])
    avg_expansion = sum(a['expansion_ratio'] for a in final_artifacts) / len(final_artifacts)
    
    print(f"\n📊 ФИНАЛЬНАЯ СТАТИСТИКА:")
    print(f"Всего обработано чанков: {len(final_artifacts)}")
    print(f"С контекстуализацией: {enriched_count}/{len(final_artifacts)}")
    print(f"Средний expansion ratio: {avg_expansion:.2f}")
    print(f"LLM анализ: {sum(1 for a in final_artifacts if a['llm_analyzed'])}")
    print(f"Файл артефактов: {output_file}")
    
    return len(final_artifacts) >= 10

if __name__ == "__main__":
    success = create_final_artifacts()
    print(f"\n{'🎉 УСПЕХ!' if success else '❌ ОШИБКА!'}")