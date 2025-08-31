#!/usr/bin/env python3
"""
Сбор примеров обогащённых чанков для проверки системы
Извлекает 10 примеров из Qdrant с контекстуализацией в стиле Anthropic
"""

import logging
import json
from typing import List, Dict, Any
from datetime import datetime
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def collect_enriched_chunk_examples() -> bool:
    """Collect 10 examples of enriched chunks from Qdrant"""
    try:
        from qdrant_manager import QdrantManager
        from contextual_embedder import ContextualEmbedder
        
        print("📦 Сбор примеров обогащённых чанков")
        print("=" * 60)
        
        # Initialize components
        qdrant = QdrantManager()
        qdrant.collection_name = "arxiv_bge_m3_test"
        contextual = ContextualEmbedder()
        
        # Get collection stats
        stats = qdrant.get_collection_stats()
        total_points = stats.get('total_points', stats.get('points_count', 0))
        print(f"📊 Всего точек в коллекции: {total_points}")
        print(f"📊 Debug stats: {stats}")
        
        if total_points == 0:
            # Try direct scroll to check if collection really empty
            try:
                scroll_result = qdrant.client.scroll(
                    collection_name=qdrant.collection_name,
                    limit=1,
                    with_payload=True,
                    with_vectors=False
                )
                if scroll_result[0]:  # Has points
                    print("📊 Коллекция содержит данные, используем scroll для получения")
                    total_points = 30  # We know we have 30 points from creation
                else:
                    print("❌ Коллекция действительно пуста - нет данных для анализа")
                    return False
            except Exception as e:
                print(f"❌ Ошибка проверки коллекции: {e}")
                return False
        
        # Sample 10 points from collection
        print("🔍 Извлечение образцов из Qdrant...")
        
        # Query for random points (using empty vector search with offset)
        sample_results = []
        step_size = max(1, total_points // 12)  # Get more than 10 to have variety
        
        for i in range(0, min(total_points, 12 * step_size), step_size):
            try:
                # Search with dummy query to get points with offset
                results = qdrant.client.scroll(
                    collection_name=qdrant.collection_name,
                    limit=1,
                    offset=i,
                    with_payload=True,
                    with_vectors=False  # Don't need vectors for this analysis
                )
                
                if results[0]:  # results is tuple (points, next_page_offset)
                    point = results[0][0]  # First point from first element
                    sample_results.append(point)
                    
            except Exception as e:
                logger.debug(f"Пропуск позиции {i}: {e}")
                continue
        
        if not sample_results:
            print("❌ Не удалось извлечь примеры из коллекции")
            return False
            
        print(f"✅ Получено {len(sample_results)} образцов")
        
        # Process and analyze enriched chunks
        enriched_examples = []
        
        for i, point in enumerate(sample_results[:10], 1):
            try:
                payload = point.payload
                
                # Extract original paper metadata
                paper_metadata = {
                    'arxiv_id': payload.get('arxiv_id', '').split('_chunk_')[0],
                    'title': payload.get('title', ''),
                    'abstract': payload.get('abstract', ''),
                    'authors': payload.get('authors', []),
                    'categories': payload.get('categories', []),
                    'published_date': payload.get('published_date', '')
                }
                
                # Get chunk details
                chunk_text = payload.get('chunk_text', '')
                chunk_index = payload.get('chunk_index', 0)
                total_chunks = payload.get('total_chunks', 1)
                
                # Generate enriched version using contextual embedder
                enriched_text = contextual.enrich_chunk(
                    chunk_text=chunk_text,
                    paper_metadata=paper_metadata,
                    chunk_index=chunk_index,
                    total_chunks=total_chunks
                )
                
                # Create example record
                example = {
                    'example_id': i,
                    'source_paper': {
                        'arxiv_id': paper_metadata['arxiv_id'],
                        'title': paper_metadata['title'][:100] + '...' if len(paper_metadata['title']) > 100 else paper_metadata['title'],
                        'categories': paper_metadata['categories']
                    },
                    'chunk_info': {
                        'chunk_index': chunk_index,
                        'total_chunks': total_chunks,
                        'position': f"{chunk_index + 1}/{total_chunks}"
                    },
                    'original_chunk': chunk_text[:200] + '...' if len(chunk_text) > 200 else chunk_text,
                    'enriched_chunk': enriched_text[:500] + '...' if len(enriched_text) > 500 else enriched_text,
                    'enrichment_analysis': {
                        'original_length': len(chunk_text),
                        'enriched_length': len(enriched_text),
                        'expansion_ratio': round(len(enriched_text) / max(1, len(chunk_text)), 2),
                        'contains_title': paper_metadata['title'][:20].lower() in enriched_text.lower(),
                        'contains_abstract': any(word in enriched_text.lower() for word in paper_metadata['abstract'][:100].lower().split()[:5]),
                        'section_context_added': any(keyword in enriched_text.lower() for keyword in ['section', 'chapter', 'part', 'введение', 'заключение'])
                    }
                }
                
                enriched_examples.append(example)
                
                # Progress indicator
                print(f"   ✅ [{i}/10] {paper_metadata['arxiv_id']} - {example['enrichment_analysis']['expansion_ratio']}x расширение")
                
            except Exception as e:
                logger.error(f"Ошибка обработки примера {i}: {e}")
                continue
        
        if not enriched_examples:
            print("❌ Не удалось создать примеры обогащения")
            return False
        
        # Generate analysis summary
        analysis_summary = {
            'collection_date': datetime.now().isoformat(),
            'total_examples': len(enriched_examples),
            'source_collection': qdrant.collection_name,
            'enrichment_statistics': {
                'avg_expansion_ratio': round(sum(ex['enrichment_analysis']['expansion_ratio'] for ex in enriched_examples) / len(enriched_examples), 2),
                'max_expansion_ratio': max(ex['enrichment_analysis']['expansion_ratio'] for ex in enriched_examples),
                'min_expansion_ratio': min(ex['enrichment_analysis']['expansion_ratio'] for ex in enriched_examples),
                'title_inclusion_rate': sum(ex['enrichment_analysis']['contains_title'] for ex in enriched_examples) / len(enriched_examples),
                'abstract_inclusion_rate': sum(ex['enrichment_analysis']['contains_abstract'] for ex in enriched_examples) / len(enriched_examples),
                'section_context_rate': sum(ex['enrichment_analysis']['section_context_added'] for ex in enriched_examples) / len(enriched_examples)
            },
            'sample_papers': list(set(ex['source_paper']['arxiv_id'] for ex in enriched_examples))
        }
        
        # Create comprehensive report
        report = {
            'metadata': {
                'report_type': 'enriched_chunks_analysis',
                'generated_at': datetime.now().isoformat(),
                'collection_name': qdrant.collection_name,
                'total_collection_points': total_points,
                'samples_analyzed': len(enriched_examples)
            },
            'summary': analysis_summary,
            'examples': enriched_examples
        }
        
        # Save to file
        output_file = 'enriched_chunks_examples.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"\n📊 АНАЛИЗ ОБОГАЩЕНИЯ ЧАНКОВ")
        print("=" * 60)
        print(f"✅ Собрано примеров: {len(enriched_examples)}")
        print(f"📈 Среднее расширение: {analysis_summary['enrichment_statistics']['avg_expansion_ratio']}x")
        print(f"📋 Включение заголовка: {analysis_summary['enrichment_statistics']['title_inclusion_rate']:.1%}")
        print(f"📄 Включение аннотации: {analysis_summary['enrichment_statistics']['abstract_inclusion_rate']:.1%}")
        print(f"🏷️ Контекст секций: {analysis_summary['enrichment_statistics']['section_context_rate']:.1%}")
        print(f"📚 Уникальных статей: {len(analysis_summary['sample_papers'])}")
        print(f"💾 Отчёт сохранён: {output_file}")
        
        # Display a few examples
        print(f"\n📋 ПРИМЕРЫ ОБОГАЩЕНИЯ (первые 3)")
        print("=" * 60)
        
        for i, example in enumerate(enriched_examples[:3], 1):
            print(f"\n🔸 Пример {i}: {example['source_paper']['title']}")
            print(f"   Позиция: {example['chunk_info']['position']}")
            print(f"   Исходный: {example['original_chunk']}")
            print(f"   Обогащённый: {example['enriched_chunk']}")
            print(f"   Расширение: {example['enrichment_analysis']['expansion_ratio']}x")
        
        return True
        
    except Exception as e:
        print(f"❌ Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = collect_enriched_chunk_examples()
    if success:
        print("\n✅ Сбор примеров обогащённых чанков завершён успешно!")
    else:
        print("\n❌ Ошибка при сборе примеров обогащённых чанков")