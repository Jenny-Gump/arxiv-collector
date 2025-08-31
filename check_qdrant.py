#!/usr/bin/env python3
"""
Детальная проверка содержимого Qdrant базы данных
"""

import os
import sys
from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue
from dotenv import load_dotenv
import json

load_dotenv()

def check_qdrant_content():
    """Детальная проверка Qdrant коллекции"""
    
    print("=" * 80)
    print("ДЕТАЛЬНАЯ ПРОВЕРКА QDRANT")
    print("=" * 80)
    
    try:
        # Подключение к Qdrant
        client = QdrantClient(
            url=os.getenv('QDRANT_URL'),
            api_key=os.getenv('QDRANT_API_KEY')
        )
        
        collection_name = "arxiv_bge_m3"
        
        # 1. Общая информация о коллекции
        print("\n📊 ИНФОРМАЦИЯ О КОЛЛЕКЦИИ:")
        print("-" * 40)
        
        info = client.get_collection(collection_name)
        print(f"  Коллекция: {collection_name}")
        print(f"  Векторов: {info.points_count}")
        print(f"  Конфигурация векторов: {info.config.params.vectors}")
        
        # 2. Получить примеры векторов
        print("\n\n📦 ПРИМЕРЫ ВЕКТОРОВ:")
        print("-" * 40)
        
        # Scroll через коллекцию для получения примеров
        points, _ = client.scroll(
            collection_name=collection_name,
            limit=5
        )
        
        for i, point in enumerate(points, 1):
            print(f"\n  {i}. Point ID: {point.id}")
            
            # Проверяем payload
            if point.payload:
                print(f"     ArXiv ID: {point.payload.get('arxiv_id', 'N/A')}")
                print(f"     Chunk Index: {point.payload.get('chunk_index', 'N/A')}")
                print(f"     Title: {point.payload.get('title', 'N/A')[:60]}...")
                
                # Проверяем наличие enriched_text
                enriched = point.payload.get('enriched_text', '')
                original = point.payload.get('original_chunk', '')
                
                if enriched:
                    print(f"     Enriched Text Length: {len(enriched)} chars")
                    print(f"     Original Chunk Length: {len(original)} chars")
                    if original:
                        expansion = len(enriched) / len(original)
                        print(f"     Expansion Ratio: {expansion:.2f}x")
                else:
                    print(f"     ⚠️ NO ENRICHED TEXT!")
            
            # Проверяем векторы
            if hasattr(point.vector, 'dense'):
                print(f"     Dense Vector: {len(point.vector['dense'])} dims")
            if hasattr(point.vector, 'sparse'):
                print(f"     Sparse Vector: present")
        
        # 3. Анализ уникальных статей
        print("\n\n📄 АНАЛИЗ СТАТЕЙ В QDRANT:")
        print("-" * 40)
        
        # Получаем все точки для анализа
        all_points, _ = client.scroll(
            collection_name=collection_name,
            limit=1000,
            with_payload=True,
            with_vectors=False
        )
        
        papers_data = {}
        for point in all_points:
            if point.payload:
                arxiv_id = point.payload.get('arxiv_id', 'unknown')
                if arxiv_id not in papers_data:
                    papers_data[arxiv_id] = {
                        'title': point.payload.get('title', 'N/A'),
                        'chunks': 0,
                        'has_enriched': False
                    }
                papers_data[arxiv_id]['chunks'] += 1
                if point.payload.get('enriched_text'):
                    papers_data[arxiv_id]['has_enriched'] = True
        
        print(f"  Уникальных статей: {len(papers_data)}")
        print(f"  Всего чанков: {len(all_points)}")
        print(f"  Среднее чанков на статью: {len(all_points) / len(papers_data):.1f}")
        
        # Показать первые 5 статей
        print("\n  Первые 5 статей:")
        for i, (arxiv_id, data) in enumerate(list(papers_data.items())[:5], 1):
            print(f"\n  {i}. {arxiv_id}")
            print(f"     Title: {data['title'][:50]}...")
            print(f"     Chunks: {data['chunks']}")
            print(f"     Has Enriched: {'✅' if data['has_enriched'] else '❌'}")
        
        # 4. Проверка проблем
        print("\n\n⚠️ ПРОВЕРКА ПРОБЛЕМ:")
        print("-" * 40)
        
        # Проверка векторов без enriched_text
        no_enriched_count = 0
        missing_fields = []
        
        for point in all_points:
            if point.payload:
                if not point.payload.get('enriched_text'):
                    no_enriched_count += 1
                
                # Проверяем обязательные поля
                required_fields = ['arxiv_id', 'chunk_index', 'title', 'abstract']
                for field in required_fields:
                    if field not in point.payload:
                        missing_fields.append((point.id, field))
        
        if no_enriched_count > 0:
            print(f"  ❌ Векторов без enriched_text: {no_enriched_count}/{len(all_points)}")
        else:
            print(f"  ✅ Все векторы имеют enriched_text")
        
        if missing_fields:
            print(f"  ❌ Векторов с отсутствующими полями: {len(missing_fields)}")
            for point_id, field in missing_fields[:5]:
                print(f"     Point {point_id}: missing '{field}'")
        else:
            print(f"  ✅ Все векторы имеют обязательные поля")
        
        # 5. Проверка размерности векторов
        print("\n\n🔢 ПРОВЕРКА ВЕКТОРОВ:")
        print("-" * 40)
        
        sample_point = points[0] if points else None
        if sample_point and sample_point.vector:
            if 'dense' in sample_point.vector:
                print(f"  Dense vector dimensions: {len(sample_point.vector['dense'])}")
                if len(sample_point.vector['dense']) != 1024:
                    print(f"     ❌ Неправильная размерность (ожидается 1024)")
                else:
                    print(f"     ✅ Правильная размерность BGE-M3")
            
            if 'sparse' in sample_point.vector:
                print(f"  ✅ Sparse vectors present")
        
        # 6. Сравнение с PostgreSQL
        print("\n\n🔄 РАСХОЖДЕНИЯ С POSTGRESQL:")
        print("-" * 40)
        
        print(f"  PostgreSQL papers: 25")
        print(f"  PostgreSQL chunks: 160")
        print(f"  Qdrant points: {info.points_count}")
        
        if info.points_count != 160:
            print(f"  ❌ Количество не совпадает!")
            print(f"     Разница: {160 - info.points_count} чанков")
        else:
            print(f"  ✅ Количество совпадает")
        
        print("\n" + "=" * 80)
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    check_qdrant_content()