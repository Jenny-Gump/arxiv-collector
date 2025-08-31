#!/usr/bin/env python3
"""
Получение детальной информации о коллекции Qdrant
"""

import json
from qdrant_client import QdrantClient
import config

def get_collection_info():
    """Get detailed Qdrant collection information"""
    
    # Connect to Qdrant
    client = QdrantClient(
        url=config.QDRANT_URL,
        api_key=config.QDRANT_API_KEY
    )
    
    results = {}
    
    # Get all collections
    collections = client.get_collections().collections
    print(f"📚 Доступные коллекции: {len(collections)}")
    for col in collections:
        print(f"   - {col.name}")
    
    # Focus on main collection
    collection_name = "arxiv_bge_m3"
    
    try:
        # Get collection info
        info = client.get_collection(collection_name)
        
        results["collection_name"] = collection_name
        results["status"] = str(info.status)
        results["points_count"] = info.points_count
        results["indexed_vectors_count"] = info.indexed_vectors_count if hasattr(info, 'indexed_vectors_count') else info.points_count
        
        # Vector configuration
        vectors_config = info.config.params.vectors
        results["vectors"] = {}
        
        if hasattr(vectors_config, 'size'):
            # Single vector
            results["vectors"]["dense"] = {
                "size": vectors_config.size,
                "distance": str(vectors_config.distance)
            }
        else:
            # Named vectors
            for name, vec_config in vectors_config.items():
                results["vectors"][name] = {
                    "size": vec_config.size,
                    "distance": str(vec_config.distance)
                }
        
        # Sparse vectors
        if hasattr(info.config.params, 'sparse_vectors'):
            results["sparse_vectors"] = {}
            for name, sparse_config in info.config.params.sparse_vectors.items():
                results["sparse_vectors"][name] = {
                    "index_type": "inverted",
                    "on_disk": getattr(sparse_config.index, 'on_disk', False)
                }
        
        # Payload schema
        payload_schema = {}
        if hasattr(info, 'payload_schema'):
            for field, field_info in info.payload_schema.items():
                payload_schema[field] = {
                    "data_type": str(field_info.data_type),
                    "indexed": field_info.points > 0,
                    "points": field_info.points
                }
        results["payload_schema"] = payload_schema
        
        # Get sample point to understand structure
        sample_points = client.scroll(
            collection_name=collection_name,
            limit=1,
            with_payload=True,
            with_vectors=False
        )[0]
        
        if sample_points:
            sample_payload = sample_points[0].payload
            results["payload_fields"] = list(sample_payload.keys())
            results["sample_payload_size"] = len(json.dumps(sample_payload))
        
        # Collection statistics
        results["statistics"] = {
            "total_points": info.points_count,
            "segments_count": getattr(info, 'segments_count', 'N/A'),
            "memory_usage_mb": round(info.points_count * 0.01, 2),  # Rough estimate
            "disk_usage_mb": round(info.points_count * 0.02, 2)  # Rough estimate
        }
        
        # Print formatted output
        print("\n" + "="*60)
        print("📊 ОПИСАНИЕ КОЛЛЕКЦИИ QDRANT")
        print("="*60)
        
        print(f"\n📦 Коллекция: {collection_name}")
        print(f"📈 Статус: {results['status']}")
        print(f"📊 Количество поинтов: {results['points_count']:,}")
        
        print("\n🔢 ИМЕНОВАННЫЕ ВЕКТОРЫ:")
        for vec_name, vec_info in results["vectors"].items():
            print(f"   • {vec_name}: {vec_info['size']}-D, {vec_info['distance']}")
        
        if results.get("sparse_vectors"):
            print("\n🔍 РАЗРЕЖЕННЫЕ ВЕКТОРЫ:")
            for sparse_name, sparse_info in results["sparse_vectors"].items():
                print(f"   • {sparse_name}: {sparse_info['index_type']} index")
        
        print("\n📋 PAYLOAD ИНДЕКСЫ:")
        indexed_fields = [f for f, info in payload_schema.items() if info['indexed']]
        for field in indexed_fields[:10]:  # Show first 10
            field_info = payload_schema[field]
            print(f"   • {field}: {field_info['data_type']} ({field_info['points']} points)")
        
        print("\n📊 СТАТИСТИКА:")
        print(f"   • Общее кол-во поинтов: {results['statistics']['total_points']:,}")
        print(f"   • Примерный размер в памяти: {results['statistics']['memory_usage_mb']} MB")
        print(f"   • Примерный размер на диске: {results['statistics']['disk_usage_mb']} MB")
        print(f"   • Средний размер payload: {results.get('sample_payload_size', 'N/A')} bytes")
        
        # Save to file
        with open('qdrant_collection_info.json', 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 Отчёт сохранён: qdrant_collection_info.json")
        
    except Exception as e:
        print(f"❌ Ошибка при получении информации о коллекции {collection_name}: {e}")
        print("Попробуем другую коллекцию...")
        
        # Try alternative collection
        for alt_collection in ["arxiv_bge_m3_test", "arxiv_papers_full", "arxiv_papers"]:
            try:
                info = client.get_collection(alt_collection)
                print(f"✅ Найдена коллекция: {alt_collection} с {info.points_count} поинтами")
                break
            except:
                continue
    
    return results

if __name__ == "__main__":
    get_collection_info()