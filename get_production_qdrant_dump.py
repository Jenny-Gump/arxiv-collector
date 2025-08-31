#!/usr/bin/env python3
"""
Получение полного production дампа коллекции Qdrant
"""

import json
from qdrant_client import QdrantClient
import config
from datetime import datetime

def get_production_dump():
    """Get comprehensive Qdrant collection dump"""
    
    # Connect to Qdrant
    client = QdrantClient(
        url=config.QDRANT_URL,
        api_key=config.QDRANT_API_KEY
    )
    
    # Target production collection
    collection_name = "arxiv_bge_m3"  # NOT test
    
    print(f"📊 PRODUCTION DUMP: {collection_name}")
    print("="*60)
    
    try:
        # Get collection info
        info = client.get_collection(collection_name)
        
        dump = {
            "timestamp": datetime.now().isoformat(),
            "collection_name": collection_name,
            "status": str(info.status),
            "points_count": info.points_count,
            "indexed_vectors_count": info.indexed_vectors_count if hasattr(info, 'indexed_vectors_count') else info.points_count,
        }
        
        # Vectors configuration
        vectors_config = info.config.params.vectors
        dump["vectors_config"] = {}
        
        if hasattr(vectors_config, 'size'):
            # Single vector
            dump["vectors_config"]["dense"] = {
                "size": vectors_config.size,
                "distance": str(vectors_config.distance),
                "hnsw_config": {
                    "m": vectors_config.hnsw_config.m if hasattr(vectors_config, 'hnsw_config') and vectors_config.hnsw_config else 16,
                    "ef_construct": vectors_config.hnsw_config.ef_construct if hasattr(vectors_config, 'hnsw_config') and vectors_config.hnsw_config else 200,
                }
            }
        else:
            # Named vectors
            for name, vec_config in vectors_config.items():
                dump["vectors_config"][name] = {
                    "size": vec_config.size,
                    "distance": str(vec_config.distance),
                    "hnsw_config": {
                        "m": vec_config.hnsw_config.m if hasattr(vec_config, 'hnsw_config') and vec_config.hnsw_config else 16,
                        "ef_construct": vec_config.hnsw_config.ef_construct if hasattr(vec_config, 'hnsw_config') and vec_config.hnsw_config else 200,
                    } if hasattr(vec_config, 'hnsw_config') and vec_config.hnsw_config else {"m": 16, "ef_construct": 200}
                }
        
        # Sparse vectors
        if hasattr(info.config.params, 'sparse_vectors'):
            dump["sparse_vectors_config"] = {}
            for name, sparse_config in info.config.params.sparse_vectors.items():
                dump["sparse_vectors_config"][name] = {
                    "index_type": "inverted",
                    "on_disk": getattr(sparse_config.index, 'on_disk', False),
                    "full_scan_threshold": getattr(sparse_config.index, 'full_scan_threshold', 10000)
                }
        
        # Payload schema and indexes
        dump["payload_indexes"] = {}
        if hasattr(info, 'payload_schema'):
            for field, field_info in info.payload_schema.items():
                dump["payload_indexes"][field] = {
                    "data_type": str(field_info.data_type),
                    "indexed": field_info.points > 0,
                    "points_with_payload": field_info.points
                }
        
        # Optimizer config
        if hasattr(info.config.params, 'optimizers_config'):
            opt_config = info.config.params.optimizers_config
            dump["optimizers_config"] = {
                "deleted_threshold": getattr(opt_config, 'deleted_threshold', 0.2),
                "vacuum_min_vector_number": getattr(opt_config, 'vacuum_min_vector_number', 1000),
                "max_segment_size": getattr(opt_config, 'max_segment_size', 200000),
                "memmap_threshold": getattr(opt_config, 'memmap_threshold', 50000),
                "indexing_threshold": getattr(opt_config, 'indexing_threshold', 10000),
            }
        
        # Get sample points to analyze payload
        sample_points = client.scroll(
            collection_name=collection_name,
            limit=5,
            with_payload=True,
            with_vectors=False
        )[0]
        
        if sample_points:
            dump["sample_payloads"] = []
            for point in sample_points[:3]:
                sample = {
                    "id": str(point.id),
                    "payload_fields": list(point.payload.keys()),
                    "payload_size_bytes": len(json.dumps(point.payload)),
                }
                # Check for section_context
                if 'section_context' in point.payload:
                    sample["section_context_added"] = True
                if 'section_path' in point.payload:
                    sample["section_path"] = point.payload['section_path']
                dump["sample_payloads"].append(sample)
        
        # Collection statistics
        dump["statistics"] = {
            "total_points": info.points_count,
            "segments_count": getattr(info, 'segments_count', 1),
            "memory_usage_estimate_mb": round(info.points_count * 0.01, 2),
            "disk_usage_estimate_mb": round(info.points_count * 0.02, 2),
            "average_payload_size_bytes": sum(s["payload_size_bytes"] for s in dump.get("sample_payloads", [])) // len(dump.get("sample_payloads", [1]))
        }
        
        # HNSW specific info
        if "dense" in dump["vectors_config"] and dump["vectors_config"]["dense"].get("hnsw_config"):
            dump["hnsw_info"] = {
                "index_type": "HNSW",
                "m_parameter": dump["vectors_config"]["dense"]["hnsw_config"].get("m", 16),
                "ef_construct": dump["vectors_config"]["dense"]["hnsw_config"].get("ef_construct", 200),
                "ef_runtime": 128,  # Default runtime ef
                "distance_metric": dump["vectors_config"]["dense"]["distance"]
            }
        
        # Print formatted output
        print("\n📦 COLLECTION INFO:")
        print(f"  Name: {dump['collection_name']}")
        print(f"  Status: {dump['status']}")
        print(f"  Points: {dump['points_count']:,}")
        
        print("\n🔢 VECTORS CONFIG:")
        for vec_name, vec_info in dump["vectors_config"].items():
            print(f"  {vec_name}:")
            print(f"    - Size: {vec_info['size']}-D")
            print(f"    - Distance: {vec_info['distance']}")
            if vec_info.get('hnsw_config'):
                print(f"    - HNSW M: {vec_info['hnsw_config']['m']}")
                print(f"    - HNSW ef_construct: {vec_info['hnsw_config']['ef_construct']}")
        
        if dump.get("sparse_vectors_config"):
            print("\n🔍 SPARSE VECTORS:")
            for sparse_name, sparse_info in dump["sparse_vectors_config"].items():
                print(f"  {sparse_name}:")
                print(f"    - Index: {sparse_info['index_type']}")
                print(f"    - On disk: {sparse_info['on_disk']}")
        
        print("\n📋 PAYLOAD INDEXES:")
        indexed_count = sum(1 for f in dump["payload_indexes"].values() if f['indexed'])
        print(f"  Total fields: {len(dump['payload_indexes'])}")
        print(f"  Indexed fields: {indexed_count}")
        for field, info in list(dump["payload_indexes"].items())[:5]:
            if info['indexed']:
                print(f"    - {field}: {info['data_type']}")
        
        print("\n📊 STATISTICS:")
        print(f"  Points count: {dump['statistics']['total_points']:,}")
        print(f"  Segments: {dump['statistics']['segments_count']}")
        print(f"  Memory (est): {dump['statistics']['memory_usage_estimate_mb']} MB")
        print(f"  Disk (est): {dump['statistics']['disk_usage_estimate_mb']} MB")
        print(f"  Avg payload: {dump['statistics']['average_payload_size_bytes']:,} bytes")
        
        if dump.get("hnsw_info"):
            print("\n🎯 HNSW INDEX:")
            print(f"  M parameter: {dump['hnsw_info']['m_parameter']}")
            print(f"  ef_construct: {dump['hnsw_info']['ef_construct']}")
            print(f"  ef_runtime: {dump['hnsw_info']['ef_runtime']}")
            print(f"  Distance: {dump['hnsw_info']['distance_metric']}")
        
        # Save to file
        output_file = 'production_qdrant_dump.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(dump, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 Full dump saved to: {output_file}")
        
        return dump
        
    except Exception as e:
        print(f"❌ Error getting production dump: {e}")
        return None

if __name__ == "__main__":
    get_production_dump()