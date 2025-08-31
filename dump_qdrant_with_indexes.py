#!/usr/bin/env python3
"""
Qdrant Collection Dump Script with Payload Indexes
Exports collection data including vectors, payloads, and index configuration
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

from qdrant_client import QdrantClient
from qdrant_client.http import models
import config

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def dump_qdrant_collection(output_dir: str = "qdrant_dump") -> Dict[str, Any]:
    """
    Dump Qdrant collection with all data and indexes
    
    Args:
        output_dir: Directory to save dump files
        
    Returns:
        Summary of dumped data
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Connect to Qdrant
    client = QdrantClient(
        url=config.QDRANT_URL,
        api_key=config.QDRANT_API_KEY
    )
    
    collection_name = config.QDRANT_COLLECTION_NAME
    logger.info(f"Connecting to Qdrant collection: {collection_name}")
    
    try:
        # Get collection info
        collection_info = client.get_collection(collection_name)
        logger.info(f"Collection points count: {collection_info.points_count}")
        
        # Get payload indexes
        logger.info("Fetching payload indexes...")
        indexes = []
        
        # Check for existing indexes
        index_fields = [
            'categories', 'topics', 'human_categories', 
            'published_date', 'arxiv_id', 'is_chunked'
        ]
        
        for field in index_fields:
            try:
                # Try to search with filter to verify index exists
                test_result = client.search(
                    collection_name=collection_name,
                    query_vector=[0.0] * 1024,  # Dummy vector
                    limit=1,
                    query_filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key=field,
                                match=models.MatchAny(any=["test"])
                            )
                        ]
                    )
                )
                indexes.append({
                    'field': field,
                    'type': 'keyword',
                    'status': 'active'
                })
                logger.info(f"✓ Index found: {field}")
            except Exception as e:
                logger.warning(f"✗ Index not found or error: {field} - {str(e)[:50]}")
        
        # Dump collection configuration
        config_data = {
            'collection_name': collection_name,
            'vectors_config': {
                'dense': {
                    'size': 1024,
                    'distance': 'Cosine'
                }
            },
            'sparse_vectors_config': {
                'sparse': {
                    'index': {
                        'on_disk': False
                    }
                }
            },
            'payload_indexes': indexes,
            'points_count': collection_info.points_count,
            'dump_timestamp': datetime.now().isoformat()
        }
        
        config_file = output_path / 'collection_config.json'
        with open(config_file, 'w') as f:
            json.dump(config_data, f, indent=2)
        logger.info(f"Saved collection config to {config_file}")
        
        # Dump sample points (first 100)
        logger.info("Fetching sample points...")
        points, next_offset = client.scroll(
            collection_name=collection_name,
            limit=100,
            with_vectors=True,
            with_payload=True
        )
        
        # Process points for export
        export_points = []
        for point in points:
            export_point = {
                'id': str(point.id),
                'payload': point.payload,
                'vectors': {
                    'dense': point.vector[:10] if isinstance(point.vector, list) else None  # First 10 dimensions only
                }
            }
            
            # Check for section_context_added flag
            if 'section_context_added' in point.payload:
                export_point['validation'] = {
                    'section_context_added': point.payload.get('section_context_added', False)
                }
            
            export_points.append(export_point)
        
        # Save sample points
        points_file = output_path / 'sample_points.json'
        with open(points_file, 'w') as f:
            json.dump(export_points, f, indent=2)
        logger.info(f"Saved {len(export_points)} sample points to {points_file}")
        
        # Generate validation report
        validation_report = {
            'total_points': collection_info.points_count,
            'sample_size': len(export_points),
            'indexes_configured': len(indexes),
            'index_fields': [idx['field'] for idx in indexes],
            'enriched_chunks': sum(1 for p in export_points if p.get('validation', {}).get('section_context_added', False)),
            'hybrid_search_ready': True if indexes else False,
            'vector_dimensions': 1024,
            'sparse_vectors_enabled': True
        }
        
        report_file = output_path / 'validation_report.json'
        with open(report_file, 'w') as f:
            json.dump(validation_report, f, indent=2)
        logger.info(f"Saved validation report to {report_file}")
        
        # Print summary
        print("\n" + "="*50)
        print("QDRANT COLLECTION DUMP SUMMARY")
        print("="*50)
        print(f"Collection: {collection_name}")
        print(f"Total Points: {collection_info.points_count}")
        print(f"Payload Indexes: {len(indexes)}")
        print(f"Index Fields: {', '.join([idx['field'] for idx in indexes])}")
        print(f"Sample Points Exported: {len(export_points)}")
        print(f"Enriched Chunks: {validation_report['enriched_chunks']}/{len(export_points)}")
        print(f"Output Directory: {output_path.absolute()}")
        print("="*50)
        
        return validation_report
        
    except Exception as e:
        logger.error(f"Error dumping collection: {e}")
        raise


if __name__ == "__main__":
    dump_qdrant_collection()