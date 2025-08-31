#!/usr/bin/env python3
"""
Create missing Qdrant indexes for optimized search performance
"""

from qdrant_client import QdrantClient
from qdrant_client.models import PayloadSchemaType
import os
from dotenv import load_dotenv

load_dotenv()

def create_indexes():
    """Create payload indexes for faster filtering"""
    
    # Connect to Qdrant
    client = QdrantClient(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY')
    )
    
    collection_name = 'arxiv_bge_m3'
    
    print(f'🔧 Creating indexes for collection: {collection_name}')
    print('=' * 60)
    
    # Define indexes to create
    indexes = [
        ('arxiv_id', PayloadSchemaType.KEYWORD),
        ('paper_id', PayloadSchemaType.KEYWORD),  
        ('categories', PayloadSchemaType.KEYWORD),
        ('postgres_paper_id', PayloadSchemaType.KEYWORD),
        ('content_source', PayloadSchemaType.KEYWORD)
    ]
    
    created_count = 0
    existing_count = 0
    
    for field_name, field_type in indexes:
        try:
            # Create index
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=field_type
            )
            print(f'✅ Created index for: {field_name}')
            created_count += 1
        except Exception as e:
            if 'already exists' in str(e).lower():
                print(f'⚠️ Index already exists for: {field_name}')
                existing_count += 1
            else:
                print(f'❌ Failed to create index for {field_name}: {e}')
    
    print(f'\n📊 Summary:')
    print(f'   Created: {created_count} indexes')
    print(f'   Already existed: {existing_count} indexes')
    print(f'   Total: {created_count + existing_count} indexes')
    
    # Verify collection info
    collection_info = client.get_collection(collection_name)
    print(f'\n📈 Collection stats:')
    print(f'   Vectors: {collection_info.points_count}')
    print(f'   Status: {collection_info.status}')
    
    print('\n✅ Index creation complete!')

if __name__ == '__main__':
    create_indexes()