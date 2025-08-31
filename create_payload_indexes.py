#!/usr/bin/env python3
"""
Создание payload индексов в Qdrant для оптимизации фильтрации
"""

from qdrant_client import QdrantClient
from qdrant_client.models import PayloadSchemaType
import os
from dotenv import load_dotenv

load_dotenv()

def create_indexes():
    """Create payload indexes for better filtering performance"""
    
    # Connect to Qdrant
    client = QdrantClient(
        url=os.getenv("QDRANT_URL"),
        api_key=os.getenv("QDRANT_API_KEY")
    )
    
    collection_name = "arxiv_bge_m3"
    
    print(f"📚 Creating payload indexes for collection: {collection_name}")
    print("="*60)
    
    # Define indexes to create
    indexes = [
        {
            "field": "categories",
            "type": PayloadSchemaType.KEYWORD,
            "description": "Index for ArXiv categories (cs.AI, cs.LG, etc.)"
        },
        {
            "field": "human_categories", 
            "type": PayloadSchemaType.KEYWORD,
            "description": "Index for human-readable categories"
        },
        {
            "field": "topics",
            "type": PayloadSchemaType.KEYWORD,
            "description": "Index for extracted topics/tags"
        },
        {
            "field": "published_date",
            "type": PayloadSchemaType.KEYWORD,
            "description": "Index for publication date filtering"
        },
        {
            "field": "arxiv_id",
            "type": PayloadSchemaType.KEYWORD,
            "description": "Index for paper ID lookup"
        },
        {
            "field": "is_chunked",
            "type": PayloadSchemaType.KEYWORD,
            "description": "Index for filtering chunked/full documents"
        }
    ]
    
    # Create each index
    for idx_config in indexes:
        try:
            print(f"\n🔨 Creating index: {idx_config['field']}")
            print(f"   Type: {idx_config['type']}")
            print(f"   Purpose: {idx_config['description']}")
            
            client.create_payload_index(
                collection_name=collection_name,
                field_name=idx_config['field'],
                field_schema=idx_config['type'],
                wait=True  # Wait for index to be created
            )
            
            print(f"   ✅ Index created successfully")
            
        except Exception as e:
            if "already exists" in str(e).lower():
                print(f"   ℹ️ Index already exists")
            else:
                print(f"   ❌ Error: {e}")
    
    # Verify indexes
    print("\n" + "="*60)
    print("📊 Verifying indexes...")
    
    try:
        collection_info = client.get_collection(collection_name)
        
        if hasattr(collection_info.config, 'payload_schema') and collection_info.config.payload_schema:
            print("\n✅ Active payload indexes:")
            for field, schema in collection_info.config.payload_schema.items():
                print(f"   - {field}: {schema}")
        else:
            # Alternative way to check
            print("\n📋 Collection configuration:")
            print(f"   Points count: {collection_info.points_count}")
            print(f"   Status: {collection_info.status}")
            
    except Exception as e:
        print(f"Error getting collection info: {e}")
    
    print("\n✅ Payload indexing setup complete!")
    print("\nBenefits:")
    print("1. Faster filtering by categories, topics, dates")
    print("2. Improved query planning for hybrid search")
    print("3. Better scalability as corpus grows")
    print("4. Recommended practice per Qdrant documentation")
    
    return True

if __name__ == "__main__":
    create_indexes()