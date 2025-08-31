#!/usr/bin/env python3
"""
Fix pipeline issues:
1. Clean NUL characters from content
2. Ensure Qdrant collection exists
3. Add missing database columns
"""

import re
import os
import sys
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, SparseVectorParams, SparseIndexParams
import psycopg2
from psycopg2.extras import RealDictCursor

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))
from config import QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION_NAME
from config import POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DB, POSTGRES_USER, POSTGRES_PASSWORD


def clean_null_chars(text):
    """Remove NUL (0x00) characters from text"""
    if text is None:
        return None
    # Replace NUL characters with space
    return text.replace('\x00', ' ')


def ensure_qdrant_collection():
    """Ensure Qdrant collection exists with proper configuration"""
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    
    collection_name = QDRANT_COLLECTION_NAME
    
    # Check if collection exists
    collections = client.get_collections().collections
    exists = any(c.name == collection_name for c in collections)
    
    if not exists:
        print(f"Creating Qdrant collection: {collection_name}")
        
        # Create collection with named vectors
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": VectorParams(
                    size=1024,
                    distance=Distance.COSINE
                )
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(
                    index=SparseIndexParams(
                        on_disk=False
                    )
                )
            }
        )
        print(f"✅ Collection '{collection_name}' created successfully")
    else:
        print(f"✅ Collection '{collection_name}' already exists")
    
    return client


def patch_postgres_manager():
    """Patch PostgreSQL manager to clean NUL characters"""
    postgres_manager_file = Path(__file__).parent / "postgres_manager.py"
    
    if not postgres_manager_file.exists():
        print("❌ postgres_manager.py not found")
        return False
    
    content = postgres_manager_file.read_text()
    
    # Check if already patched
    if "clean_null_chars" in content:
        print("✅ postgres_manager.py already patched")
        return True
    
    # Add clean_null_chars function
    clean_func = '''
def clean_null_chars(text):
    """Remove NUL (0x00) characters from text"""
    if text is None:
        return None
    return text.replace('\\x00', ' ')
'''
    
    # Find place to insert (after imports)
    import_end = content.find('\nclass PostgresManager')
    if import_end == -1:
        print("❌ Could not find PostgresManager class")
        return False
    
    # Insert function before class
    new_content = content[:import_end] + '\n' + clean_func + content[import_end:]
    
    # Update store methods to use clean_null_chars
    replacements = [
        ("chunk_text,", "clean_null_chars(chunk_text),"),
        ("enriched_text,", "clean_null_chars(enriched_text),"),
        ("'chunk_text': chunk_text", "'chunk_text': clean_null_chars(chunk_text)"),
        ("'enriched_text': enriched_text", "'enriched_text': clean_null_chars(enriched_text)"),
        ("paper_data.get('full_text')", "clean_null_chars(paper_data.get('full_text'))"),
        ("paper_data.get('abstract')", "clean_null_chars(paper_data.get('abstract'))"),
        ("paper_data.get('title')", "clean_null_chars(paper_data.get('title'))")
    ]
    
    for old, new in replacements:
        if old in new_content and new not in new_content:
            new_content = new_content.replace(old, new)
    
    # Write back
    postgres_manager_file.write_text(new_content)
    print("✅ Patched postgres_manager.py to clean NUL characters")
    return True


def verify_database_schema():
    """Verify and fix database schema"""
    conn = psycopg2.connect(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        database=POSTGRES_DB,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD
    )
    
    try:
        with conn.cursor() as cur:
            # Check enrichment_metadata column
            cur.execute("""
                SELECT column_name 
                FROM information_schema.columns 
                WHERE table_name = 'paper_chunks' 
                AND column_name = 'enrichment_metadata'
            """)
            
            if not cur.fetchone():
                print("Adding enrichment_metadata column...")
                cur.execute("""
                    ALTER TABLE paper_chunks 
                    ADD COLUMN enrichment_metadata JSONB DEFAULT '{}'
                """)
                conn.commit()
                print("✅ Added enrichment_metadata column")
            else:
                print("✅ enrichment_metadata column exists")
    
    finally:
        conn.close()


def main():
    print("🔧 Fixing pipeline issues...\n")
    
    # 1. Verify database schema
    print("1. Checking database schema...")
    verify_database_schema()
    
    # 2. Ensure Qdrant collection exists
    print("\n2. Checking Qdrant collection...")
    ensure_qdrant_collection()
    
    # 3. Patch PostgreSQL manager
    print("\n3. Patching PostgreSQL manager...")
    patch_postgres_manager()
    
    print("\n✅ All fixes applied successfully!")
    print("\nYou can now run the pipeline:")
    print("python main.py --test --unified --mode production")


if __name__ == "__main__":
    main()