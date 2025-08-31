#!/usr/bin/env python3
"""
Создание коллекции Qdrant для BGE-M3 с правильными размерностями
"""

from qdrant_manager import QdrantManager

def create_bge_m3_collection():
    """Create BGE-M3 compatible collection"""
    print("🚀 Создание коллекции для BGE-M3...")
    
    try:
        qdrant = QdrantManager()
        
        # Check current collection name
        print(f"Current collection: {qdrant.collection_name}")
        
        # Use QdrantManager with BGE-M3 collection
        qdrant.collection_name = "arxiv_bge_m3_test"
        
        # Create collection with BGE-M3 dimensions
        success = qdrant.create_collection(
            vector_size=1024,  # BGE-M3 dense dimension
            recreate=True,     # Recreate if exists
            enable_hybrid=True # Enable hybrid search
        )
        
        if success:
            print("✅ Коллекция создана успешно!")
            
            # Create payload indexes
            qdrant.create_payload_indexes()
            print("✅ Индексы созданы")
            
            return True
        else:
            print("❌ Ошибка создания коллекции")
            return False
            
    except Exception as e:
        print(f"❌ Критическая ошибка: {e}")
        return False

if __name__ == "__main__":
    success = create_bge_m3_collection()
    print(f"Результат: {'✅' if success else '❌'}")