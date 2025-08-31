#!/usr/bin/env python3
"""
Полная очистка PostgreSQL и Qdrant баз данных
"""

import os
import sys
import psycopg2
from psycopg2 import sql
from qdrant_client import QdrantClient
from dotenv import load_dotenv

load_dotenv()

def clean_postgresql():
    """Очистка всех таблиц PostgreSQL"""
    print("🗑️ Очистка PostgreSQL...")
    
    conn = psycopg2.connect(
        host="localhost",
        database="arxiv_raw_data",
        user="skynet",
        password=""
    )
    
    try:
        cur = conn.cursor()
        
        # Получаем список таблиц
        cur.execute("""
            SELECT tablename FROM pg_tables 
            WHERE schemaname = 'public'
        """)
        tables = cur.fetchall()
        
        # Очищаем каждую таблицу
        for table in tables:
            table_name = table[0]
            print(f"  Очистка таблицы: {table_name}")
            cur.execute(sql.SQL("TRUNCATE TABLE {} CASCADE").format(
                sql.Identifier(table_name)
            ))
        
        conn.commit()
        
        # Проверяем результат
        for table in tables:
            table_name = table[0]
            cur.execute(sql.SQL("SELECT COUNT(*) FROM {}").format(
                sql.Identifier(table_name)
            ))
            count = cur.fetchone()[0]
            print(f"  ✓ {table_name}: {count} записей")
        
        print("✅ PostgreSQL очищен")
        
    except Exception as e:
        print(f"❌ Ошибка очистки PostgreSQL: {e}")
        conn.rollback()
    finally:
        cur.close()
        conn.close()

def clean_qdrant():
    """Очистка коллекции Qdrant и создание с поддержкой всех векторов"""
    print("\n🗑️ Очистка Qdrant...")
    
    try:
        # Используем QdrantManager для правильного создания коллекции
        from qdrant_manager import QdrantManager
        
        collection_name = "arxiv_bge_m3"
        
        # Создаём менеджер
        qdrant_manager = QdrantManager(collection_name=collection_name)
        
        # Получаем информацию о существующей коллекции
        try:
            info = qdrant_manager.client.get_collection(collection_name)
            print(f"  Коллекция {collection_name}: {info.points_count} векторов")
        except:
            print(f"  Коллекция {collection_name} не существует")
        
        # Создаём новую коллекцию с поддержкой всех трёх типов векторов
        print("  Создание новой коллекции с поддержкой Dense + Sparse + ColBERT...")
        success = qdrant_manager.create_collection(
            vector_size=1024,  # BGE-M3 размерность
            recreate=True,     # Удалить если существует
            enable_hybrid=True, # Включить гибридный поиск (dense + sparse)
            enable_colbert=True # Включить ColBERT векторы
        )
        
        if success:
            # Проверяем конфигурацию
            info = qdrant_manager.client.get_collection(collection_name)
            print(f"  ✓ Создана новая коллекция: {info.points_count} векторов")
            
            # Проверяем поддержку векторов
            config = info.config
            if hasattr(config, 'params') and hasattr(config.params, 'vectors'):
                vectors = config.params.vectors
                if isinstance(vectors, dict):
                    print("  ✓ Поддерживаемые векторы:")
                    for name in vectors:
                        print(f"    - {name}")
            
            print("✅ Qdrant очищен и пересоздан с полной поддержкой векторов")
        else:
            print("❌ Не удалось создать коллекцию")
        
    except Exception as e:
        print(f"❌ Ошибка очистки Qdrant: {e}")

if __name__ == "__main__":
    print("=" * 60)
    print("ПОЛНАЯ ОЧИСТКА БАЗ ДАННЫХ")
    print("=" * 60)
    
    clean_postgresql()
    clean_qdrant()
    
    print("\n✅ Очистка завершена!")