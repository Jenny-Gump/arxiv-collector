#!/usr/bin/env python3
"""
Детальная проверка содержимого PostgreSQL базы данных
"""

import psycopg2
from psycopg2 import sql
import json
from datetime import datetime

def check_postgres_content():
    """Детальная проверка всех таблиц PostgreSQL"""
    
    conn = psycopg2.connect(
        host="localhost",
        database="arxiv_raw_data",
        user="skynet",
        password=""
    )
    
    try:
        cur = conn.cursor()
        
        print("=" * 80)
        print("ДЕТАЛЬНАЯ ПРОВЕРКА POSTGRESQL")
        print("=" * 80)
        
        # 1. Общая статистика по таблицам
        print("\n📊 ОБЩАЯ СТАТИСТИКА:")
        print("-" * 40)
        
        tables = ['raw_papers', 'paper_chunks', 'paper_versions', 'qdrant_sync', 'raw_images']
        
        for table in tables:
            cur.execute(sql.SQL("SELECT COUNT(*) FROM {}").format(sql.Identifier(table)))
            count = cur.fetchone()[0]
            print(f"  {table}: {count} записей")
        
        # 2. Детали по статьям (raw_papers)
        print("\n📄 СТАТЬИ (raw_papers):")
        print("-" * 40)
        
        cur.execute("""
            SELECT 
                arxiv_id, 
                title, 
                source_type,
                LENGTH(full_text) as text_length,
                processing_status,
                created_at
            FROM raw_papers 
            ORDER BY created_at DESC 
            LIMIT 5
        """)
        
        papers = cur.fetchall()
        for i, paper in enumerate(papers, 1):
            print(f"\n  {i}. ArXiv ID: {paper[0]}")
            print(f"     Title: {paper[1][:60]}...")
            print(f"     Source: {paper[2]}")
            print(f"     Text Length: {paper[3]} chars")
            print(f"     Method: {paper[4]}")
            print(f"     Created: {paper[5]}")
        
        # 3. Анализ чанков (paper_chunks)
        print("\n\n📦 ЧАНКИ (paper_chunks):")
        print("-" * 40)
        
        cur.execute("""
            SELECT 
                paper_id,
                COUNT(*) as chunk_count,
                AVG(LENGTH(chunk_text)) as avg_chunk_size,
                MAX(LENGTH(chunk_text)) as max_chunk_size,
                MIN(LENGTH(chunk_text)) as min_chunk_size
            FROM paper_chunks 
            GROUP BY paper_id
            LIMIT 5
        """)
        
        chunks_stats = cur.fetchall()
        for stat in chunks_stats:
            print(f"\n  Paper ID: {stat[0][:8]}...")
            print(f"    Chunks: {stat[1]}")
            print(f"    Avg Size: {stat[2]:.0f} chars")
            print(f"    Max Size: {stat[3]} chars")
            print(f"    Min Size: {stat[4]} chars")
        
        # 4. Проверка enriched_text
        print("\n\n🔍 ПРОВЕРКА ENRICHED_TEXT:")
        print("-" * 40)
        
        cur.execute("""
            SELECT 
                c.id,
                p.arxiv_id,
                c.chunk_index,
                LENGTH(c.chunk_text) as chunk_len,
                LENGTH(c.enriched_text) as enriched_len,
                c.section_title,
                c.section_path
            FROM paper_chunks c
            JOIN raw_papers p ON c.paper_id = p.id
            WHERE c.enriched_text IS NOT NULL
            LIMIT 3
        """)
        
        enriched_chunks = cur.fetchall()
        
        if enriched_chunks:
            for chunk in enriched_chunks:
                print(f"\n  Chunk ID: {chunk[0][:8]}...")
                print(f"  ArXiv ID: {chunk[1]}")
                print(f"  Index: {chunk[2]}")
                print(f"  Original: {chunk[3]} chars")
                print(f"  Enriched: {chunk[4]} chars")
                print(f"  Expansion: {chunk[4]/chunk[3]:.2f}x")
                print(f"  Section: {chunk[5]}")
                print(f"  Path: {chunk[6]}")
                
            # Показать пример enriched_text
            cur.execute("""
                SELECT enriched_text 
                FROM paper_chunks 
                WHERE enriched_text IS NOT NULL 
                LIMIT 1
            """)
            
            example = cur.fetchone()
            if example:
                print("\n  📝 Пример enriched_text (первые 500 символов):")
                print("  " + "-" * 35)
                lines = example[0][:500].split('\n')
                for line in lines[:6]:
                    print(f"  {line}")
        else:
            print("  ⚠️ НЕТ ENRICHED_TEXT В БАЗЕ!")
        
        # 5. Проверка синхронизации с Qdrant
        print("\n\n🔄 СИНХРОНИЗАЦИЯ С QDRANT:")
        print("-" * 40)
        
        cur.execute("""
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN sync_status = 'synced' THEN 1 ELSE 0 END) as synced,
                SUM(CASE WHEN sync_status != 'synced' THEN 1 ELSE 0 END) as not_synced
            FROM qdrant_sync
        """)
        
        sync_stats = cur.fetchone()
        print(f"  Total: {sync_stats[0]}")
        print(f"  Synced: {sync_stats[1]}")
        print(f"  Not Synced: {sync_stats[2]}")
        
        # 6. Проверка изображений
        print("\n\n🖼️ ИЗОБРАЖЕНИЯ (raw_images):")
        print("-" * 40)
        
        cur.execute("""
            SELECT 
                paper_id,
                COUNT(*) as image_count
            FROM raw_images 
            GROUP BY paper_id
            LIMIT 5
        """)
        
        image_stats = cur.fetchall()
        if image_stats:
            for stat in image_stats:
                print(f"  Paper {stat[0][:8]}...: {stat[1]} images")
        else:
            print("  No images stored")
        
        # 7. Проверка проблем
        print("\n\n⚠️ ПОТЕНЦИАЛЬНЫЕ ПРОБЛЕМЫ:")
        print("-" * 40)
        
        # Проверка чанков без enriched_text
        cur.execute("""
            SELECT COUNT(*) 
            FROM paper_chunks 
            WHERE enriched_text IS NULL OR enriched_text = ''
        """)
        
        empty_enriched = cur.fetchone()[0]
        if empty_enriched > 0:
            print(f"  ❌ Чанков без enriched_text: {empty_enriched}")
        else:
            print(f"  ✅ Все чанки имеют enriched_text")
        
        # Проверка несинхронизированных записей
        cur.execute("""
            SELECT COUNT(*) 
            FROM qdrant_sync 
            WHERE sync_status != 'synced'
        """)
        
        not_synced = cur.fetchone()[0]
        if not_synced > 0:
            print(f"  ❌ Несинхронизированных записей: {not_synced}")
        else:
            print(f"  ✅ Все записи синхронизированы с Qdrant")
        
        # Проверка expansion ratio
        cur.execute("""
            SELECT 
                AVG(LENGTH(enriched_text)::float / NULLIF(LENGTH(chunk_text), 0)) as avg_expansion
            FROM paper_chunks 
            WHERE enriched_text IS NOT NULL AND chunk_text IS NOT NULL
        """)
        
        avg_expansion = cur.fetchone()[0]
        if avg_expansion:
            print(f"  📊 Средний expansion ratio: {avg_expansion:.2f}x")
            if avg_expansion < 1.2:
                print(f"     ❌ Ниже целевого (1.2x)")
            else:
                print(f"     ✅ Выше целевого (1.2x)")
        
        print("\n" + "=" * 80)
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
    finally:
        cur.close()
        conn.close()

if __name__ == "__main__":
    check_postgres_content()