#!/usr/bin/env python3
"""
Синхронизация одной конкретной статьи с Qdrant
"""

import os
import sys
import psycopg2
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct
from dotenv import load_dotenv
import logging
import hashlib
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

def sync_paper(arxiv_id: str = "2508.16554"):
    """Синхронизация конкретной статьи"""
    
    logger.info(f"🔄 Синхронизация статьи {arxiv_id}")
    
    # Подключения
    pg_conn = psycopg2.connect(
        host="localhost",
        database="arxiv_raw_data",
        user="skynet",
        password=""
    )
    
    qdrant_client = QdrantClient(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY')
    )
    collection_name = "arxiv_bge_m3"
    
    cur = pg_conn.cursor()
    
    try:
        # Получаем данные статьи
        cur.execute("""
            SELECT p.id, p.title, p.abstract, p.authors, p.categories, p.published_date
            FROM raw_papers p
            WHERE p.arxiv_id = %s
        """, (arxiv_id,))
        
        paper_data = cur.fetchone()
        if not paper_data:
            logger.error(f"Статья {arxiv_id} не найдена в PostgreSQL")
            return
        
        paper_id, title, abstract, authors, categories, published_date = paper_data
        logger.info(f"📄 Найдена статья: {title[:50]}...")
        
        # Получаем чанки
        cur.execute("""
            SELECT 
                id, chunk_index, chunk_text, enriched_text,
                section_title, section_path
            FROM paper_chunks
            WHERE paper_id = %s
            ORDER BY chunk_index
        """, (paper_id,))
        
        chunks = cur.fetchall()
        logger.info(f"📦 Найдено {len(chunks)} чанков")
        
        if not chunks:
            logger.warning("Нет чанков для синхронизации")
            return
        
        # Загружаем BGE-M3 embedder
        logger.info("Loading BGE-M3 embedder...")
        from bge_m3_embedder import BGEM3Embedder
        embedder = BGEM3Embedder()
        
        # Подготавливаем тексты
        texts_to_embed = []
        for chunk in chunks:
            enriched_text = chunk[3]
            chunk_text = chunk[2]
            text_to_embed = enriched_text if enriched_text else chunk_text
            texts_to_embed.append(text_to_embed)
        
        # Создаем embeddings
        logger.info(f"🧠 Создание векторов для {len(texts_to_embed)} чанков...")
        embeddings_batch = embedder.encode_batch(
            texts_to_embed,
            return_dense=True,
            return_sparse=False
        )
        
        # Создаем точки для Qdrant
        points = []
        for idx, chunk in enumerate(chunks):
            chunk_id, chunk_index, chunk_text, enriched_text, section_title, section_path = chunk
            
            # Генерируем ID
            point_id = int(hashlib.md5(f"{arxiv_id}_{chunk_index}".encode()).hexdigest()[:16], 16)
            
            # Payload
            payload = {
                'arxiv_id': arxiv_id,
                'chunk_index': chunk_index,
                'title': title,
                'abstract': abstract,
                'authors': authors,
                'categories': categories,
                'published_date': published_date.isoformat() if published_date else None,
                'original_chunk': chunk_text,
                'enriched_text': enriched_text or chunk_text,
                'section_title': section_title,
                'section_path': section_path,
                'postgres_chunk_id': chunk_id,
                'postgres_paper_id': paper_id
            }
            
            # Создаем точку
            point = PointStruct(
                id=point_id,
                vector={'dense': embeddings_batch['dense'][idx].tolist()},
                payload=payload
            )
            points.append(point)
            
            # Обновляем qdrant_point_id
            cur.execute("""
                UPDATE paper_chunks 
                SET qdrant_point_id = %s 
                WHERE id = %s
            """, (str(point_id), chunk_id))
        
        # Загружаем в Qdrant
        logger.info(f"📤 Загрузка {len(points)} точек в Qdrant...")
        qdrant_client.upsert(
            collection_name=collection_name,
            points=points
        )
        
        # Обновляем статус синхронизации
        cur.execute("""
            INSERT INTO qdrant_sync (paper_id, sync_status, chunks_synced, last_sync_at)
            VALUES (%s, 'synced', %s, %s)
            ON CONFLICT (paper_id) 
            DO UPDATE SET 
                sync_status = 'synced',
                chunks_synced = EXCLUDED.chunks_synced,
                last_sync_at = EXCLUDED.last_sync_at
        """, (paper_id, len(chunks), datetime.now()))
        
        pg_conn.commit()
        logger.info(f"✅ Успешно синхронизировано {len(chunks)} чанков для {arxiv_id}")
        
        # Проверяем результат
        info = qdrant_client.get_collection(collection_name)
        logger.info(f"📊 Всего точек в Qdrant: {info.points_count}")
        
    except Exception as e:
        pg_conn.rollback()
        logger.error(f"❌ Ошибка: {e}")
        raise
    finally:
        cur.close()
        pg_conn.close()


if __name__ == "__main__":
    arxiv_id = sys.argv[1] if len(sys.argv) > 1 else "2508.16554"
    sync_paper(arxiv_id)