#!/usr/bin/env python3
"""
Скрипт для исправления проблем синхронизации между PostgreSQL и Qdrant
Находит и синхронизирует отсутствующие чанки
"""

import os
import sys
import psycopg2
from psycopg2 import sql
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct, VectorParams, Distance
from dotenv import load_dotenv
import json
import logging
from datetime import datetime
from typing import List, Dict, Set, Tuple
import hashlib

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

load_dotenv()

class SyncRepair:
    def __init__(self):
        """Инициализация подключений к БД"""
        # PostgreSQL
        self.pg_conn = psycopg2.connect(
            host="localhost",
            database="arxiv_raw_data",
            user="skynet",
            password=""
        )
        
        # Qdrant
        self.qdrant_client = QdrantClient(
            url=os.getenv('QDRANT_URL'),
            api_key=os.getenv('QDRANT_API_KEY')
        )
        self.collection_name = "arxiv_bge_m3"
        
        # BGE-M3 embedder (если нужно будет создавать векторы)
        self.embedder = None
        
    def diagnose_sync_issues(self) -> Dict:
        """Диагностика проблем синхронизации"""
        logger.info("🔍 Начинаем диагностику синхронизации...")
        
        cur = self.pg_conn.cursor()
        issues = {
            'missing_in_qdrant': [],
            'unsync_papers': [],
            'total_pg_chunks': 0,
            'total_qdrant_points': 0,
            'discrepancy': 0
        }
        
        try:
            # 1. Получаем все чанки из PostgreSQL
            cur.execute("""
                SELECT 
                    c.id as chunk_id,
                    c.paper_id,
                    c.chunk_index,
                    c.qdrant_point_id,
                    p.arxiv_id,
                    p.title
                FROM paper_chunks c
                JOIN raw_papers p ON c.paper_id = p.id
                ORDER BY p.arxiv_id, c.chunk_index
            """)
            
            pg_chunks = cur.fetchall()
            issues['total_pg_chunks'] = len(pg_chunks)
            logger.info(f"📊 PostgreSQL chunks: {len(pg_chunks)}")
            
            # 2. Получаем все точки из Qdrant
            qdrant_points = []
            offset = None
            while True:
                result, next_offset = self.qdrant_client.scroll(
                    collection_name=self.collection_name,
                    limit=100,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False
                )
                qdrant_points.extend(result)
                offset = next_offset
                if offset is None:
                    break
            
            issues['total_qdrant_points'] = len(qdrant_points)
            logger.info(f"📊 Qdrant points: {len(qdrant_points)}")
            
            # 3. Создаем множество ID из Qdrant
            qdrant_ids = set()
            qdrant_chunk_keys = set()
            
            for point in qdrant_points:
                qdrant_ids.add(str(point.id))
                if point.payload:
                    arxiv_id = point.payload.get('arxiv_id')
                    chunk_index = point.payload.get('chunk_index')
                    if arxiv_id and chunk_index is not None:
                        qdrant_chunk_keys.add(f"{arxiv_id}_{chunk_index}")
            
            # 4. Находим отсутствующие чанки
            for chunk in pg_chunks:
                chunk_id, paper_id, chunk_index, qdrant_point_id, arxiv_id, title = chunk
                
                # Проверяем по qdrant_point_id
                if qdrant_point_id:
                    if str(qdrant_point_id) not in qdrant_ids:
                        issues['missing_in_qdrant'].append({
                            'chunk_id': chunk_id,
                            'paper_id': paper_id,
                            'arxiv_id': arxiv_id,
                            'chunk_index': chunk_index,
                            'title': title,
                            'qdrant_point_id': qdrant_point_id
                        })
                else:
                    # Проверяем по комбинации arxiv_id + chunk_index
                    chunk_key = f"{arxiv_id}_{chunk_index}"
                    if chunk_key not in qdrant_chunk_keys:
                        issues['missing_in_qdrant'].append({
                            'chunk_id': chunk_id,
                            'paper_id': paper_id,
                            'arxiv_id': arxiv_id,
                            'chunk_index': chunk_index,
                            'title': title,
                            'qdrant_point_id': None
                        })
            
            # 5. Находим несинхронизированные статьи
            cur.execute("""
                SELECT 
                    p.id,
                    p.arxiv_id,
                    p.title,
                    s.sync_status,
                    s.chunks_synced,
                    COUNT(c.id) as actual_chunks
                FROM raw_papers p
                LEFT JOIN qdrant_sync s ON p.id = s.paper_id
                LEFT JOIN paper_chunks c ON p.id = c.paper_id
                WHERE s.sync_status != 'synced' OR s.sync_status IS NULL
                GROUP BY p.id, p.arxiv_id, p.title, s.sync_status, s.chunks_synced
            """)
            
            unsync_papers = cur.fetchall()
            for paper in unsync_papers:
                issues['unsync_papers'].append({
                    'paper_id': paper[0],
                    'arxiv_id': paper[1],
                    'title': paper[2],
                    'sync_status': paper[3],
                    'reported_chunks': paper[4],
                    'actual_chunks': paper[5]
                })
            
            issues['discrepancy'] = issues['total_pg_chunks'] - issues['total_qdrant_points']
            
            # 6. Выводим диагностику
            logger.info("=" * 80)
            logger.info("📋 РЕЗУЛЬТАТЫ ДИАГНОСТИКИ:")
            logger.info("=" * 80)
            logger.info(f"PostgreSQL chunks: {issues['total_pg_chunks']}")
            logger.info(f"Qdrant points: {issues['total_qdrant_points']}")
            logger.info(f"Расхождение: {issues['discrepancy']} chunks")
            logger.info(f"Отсутствует в Qdrant: {len(issues['missing_in_qdrant'])} chunks")
            logger.info(f"Несинхронизированные статьи: {len(issues['unsync_papers'])}")
            
            if issues['missing_in_qdrant']:
                logger.info("\n🔴 Отсутствующие чанки:")
                # Группируем по статьям
                by_paper = {}
                for chunk in issues['missing_in_qdrant']:
                    arxiv_id = chunk['arxiv_id']
                    if arxiv_id not in by_paper:
                        by_paper[arxiv_id] = []
                    by_paper[arxiv_id].append(chunk['chunk_index'])
                
                for arxiv_id, indices in by_paper.items():
                    logger.info(f"  {arxiv_id}: chunks {sorted(indices)[:10]}{'...' if len(indices) > 10 else ''}")
            
            if issues['unsync_papers']:
                logger.info("\n🔴 Несинхронизированные статьи:")
                for paper in issues['unsync_papers']:
                    logger.info(f"  {paper['arxiv_id']}: {paper['title'][:50]}...")
                    logger.info(f"    Status: {paper['sync_status']}, Chunks: {paper['actual_chunks']}")
            
            return issues
            
        except Exception as e:
            logger.error(f"Ошибка диагностики: {e}")
            raise
        finally:
            cur.close()
    
    def load_embedder(self):
        """Загрузка BGE-M3 embedder для создания векторов"""
        if self.embedder is None:
            logger.info("Loading BGE-M3 embedder...")
            from bge_m3_embedder import BGEM3Embedder
            self.embedder = BGEM3Embedder()
            logger.info("✅ Embedder loaded")
    
    def sync_missing_chunks(self, missing_chunks: List[Dict]) -> int:
        """Синхронизация отсутствующих чанков"""
        if not missing_chunks:
            logger.info("✅ Нет отсутствующих чанков для синхронизации")
            return 0
        
        logger.info(f"🔄 Синхронизация {len(missing_chunks)} отсутствующих чанков...")
        
        # Загружаем embedder
        self.load_embedder()
        
        cur = self.pg_conn.cursor()
        synced_count = 0
        
        try:
            # Группируем чанки по статьям для эффективности
            by_paper = {}
            for chunk_info in missing_chunks:
                paper_id = chunk_info['paper_id']
                if paper_id not in by_paper:
                    by_paper[paper_id] = []
                by_paper[paper_id].append(chunk_info)
            
            for paper_id, chunks in by_paper.items():
                logger.info(f"Processing paper {chunks[0]['arxiv_id']}: {len(chunks)} chunks")
                
                # Получаем данные чанков из БД
                chunk_ids = [c['chunk_id'] for c in chunks]
                placeholders = ','.join(['%s'] * len(chunk_ids))
                
                cur.execute(f"""
                    SELECT 
                        c.id,
                        c.chunk_index,
                        c.chunk_text,
                        c.enriched_text,
                        c.section_title,
                        c.section_path,
                        p.arxiv_id,
                        p.title,
                        p.abstract,
                        p.authors,
                        p.categories,
                        p.published_date
                    FROM paper_chunks c
                    JOIN raw_papers p ON c.paper_id = p.id
                    WHERE c.id IN ({placeholders})
                    ORDER BY c.chunk_index
                """, chunk_ids)
                
                chunk_data = cur.fetchall()
                
                # Подготавливаем тексты для батчевой обработки
                texts_to_embed = []
                for data in chunk_data:
                    enriched_text = data[3]
                    chunk_text = data[2]
                    text_to_embed = enriched_text if enriched_text else chunk_text
                    texts_to_embed.append(text_to_embed)
                
                # Создаем embeddings батчем
                logger.info(f"Encoding {len(texts_to_embed)} chunks...")
                embeddings_batch = self.embedder.encode_batch(
                    texts_to_embed,
                    return_dense=True,
                    return_sparse=False
                )
                
                # Создаем точки для Qdrant
                points = []
                for idx, data in enumerate(chunk_data):
                    chunk_id, chunk_index, chunk_text, enriched_text, section_title, section_path, \
                    arxiv_id, title, abstract, authors, categories, published_date = data
                    
                    # Генерируем ID для точки
                    point_id = int(hashlib.md5(f"{arxiv_id}_{chunk_index}".encode()).hexdigest()[:16], 16)
                    
                    # Создаем payload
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
                    
                    # Создаем точку используя правильный индекс из батча
                    point = PointStruct(
                        id=point_id,
                        vector={'dense': embeddings_batch['dense'][idx].tolist()},
                        payload=payload
                    )
                    points.append(point)
                    
                    # Обновляем qdrant_point_id в PostgreSQL
                    cur.execute("""
                        UPDATE paper_chunks 
                        SET qdrant_point_id = %s 
                        WHERE id = %s
                    """, (str(point_id), chunk_id))
                
                # Загружаем точки в Qdrant
                if points:
                    self.qdrant_client.upsert(
                        collection_name=self.collection_name,
                        points=points
                    )
                    synced_count += len(points)
                    logger.info(f"✅ Добавлено {len(points)} точек для {chunks[0]['arxiv_id']}")
                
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
            
            self.pg_conn.commit()
            logger.info(f"✅ Успешно синхронизировано {synced_count} чанков")
            return synced_count
            
        except Exception as e:
            self.pg_conn.rollback()
            logger.error(f"❌ Ошибка синхронизации: {e}")
            raise
        finally:
            cur.close()
    
    def validate_sync(self) -> bool:
        """Валидация синхронизации после исправления"""
        logger.info("\n🔍 Валидация синхронизации...")
        
        cur = self.pg_conn.cursor()
        
        try:
            # Проверяем количество
            cur.execute("SELECT COUNT(*) FROM paper_chunks")
            pg_count = cur.fetchone()[0]
            
            qdrant_info = self.qdrant_client.get_collection(self.collection_name)
            qdrant_count = qdrant_info.points_count
            
            logger.info(f"PostgreSQL chunks: {pg_count}")
            logger.info(f"Qdrant points: {qdrant_count}")
            
            if pg_count == qdrant_count:
                logger.info("✅ Количество совпадает!")
            else:
                logger.warning(f"⚠️ Расхождение: {pg_count - qdrant_count} chunks")
            
            # Проверяем статус синхронизации
            cur.execute("""
                SELECT 
                    COUNT(*) as total_papers,
                    SUM(CASE WHEN sync_status = 'synced' THEN 1 ELSE 0 END) as synced_papers
                FROM raw_papers p
                LEFT JOIN qdrant_sync s ON p.id = s.paper_id
            """)
            
            total_papers, synced_papers = cur.fetchone()
            sync_percent = (synced_papers / total_papers * 100) if total_papers > 0 else 0
            
            logger.info(f"Синхронизировано статей: {synced_papers}/{total_papers} ({sync_percent:.1f}%)")
            
            if sync_percent == 100:
                logger.info("✅ Все статьи синхронизированы!")
                return True
            else:
                logger.warning(f"⚠️ Не все статьи синхронизированы")
                return False
                
        except Exception as e:
            logger.error(f"Ошибка валидации: {e}")
            return False
        finally:
            cur.close()
    
    def run(self):
        """Основной процесс исправления"""
        logger.info("🚀 Запуск исправления синхронизации...")
        logger.info("=" * 80)
        
        try:
            # 1. Диагностика
            issues = self.diagnose_sync_issues()
            
            if not issues['missing_in_qdrant'] and not issues['unsync_papers']:
                logger.info("✅ Проблем синхронизации не обнаружено!")
                return
            
            # 2. Запрос подтверждения
            logger.info("\n" + "=" * 80)
            logger.info("🔧 ГОТОВ К ИСПРАВЛЕНИЮ:")
            logger.info(f"  - Добавить в Qdrant: {len(issues['missing_in_qdrant'])} chunks")
            logger.info(f"  - Исправить статус: {len(issues['unsync_papers'])} papers")
            logger.info("=" * 80)
            
            # Автоматическое подтверждение для запуска из скрипта
            import sys
            if not sys.stdin.isatty():
                logger.info("🤖 Автоматическое подтверждение (запуск из скрипта)")
                response = 'y'
            else:
                response = input("\n▶️ Продолжить исправление? (y/n): ")
                if response.lower() != 'y':
                    logger.info("Отменено пользователем")
                    return
            
            # 3. Синхронизация отсутствующих чанков
            if issues['missing_in_qdrant']:
                synced = self.sync_missing_chunks(issues['missing_in_qdrant'])
                logger.info(f"✅ Синхронизировано {synced} чанков")
            
            # 4. Валидация
            logger.info("\n" + "=" * 80)
            success = self.validate_sync()
            
            if success:
                logger.info("🎉 СИНХРОНИЗАЦИЯ УСПЕШНО ИСПРАВЛЕНА!")
            else:
                logger.warning("⚠️ Синхронизация улучшена, но требуется дополнительная проверка")
                
        except Exception as e:
            logger.error(f"❌ Критическая ошибка: {e}")
            raise
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Очистка ресурсов"""
        if self.pg_conn:
            self.pg_conn.close()
        if self.embedder:
            del self.embedder
        logger.info("Resources cleaned up")


if __name__ == "__main__":
    repair = SyncRepair()
    repair.run()