#!/usr/bin/env python3
"""
Reindex Papers with Improved Chunking
Переиндексация статей с улучшенной сегментацией
"""

import psycopg2
from psycopg2.extras import execute_batch
import logging
from typing import List, Dict
import uuid
from datetime import datetime
from improved_text_chunker import ImprovedTextChunker
from config import (
    POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DATABASE,
    POSTGRES_USER, POSTGRES_PASSWORD
)

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PaperReindexer:
    """Класс для переиндексации статей"""
    
    def __init__(self):
        self.conn = psycopg2.connect(
            host=POSTGRES_HOST,
            port=POSTGRES_PORT,
            database=POSTGRES_DATABASE,
            user=POSTGRES_USER,
            password=POSTGRES_PASSWORD
        )
        self.cur = self.conn.cursor()
        
        # Инициализируем улучшенный чанкер
        self.chunker = ImprovedTextChunker(
            chunk_size=2500,
            chunk_overlap=400,
            min_chunk_size=500,
            filter_references=True,
            filter_author_lists=True,
            add_section_context=True
        )
    
    def backup_existing_chunks(self):
        """Создаёт резервную копию существующих чанков"""
        logger.info("Creating backup of existing chunks...")
        
        # Создаём таблицу для бэкапа, если её нет
        self.cur.execute("""
            CREATE TABLE IF NOT EXISTS paper_chunks_backup AS
            SELECT * FROM paper_chunks
            WHERE FALSE
        """)
        
        # Копируем данные
        self.cur.execute("""
            INSERT INTO paper_chunks_backup
            SELECT * FROM paper_chunks
        """)
        
        self.conn.commit()
        
        self.cur.execute("SELECT COUNT(*) FROM paper_chunks_backup")
        count = self.cur.fetchone()[0]
        logger.info(f"Backed up {count} chunks")
    
    def get_papers_for_reindexing(self, limit: int = None) -> List[Dict]:
        """Получает статьи для переиндексации"""
        query = """
            SELECT id, arxiv_id, title, abstract, full_text
            FROM raw_papers
            WHERE full_text IS NOT NULL AND LENGTH(full_text) > 100
            ORDER BY created_at DESC
        """
        
        if limit:
            query += f" LIMIT {limit}"
        
        self.cur.execute(query)
        papers = []
        
        for row in self.cur.fetchall():
            papers.append({
                'id': row[0],
                'arxiv_id': row[1],
                'title': row[2],
                'abstract': row[3],
                'full_text': row[4]
            })
        
        logger.info(f"Found {len(papers)} papers for reindexing")
        return papers
    
    def delete_old_chunks(self, paper_id: str):
        """Удаляет старые чанки для статьи"""
        # Сначала получаем ID чанков
        self.cur.execute(
            "SELECT id FROM paper_chunks WHERE paper_id = %s",
            (paper_id,)
        )
        chunk_ids = [row[0] for row in self.cur.fetchall()]
        
        if chunk_ids:
            # Удаляем связанные изображения
            # Конвертируем UUID в строки и обратно для корректной работы с PostgreSQL
            self.cur.execute(
                "DELETE FROM raw_images WHERE chunk_id = ANY(%s::uuid[])",
                (chunk_ids,)
            )
            logger.info(f"Deleted images for {len(chunk_ids)} chunks")
        
        # Теперь удаляем сами чанки
        self.cur.execute(
            "DELETE FROM paper_chunks WHERE paper_id = %s",
            (paper_id,)
        )
    
    def save_new_chunks(self, paper_id: str, chunks: List[Dict]):
        """Сохраняет новые чанки в базу данных"""
        
        if not chunks:
            logger.warning(f"No chunks to save for paper {paper_id}")
            return
        
        # Подготавливаем данные для вставки
        chunk_records = []
        for chunk in chunks:
            chunk_id = str(uuid.uuid4())
            chunk_records.append((
                chunk_id,
                paper_id,
                chunk['chunk_index'],
                chunk['total_chunks'],
                chunk['text'],
                None,  # enriched_text
                None,  # enrichment_metadata
                [],    # image_refs
                False, # has_images
                [chunk['section']] if 'section' in chunk else [],  # section_path
                chunk.get('section', None),  # section_title
                None,  # qdrant_point_id
                None,  # qdrant_score
                chunk.get('char_start', 0),
                chunk.get('char_end', len(chunk['text'])),
                datetime.now()  # created_at
            ))
        
        # Вставляем чанки батчом
        insert_query = """
            INSERT INTO paper_chunks (
                id, paper_id, chunk_index, total_chunks, chunk_text,
                enriched_text, enrichment_metadata, image_refs, has_images,
                section_path, section_title, qdrant_point_id, qdrant_score,
                char_start, char_end, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        
        execute_batch(self.cur, insert_query, chunk_records, page_size=100)
        logger.info(f"Saved {len(chunks)} chunks for paper {paper_id}")
    
    def reindex_paper(self, paper: Dict) -> Dict:
        """Переиндексирует одну статью"""
        paper_id = paper['id']
        arxiv_id = paper['arxiv_id']
        
        logger.info(f"Reindexing paper {arxiv_id}...")
        
        # Создаём полный текст с абстрактом
        full_text = ""
        if paper['abstract']:
            full_text = f"# Abstract\n\n{paper['abstract']}\n\n"
        full_text += paper['full_text']
        
        # Создаём новые чанки
        chunks = self.chunker.chunk_text(
            text=full_text,
            paper_title=paper['title'],
            arxiv_id=arxiv_id
        )
        
        # Удаляем старые чанки
        self.delete_old_chunks(paper_id)
        
        # Сохраняем новые чанки
        self.save_new_chunks(paper_id, chunks)
        
        return {
            'arxiv_id': arxiv_id,
            'old_chunks': 0,  # Для статистики
            'new_chunks': len(chunks)
        }
    
    def reindex_all(self, limit: int = None, batch_size: int = 5):
        """Переиндексирует все статьи"""
        
        # Создаём бэкап
        self.backup_existing_chunks()
        
        # Получаем статьи
        papers = self.get_papers_for_reindexing(limit)
        
        if not papers:
            logger.warning("No papers found for reindexing")
            return
        
        # Переиндексируем батчами
        total_papers = len(papers)
        total_old_chunks = 0
        total_new_chunks = 0
        
        for i in range(0, total_papers, batch_size):
            batch = papers[i:i+batch_size]
            logger.info(f"Processing batch {i//batch_size + 1}/{(total_papers + batch_size - 1)//batch_size}")
            
            for paper in batch:
                try:
                    result = self.reindex_paper(paper)
                    total_old_chunks += result['old_chunks']
                    total_new_chunks += result['new_chunks']
                except Exception as e:
                    logger.error(f"Error reindexing paper {paper['arxiv_id']}: {e}")
                    continue
            
            # Коммитим после каждого батча
            self.conn.commit()
            logger.info(f"Committed batch {i//batch_size + 1}")
        
        # Финальная статистика
        logger.info("=" * 80)
        logger.info("Reindexing completed!")
        logger.info(f"Papers processed: {total_papers}")
        logger.info(f"New chunks created: {total_new_chunks}")
        logger.info(f"Average chunks per paper: {total_new_chunks/total_papers:.1f}")
    
    def compare_chunk_quality(self, sample_size: int = 10):
        """Сравнивает качество старых и новых чанков"""
        logger.info("Comparing chunk quality...")
        
        # Получаем примеры новых чанков
        self.cur.execute("""
            SELECT 
                pc.chunk_text,
                pc.section_title,
                rp.arxiv_id
            FROM paper_chunks pc
            JOIN raw_papers rp ON pc.paper_id = rp.id
            ORDER BY pc.created_at DESC
            LIMIT %s
        """, (sample_size,))
        
        new_chunks = self.cur.fetchall()
        
        # Анализируем качество
        good_chunks = 0
        for chunk_text, section, arxiv_id in new_chunks:
            # Проверяем качество
            has_context = "[" in chunk_text[:100]  # Проверяем наличие контекста
            good_length = 500 < len(chunk_text) < 3000
            has_section = section is not None
            
            if has_context and good_length and has_section:
                good_chunks += 1
        
        quality_score = (good_chunks / sample_size) * 100
        logger.info(f"Quality score: {quality_score:.1f}% ({good_chunks}/{sample_size} good chunks)")
        
        return quality_score
    
    def close(self):
        """Закрывает соединения"""
        self.cur.close()
        self.conn.close()


def main():
    """Основная функция"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Reindex papers with improved chunking')
    parser.add_argument('--limit', type=int, help='Limit number of papers to reindex')
    parser.add_argument('--test', action='store_true', help='Test mode - reindex only 2 papers')
    parser.add_argument('--compare', action='store_true', help='Compare chunk quality after reindexing')
    
    args = parser.parse_args()
    
    reindexer = PaperReindexer()
    
    try:
        if args.test:
            logger.info("Running in test mode - reindexing 2 papers")
            reindexer.reindex_all(limit=2)
        else:
            reindexer.reindex_all(limit=args.limit)
        
        if args.compare:
            quality = reindexer.compare_chunk_quality()
            logger.info(f"Final quality score: {quality:.1f}%")
    
    finally:
        reindexer.close()


if __name__ == "__main__":
    main()