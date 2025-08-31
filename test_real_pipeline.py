#!/usr/bin/env python3
"""
Проверка реального пайплайна - как он на самом деле работает
"""

import logging
import sys
from datetime import datetime, timedelta

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

def test_arxiv_search():
    """Тестируем реальный поиск в ArXiv"""
    logger.info("\n=== ТЕСТ ПОИСКА ARXIV ===")
    
    try:
        from arxiv_client import ArxivClient
        client = ArxivClient()
        
        # Используем реальный метод
        papers = client.search_papers(
            query="machine learning",
            max_results=3
        )
        
        logger.info(f"✅ Найдено {len(papers)} статей")
        
        for i, paper in enumerate(papers, 1):
            logger.info(f"\n{i}. {paper.title}")
            logger.info(f"   ID: {paper.arxiv_id}")
            logger.info(f"   Авторы: {', '.join(paper.authors[:2])}...")
            logger.info(f"   Дата: {paper.published_date.strftime('%Y-%m-%d')}")
            
        return papers
        
    except Exception as e:
        logger.error(f"❌ Ошибка поиска: {e}")
        return []

def test_postgres_storage(papers):
    """Проверяем сохранение в PostgreSQL"""
    logger.info("\n=== ТЕСТ POSTGRESQL ===")
    
    if not papers:
        logger.warning("Нет статей для сохранения")
        return False
        
    try:
        from postgres_manager import PostgresManager
        pg = PostgresManager()
        
        paper = papers[0]
        
        # Проверяем правильную таблицу
        conn = pg.connection_pool.getconn()
        try:
            with conn.cursor() as cursor:
                # Проверяем есть ли статья
                cursor.execute(
                    "SELECT id FROM raw_papers WHERE arxiv_id = %s",
                    (paper.arxiv_id,)
                )
                existing = cursor.fetchone()
                
                if existing:
                    logger.info(f"✅ Статья {paper.arxiv_id} уже есть в БД")
                else:
                    # Сохраняем новую
                    paper_id = pg.store_paper(paper.__dict__)
                    logger.info(f"✅ Статья сохранена с ID: {paper_id}")
                    
                # Считаем общее количество
                cursor.execute("SELECT COUNT(*) FROM raw_papers")
                count = cursor.fetchone()[0]
                logger.info(f"✅ Всего статей в БД: {count}")
                
        finally:
            pg.connection_pool.putconn(conn)
            
        return True
        
    except Exception as e:
        logger.error(f"❌ Ошибка PostgreSQL: {e}")
        return False

def test_qdrant_search():
    """Проверяем поиск в Qdrant напрямую"""
    logger.info("\n=== ТЕСТ QDRANT ПОИСКА ===")
    
    try:
        from qdrant_manager import QdrantManager
        from bge_m3_embedder import BGEM3Embedder
        
        qm = QdrantManager()
        embedder = BGEM3Embedder()
        
        # Генерируем эмбеддинги для запроса
        query = "machine learning"
        embeddings = embedder.encode_single(query, return_dense=True, return_sparse=True)
        
        # Поиск напрямую в Qdrant
        results = qm.search_similar(
            dense_vector=embeddings['dense'],
            sparse_vector=embeddings['sparse'],
            limit=5,
            score_threshold=0.0
        )
        
        logger.info(f"✅ Найдено {len(results)} результатов в Qdrant")
        
        for i, result in enumerate(results[:3], 1):
            logger.info(f"\n{i}. {result['title'][:50]}...")
            logger.info(f"   Score: {result['score']:.4f}")
            logger.info(f"   ID: {result['arxiv_id']}")
            
        return len(results) > 0
        
    except Exception as e:
        logger.error(f"❌ Ошибка Qdrant: {e}")
        return False

def test_processing_pipeline():
    """Тестируем обработку одной статьи"""
    logger.info("\n=== ТЕСТ ОБРАБОТКИ СТАТЬИ ===")
    
    try:
        from main import ArxivProcessor
        processor = ArxivProcessor()
        
        # Инициализируем компоненты
        processor.initialize_components()
        
        # Получаем одну статью
        from arxiv_client import ArxivClient
        client = ArxivClient()
        papers = client.search_papers("transformer", max_results=1)
        
        if not papers:
            logger.warning("Не найдено статей для обработки")
            return False
            
        paper = papers[0]
        logger.info(f"Обрабатываю: {paper.title[:60]}...")
        
        # Обработка
        success = processor.process_paper(paper)
        
        if success:
            logger.info("✅ Статья успешно обработана")
        else:
            logger.error("❌ Ошибка обработки статьи")
            
        return success
        
    except Exception as e:
        logger.error(f"❌ Ошибка пайплайна: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Полная проверка системы"""
    logger.info("\n" + "="*60)
    logger.info("ПРОВЕРКА РЕАЛЬНОГО ПАЙПЛАЙНА")
    logger.info("="*60)
    
    # 1. Поиск в ArXiv
    papers = test_arxiv_search()
    
    # 2. Сохранение в PostgreSQL
    postgres_ok = test_postgres_storage(papers)
    
    # 3. Поиск в Qdrant
    qdrant_ok = test_qdrant_search()
    
    # 4. Полная обработка
    # processing_ok = test_processing_pipeline()
    processing_ok = False  # Пропускаем пока, чтобы не зависало
    
    # Итоги
    logger.info("\n" + "="*60)
    logger.info("ИТОГИ")
    logger.info("="*60)
    
    results = {
        "ArXiv поиск": len(papers) > 0,
        "PostgreSQL": postgres_ok,
        "Qdrant поиск": qdrant_ok,
        "Обработка": processing_ok
    }
    
    for component, status in results.items():
        icon = "✅" if status else "❌"
        logger.info(f"{component:15} {icon}")
    
    all_ok = all(results.values())
    
    if all_ok:
        logger.info("\n🎉 СИСТЕМА РАБОТАЕТ!")
    else:
        logger.info("\n⚠️ ЕСТЬ ПРОБЛЕМЫ - СМОТРИ ВЫШЕ")
    
    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main())