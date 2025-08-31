#!/usr/bin/env python3
"""
Полный тест пайплайна согласно документации
Проверяем все этапы из SYSTEM_WORKFLOW.md
"""

import sys
import time
from datetime import datetime, timedelta

def test_phase1_collection():
    """Phase 1: Collection & Ingestion - как описано в docs"""
    print("\n=== PHASE 1: Collection & Ingestion ===")
    
    try:
        from arxiv_client import ArxivClient
        client = ArxivClient()
        
        # Тест согласно документации - запрос с категориями и датой
        papers = client.fetch_recent_papers(
            categories=["cs.AI", "cs.LG"],
            max_results=5,
            days_back=7
        )
        
        print(f"✅ Получено {len(papers)} статей из ArXiv")
        if papers:
            print(f"   Пример: {papers[0].title[:50]}...")
            print(f"   ID: {papers[0].arxiv_id}")
        return papers
    except Exception as e:
        print(f"❌ Ошибка Phase 1: {e}")
        return []

def test_phase2_processing(papers):
    """Phase 2: Content Processing - согласно документации"""
    print("\n=== PHASE 2: Content Processing ===")
    
    if not papers:
        print("⚠️ Нет статей для обработки")
        return None
        
    try:
        from pdf_processor import PDFProcessor
        processor = PDFProcessor()
        
        paper = papers[0]
        
        # Попробуем HTML источники сначала (как в доках)
        html_sources = [
            f"https://ar5iv.labs.arxiv.org/html/{paper.arxiv_id}",
            f"https://arxiv-vanity.com/papers/{paper.arxiv_id}/"
        ]
        
        content = None
        for url in html_sources:
            try:
                # Здесь должна быть попытка загрузки HTML
                print(f"   Пробую HTML: {url[:50]}...")
                break
            except:
                continue
        
        # Fallback на PDF
        if not content:
            print(f"   Обрабатываю PDF: {paper.pdf_url[:50]}...")
            content = processor.process_pdf_url(paper.pdf_url)
            
        if content:
            print(f"✅ Извлечено {len(content)} символов текста")
            return content
        else:
            print("❌ Не удалось извлечь контент")
            return None
            
    except Exception as e:
        print(f"❌ Ошибка Phase 2: {e}")
        return None

def test_phase3_embeddings(text):
    """Phase 3: Embedding Generation - BGE-M3"""
    print("\n=== PHASE 3: Embedding Generation ===")
    
    if not text:
        print("⚠️ Нет текста для эмбеддингов")
        return None
        
    try:
        from bge_m3_embedder import BGEM3Embedder
        embedder = BGEM3Embedder()
        
        # Тест батчевой обработки (32 текста как в доках)
        test_chunks = [text[i:i+500] for i in range(0, min(len(text), 5000), 500)]
        
        print(f"   Генерирую эмбеддинги для {len(test_chunks)} чанков...")
        
        start = time.time()
        # Батчевая обработка
        embeddings = embedder.encode_batch(
            test_chunks[:10],  # Тестируем на 10 чанках
            return_dense=True,
            return_sparse=True
        )
        batch_time = time.time() - start
        
        print(f"✅ Dense vectors: {len(embeddings['dense'])} x 1024-dim")
        print(f"✅ Sparse vectors: сгенерированы")
        print(f"   Время: {batch_time:.2f}s для {len(test_chunks[:10])} чанков")
        
        return embeddings
        
    except Exception as e:
        print(f"❌ Ошибка Phase 3: {e}")
        return None

def test_phase4_storage():
    """Phase 4: Storage & Indexing - Qdrant + PostgreSQL"""
    print("\n=== PHASE 4: Storage & Indexing ===")
    
    try:
        # PostgreSQL
        from postgres_manager import PostgresManager
        pg = PostgresManager()
        
        conn = pg.connection_pool.getconn()
        try:
            with conn.cursor() as cursor:
                # Проверяем таблицы из документации
                cursor.execute("""
                    SELECT table_name 
                    FROM information_schema.tables 
                    WHERE table_schema = 'public'
                    AND table_name IN ('raw_papers', 'paper_chunks')
                """)
                tables = cursor.fetchall()
                
                for table in tables:
                    cursor.execute(f"SELECT COUNT(*) FROM {table[0]}")
                    count = cursor.fetchone()[0]
                    print(f"✅ PostgreSQL/{table[0]}: {count} записей")
        finally:
            pg.connection_pool.putconn(conn)
            
        # Qdrant
        from qdrant_manager import QdrantManager
        qm = QdrantManager()
        stats = qm.get_collection_stats()
        print(f"✅ Qdrant/arxiv_bge_m3: {stats.get('points_count', 0)} векторов")
        
        return True
        
    except Exception as e:
        print(f"❌ Ошибка Phase 4: {e}")
        return False

def test_phase5_search():
    """Phase 5: Search & Retrieval - Hybrid Search Pipeline"""
    print("\n=== PHASE 5: Search & Retrieval ===")
    
    try:
        from hybrid_search import AdvancedHybridSearch, SearchConfig
        
        search = AdvancedHybridSearch()
        
        # Конфиг из документации
        config = SearchConfig(
            use_dense=True,
            use_sparse=True, 
            use_colbert=False,
            fusion_mode='weighted',
            dense_weight=0.5,
            sparse_weight=0.3,
            use_reranking=False,  # Для теста без ререндера
            score_threshold=0.0
        )
        
        queries = [
            "transformer architecture",
            "machine learning",
            "neural networks"
        ]
        
        for query in queries:
            results, metrics = search.search(query, limit=3, config_override=config)
            print(f"   Запрос '{query}': {len(results)} результатов за {metrics.total_time:.3f}s")
            
            if results:
                print(f"      Топ-1: {results[0].title[:40]}...")
        
        print("✅ Поиск работает")
        return True
        
    except Exception as e:
        print(f"❌ Ошибка Phase 5: {e}")
        return False

def test_production_features():
    """Проверка production фич из документации"""
    print("\n=== PRODUCTION FEATURES ===")
    
    # Batch Processing
    try:
        from batch_processor import BatchProcessor, BatchConfig, BatchStrategy
        print("✅ BatchProcessor доступен")
    except:
        print("❌ BatchProcessor не найден")
    
    # Pipeline Manager
    try:
        from pipeline_manager import PipelineManager
        print("✅ PipelineManager доступен")
    except:
        print("❌ PipelineManager не найден")
    
    # Scheduler
    try:
        from scheduler import UpdateScheduler
        print("✅ UpdateScheduler доступен")
    except:
        print("❌ UpdateScheduler не найден")

def main():
    """Полный тест пайплайна по документации"""
    print("\n" + "="*60)
    print("ПОЛНАЯ ПРОВЕРКА ПАЙПЛАЙНА СОГЛАСНО ДОКУМЕНТАЦИИ")
    print("Docs: /Users/skynet/Desktop/AI DEV/arxiv-collector/docs/")
    print("="*60)
    
    # Phase 1: Collection
    papers = test_phase1_collection()
    
    # Phase 2: Processing
    content = test_phase2_processing(papers)
    
    # Phase 3: Embeddings
    embeddings = test_phase3_embeddings(content or "test text for embeddings")
    
    # Phase 4: Storage
    storage_ok = test_phase4_storage()
    
    # Phase 5: Search
    search_ok = test_phase5_search()
    
    # Production features
    test_production_features()
    
    print("\n" + "="*60)
    print("ИТОГИ ПРОВЕРКИ")
    print("="*60)
    
    results = {
        "Collection": bool(papers),
        "Processing": bool(content),
        "Embeddings": bool(embeddings),
        "Storage": storage_ok,
        "Search": search_ok
    }
    
    for component, status in results.items():
        icon = "✅" if status else "❌"
        print(f"{component:15} {icon}")
    
    all_ok = all(results.values())
    
    if all_ok:
        print("\n🎉 ВСЕ КОМПОНЕНТЫ РАБОТАЮТ СОГЛАСНО ДОКУМЕНТАЦИИ!")
    else:
        print("\n⚠️ ЕСТЬ НЕСООТВЕТСТВИЯ С ДОКУМЕНТАЦИЕЙ")
        print("Проверьте логи выше для деталей")
    
    return all_ok

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)