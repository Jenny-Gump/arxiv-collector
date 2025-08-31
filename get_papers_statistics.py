#!/usr/bin/env python3
"""Get detailed statistics about papers in the database"""

import psycopg2
from psycopg2.extras import RealDictCursor
import config
from datetime import datetime

def get_papers_statistics():
    """Get comprehensive statistics about papers"""
    
    # Database connection
    db_config = {
        'host': config.POSTGRES_HOST,
        'port': config.POSTGRES_PORT,
        'database': config.POSTGRES_DATABASE,
        'user': config.POSTGRES_USER,
        'password': config.POSTGRES_PASSWORD if config.POSTGRES_PASSWORD else None
    }
    
    conn = psycopg2.connect(**db_config)
    cur = conn.cursor(cursor_factory=RealDictCursor)
    
    print("=" * 100)
    print("📊 СТАТИСТИКА ПО СТАТЬЯМ В БАЗЕ ДАННЫХ")
    print("=" * 100)
    
    # Get papers with size and image count
    query = """
        SELECT 
            p.arxiv_id,
            p.title,
            p.source_type,
            p.full_text_size,
            p.pdf_url,
            p.html_url,
            p.abs_url,
            p.processing_status,
            p.created_at,
            COUNT(DISTINCT i.id) as image_count,
            COUNT(DISTINCT c.id) as chunk_count
        FROM raw_papers p
        LEFT JOIN raw_images i ON p.id = i.paper_id
        LEFT JOIN paper_chunks c ON p.id = c.paper_id
        GROUP BY p.id, p.arxiv_id, p.title, p.source_type, p.full_text_size, 
                 p.pdf_url, p.html_url, p.abs_url, p.processing_status, p.created_at
        ORDER BY p.created_at DESC
    """
    
    cur.execute(query)
    papers = cur.fetchall()
    
    print(f"\n📚 Всего статей: {len(papers)}")
    print("-" * 100)
    
    total_size = 0
    total_images = 0
    total_chunks = 0
    papers_with_images = 0
    
    for idx, paper in enumerate(papers, 1):
        print(f"\n{idx}. ArXiv ID: {paper['arxiv_id']}")
        print(f"   📝 Заголовок: {paper['title'][:80]}{'...' if len(paper['title']) > 80 else ''}")
        print(f"   📊 Размер текста: {paper['full_text_size']:,} байт ({paper['full_text_size']/1024:.1f} KB)" if paper['full_text_size'] else "   📊 Размер текста: Не загружен")
        print(f"   🖼️  Изображений: {paper['image_count']}")
        print(f"   📄 Чанков: {paper['chunk_count']}")
        print(f"   🔗 Источник: {paper['source_type'] or 'Не указан'}")
        print(f"   ⚡ Статус: {paper['processing_status']}")
        
        # URLs
        if paper['pdf_url']:
            print(f"   📎 PDF: {paper['pdf_url']}")
        if paper['html_url']:
            print(f"   🌐 HTML: {paper['html_url']}")
        if paper['abs_url']:
            print(f"   📖 Abstract: {paper['abs_url']}")
        
        print(f"   📅 Добавлено: {paper['created_at'].strftime('%Y-%m-%d %H:%M')}")
        
        # Statistics
        if paper['full_text_size']:
            total_size += paper['full_text_size']
        total_images += paper['image_count']
        total_chunks += paper['chunk_count']
        if paper['image_count'] > 0:
            papers_with_images += 1
    
    # Summary statistics
    print("\n" + "=" * 100)
    print("📈 ОБЩАЯ СТАТИСТИКА:")
    print("=" * 100)
    print(f"📚 Всего статей: {len(papers)}")
    print(f"📊 Общий размер текстов: {total_size:,} байт ({total_size/1024/1024:.2f} MB)")
    print(f"📊 Средний размер статьи: {total_size/len(papers)/1024:.1f} KB" if papers else "N/A")
    print(f"🖼️  Всего изображений: {total_images}")
    print(f"🖼️  Статей с изображениями: {papers_with_images} ({papers_with_images/len(papers)*100:.1f}%)" if papers else "N/A")
    print(f"🖼️  Среднее кол-во изображений на статью: {total_images/len(papers):.2f}" if papers else "N/A")
    print(f"📄 Всего чанков: {total_chunks}")
    print(f"📄 Среднее кол-во чанков на статью: {total_chunks/len(papers):.1f}" if papers else "N/A")
    
    # Processing status breakdown
    print("\n📊 Статистика по статусам обработки:")
    cur.execute("""
        SELECT processing_status, COUNT(*) as count
        FROM raw_papers
        GROUP BY processing_status
        ORDER BY count DESC
    """)
    status_stats = cur.fetchall()
    for stat in status_stats:
        print(f"   {stat['processing_status']}: {stat['count']} статей")
    
    # Source type breakdown
    print("\n📊 Статистика по источникам:")
    cur.execute("""
        SELECT source_type, COUNT(*) as count
        FROM raw_papers
        WHERE source_type IS NOT NULL
        GROUP BY source_type
        ORDER BY count DESC
    """)
    source_stats = cur.fetchall()
    for stat in source_stats:
        print(f"   {stat['source_type']}: {stat['count']} статей")
    
    conn.close()

if __name__ == "__main__":
    get_papers_statistics()