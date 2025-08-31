#!/usr/bin/env python3
"""
Диагностика потерянных чанков между PostgreSQL и Qdrant
Находит все чанки которые есть в PostgreSQL но отсутствуют в Qdrant
"""

import os
import psycopg2
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from collections import defaultdict
import json
from datetime import datetime

load_dotenv()

def get_postgres_chunks():
    """Получить все чанки из PostgreSQL"""
    conn = psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        database=os.getenv('POSTGRES_DATABASE', 'arxiv_raw_data'),
        user=os.getenv('POSTGRES_USER', 'skynet'),
        password=os.getenv('POSTGRES_PASSWORD')
    )
    
    cur = conn.cursor()
    
    # Получаем все статьи и их чанки
    cur.execute("""
        SELECT 
            p.arxiv_id,
            p.id as paper_id,
            p.title,
            COUNT(c.id) as total_chunks,
            array_agg(c.chunk_index ORDER BY c.chunk_index) as chunk_indices
        FROM raw_papers p
        LEFT JOIN paper_chunks c ON p.id = c.paper_id
        GROUP BY p.id, p.arxiv_id, p.title
        ORDER BY p.arxiv_id
    """)
    
    papers = {}
    for row in cur.fetchall():
        arxiv_id, paper_id, title, total_chunks, chunk_indices = row
        papers[arxiv_id] = {
            'paper_id': str(paper_id),
            'title': title[:60] + '...' if len(title) > 60 else title,
            'total_chunks': total_chunks,
            'chunk_indices': chunk_indices if chunk_indices[0] is not None else []
        }
    
    cur.close()
    conn.close()
    
    return papers

def get_qdrant_chunks():
    """Получить все чанки из Qdrant"""
    client = QdrantClient(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY')
    )
    
    # Собираем все чанки по статьям
    papers_chunks = defaultdict(set)
    
    offset = None
    total_checked = 0
    
    print("📡 Сканирую Qdrant коллекцию...")
    
    while True:
        result = client.scroll(
            collection_name='arxiv_bge_m3',
            limit=100,
            offset=offset,
            with_payload=['arxiv_id', 'chunk_index'],
            with_vectors=False
        )
        
        points, offset = result
        
        if not points:
            break
            
        for point in points:
            if point.payload:
                arxiv_id = point.payload.get('arxiv_id')
                chunk_index = point.payload.get('chunk_index')
                if arxiv_id and chunk_index is not None:
                    papers_chunks[arxiv_id].add(chunk_index)
        
        total_checked += len(points)
        
        if total_checked % 1000 == 0:
            print(f"  Проверено {total_checked} точек...")
        
        if offset is None:
            break
    
    print(f"✅ Всего проверено {total_checked} точек в Qdrant")
    
    return {arxiv_id: sorted(list(chunks)) for arxiv_id, chunks in papers_chunks.items()}

def diagnose_missing_chunks():
    """Основная функция диагностики"""
    
    print("=" * 80)
    print("🔍 ДИАГНОСТИКА ПОТЕРЯННЫХ ЧАНКОВ")
    print("=" * 80)
    print()
    
    # Получаем данные
    print("📊 Загрузка данных из PostgreSQL...")
    postgres_papers = get_postgres_chunks()
    print(f"✅ Найдено {len(postgres_papers)} статей в PostgreSQL")
    
    print()
    print("📊 Загрузка данных из Qdrant...")
    qdrant_chunks = get_qdrant_chunks()
    print(f"✅ Найдено {len(qdrant_chunks)} статей в Qdrant")
    
    # Анализ
    print()
    print("=" * 80)
    print("📈 АНАЛИЗ РАСХОЖДЕНИЙ")
    print("=" * 80)
    
    missing_papers = []  # Статьи полностью отсутствующие в Qdrant
    incomplete_papers = []  # Статьи с потерянными чанками
    complete_papers = []  # Статьи со всеми чанками
    
    total_pg_chunks = 0
    total_qd_chunks = 0
    total_missing_chunks = 0
    
    for arxiv_id, pg_data in postgres_papers.items():
        pg_chunks = set(pg_data['chunk_indices'])
        total_pg_chunks += len(pg_chunks)
        
        if arxiv_id not in qdrant_chunks:
            missing_papers.append({
                'arxiv_id': arxiv_id,
                'title': pg_data['title'],
                'chunks': len(pg_chunks)
            })
            total_missing_chunks += len(pg_chunks)
        else:
            qd_chunks = set(qdrant_chunks[arxiv_id])
            total_qd_chunks += len(qd_chunks)
            
            missing_chunks = pg_chunks - qd_chunks
            
            if missing_chunks:
                incomplete_papers.append({
                    'arxiv_id': arxiv_id,
                    'title': pg_data['title'],
                    'pg_chunks': len(pg_chunks),
                    'qd_chunks': len(qd_chunks),
                    'missing_chunks': sorted(list(missing_chunks)),
                    'missing_count': len(missing_chunks)
                })
                total_missing_chunks += len(missing_chunks)
            else:
                complete_papers.append(arxiv_id)
    
    # Вывод результатов
    print(f"\n📊 ОБЩАЯ СТАТИСТИКА:")
    print(f"  • Статей в PostgreSQL: {len(postgres_papers)}")
    print(f"  • Статей в Qdrant: {len(qdrant_chunks)}")
    print(f"  • Чанков в PostgreSQL: {total_pg_chunks}")
    print(f"  • Чанков в Qdrant: {total_qd_chunks}")
    print(f"  • Потерянных чанков: {total_missing_chunks} ({total_missing_chunks/total_pg_chunks*100:.1f}%)")
    
    print(f"\n📈 СТАТУС СТАТЕЙ:")
    print(f"  ✅ Полные: {len(complete_papers)} статей")
    print(f"  ⚠️ Неполные: {len(incomplete_papers)} статей")
    print(f"  ❌ Отсутствуют: {len(missing_papers)} статей")
    
    if missing_papers:
        print(f"\n❌ ПОЛНОСТЬЮ ОТСУТСТВУЮЩИЕ СТАТЬИ ({len(missing_papers)}):")
        for paper in missing_papers[:10]:
            print(f"  • {paper['arxiv_id']}: {paper['title']}")
            print(f"    Потеряно {paper['chunks']} чанков")
        if len(missing_papers) > 10:
            print(f"  ... и ещё {len(missing_papers) - 10} статей")
    
    if incomplete_papers:
        print(f"\n⚠️ СТАТЬИ С ПОТЕРЯННЫМИ ЧАНКАМИ ({len(incomplete_papers)}):")
        # Сортируем по количеству потерянных чанков
        incomplete_papers.sort(key=lambda x: x['missing_count'], reverse=True)
        
        for paper in incomplete_papers[:10]:
            print(f"\n  • {paper['arxiv_id']}: {paper['title']}")
            print(f"    В PostgreSQL: {paper['pg_chunks']} чанков")
            print(f"    В Qdrant: {paper['qd_chunks']} чанков")
            print(f"    Потеряно: {paper['missing_count']} чанков")
            if paper['missing_count'] <= 20:
                print(f"    Индексы потерянных: {paper['missing_chunks']}")
            else:
                print(f"    Индексы потерянных: {paper['missing_chunks'][:20]} ... и ещё {paper['missing_count'] - 20}")
        
        if len(incomplete_papers) > 10:
            print(f"\n  ... и ещё {len(incomplete_papers) - 10} статей с потерянными чанками")
    
    # Сохраняем отчёт
    report = {
        'timestamp': datetime.now().isoformat(),
        'statistics': {
            'total_papers_pg': len(postgres_papers),
            'total_papers_qd': len(qdrant_chunks),
            'total_chunks_pg': total_pg_chunks,
            'total_chunks_qd': total_qd_chunks,
            'missing_chunks': total_missing_chunks,
            'missing_percentage': round(total_missing_chunks/total_pg_chunks*100, 2) if total_pg_chunks > 0 else 0
        },
        'status': {
            'complete': len(complete_papers),
            'incomplete': len(incomplete_papers),
            'missing': len(missing_papers)
        },
        'missing_papers': missing_papers,
        'incomplete_papers': incomplete_papers[:50]  # Сохраняем только первые 50 для размера файла
    }
    
    report_file = f"missing_chunks_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Отчёт сохранён в {report_file}")
    
    # Рекомендации
    print()
    print("=" * 80)
    print("🔧 РЕКОМЕНДАЦИИ")
    print("=" * 80)
    
    if total_missing_chunks > 0:
        print(f"❗ Обнаружено {total_missing_chunks} потерянных чанков!")
        print(f"   Запустите recover_missing_chunks.py для восстановления")
    
    if missing_papers:
        print(f"❗ {len(missing_papers)} статей полностью отсутствуют в Qdrant")
        print(f"   Возможно они не были обработаны или произошла ошибка при загрузке")
    
    if incomplete_papers:
        most_affected = incomplete_papers[0]
        print(f"❗ Статья с наибольшими потерями: {most_affected['arxiv_id']}")
        print(f"   Потеряно {most_affected['missing_count']} из {most_affected['pg_chunks']} чанков")
    
    return report

if __name__ == "__main__":
    try:
        report = diagnose_missing_chunks()
    except Exception as e:
        print(f"❌ Ошибка при диагностике: {e}")
        import traceback
        traceback.print_exc()