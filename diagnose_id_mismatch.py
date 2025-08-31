#!/usr/bin/env python3
"""
Диагностика проблемы несоответствия ID между компонентами системы
"""

import hashlib
import psycopg2
from pathlib import Path
import re
from collections import defaultdict

def generate_id_md5(text: str) -> int:
    """Generate ID using MD5 (as in qdrant_manager.py)"""
    return int(hashlib.md5(text.encode()).hexdigest()[:16], 16)

def generate_id_sha256(text: str) -> int:
    """Generate ID using SHA256 (potential alternative)"""
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)

def analyze_files():
    """Analyze all Python files for ID generation patterns"""
    print("=" * 80)
    print("📁 АНАЛИЗ ФАЙЛОВ НА ГЕНЕРАЦИЮ ID")
    print("=" * 80)
    
    files_to_check = [
        'qdrant_manager.py',
        'main.py', 
        'postgres_manager.py',
        'fix_sync_issues.py',
        'sync_single_paper.py',
        'sync_manager.py',
        'reindex_papers.py'
    ]
    
    patterns = {
        'with_chunk': re.compile(r'f".*\{.*arxiv.*\}.*_chunk_.*\{.*\}"'),
        'without_chunk': re.compile(r'f".*\{.*arxiv.*\}_\{.*(?!chunk).*\}"'),
        'md5_usage': re.compile(r'hashlib\.md5'),
        'sha256_usage': re.compile(r'hashlib\.sha256'),
        'generate_point_id': re.compile(r'_generate_point_id')
    }
    
    results = defaultdict(lambda: defaultdict(list))
    
    for filename in files_to_check:
        filepath = Path(filename)
        if filepath.exists():
            with open(filepath, 'r') as f:
                lines = f.readlines()
                for i, line in enumerate(lines, 1):
                    for pattern_name, pattern in patterns.items():
                        if pattern.search(line):
                            results[filename][pattern_name].append((i, line.strip()))
    
    # Print results
    for filename, findings in results.items():
        print(f"\n📄 {filename}:")
        for pattern_name, occurrences in findings.items():
            if occurrences:
                print(f"  {pattern_name}:")
                for line_num, line_text in occurrences[:3]:  # Show first 3
                    print(f"    Line {line_num}: {line_text[:80]}...")

def check_database():
    """Check actual data in PostgreSQL"""
    print("\n" + "=" * 80)
    print("🗄️  ПРОВЕРКА POSTGRESQL")
    print("=" * 80)
    
    try:
        conn = psycopg2.connect(
            dbname='arxiv_raw_data',
            user='skynet',
            host='localhost'
        )
        cur = conn.cursor()
        
        # Check sample qdrant_point_ids
        cur.execute("""
            SELECT DISTINCT 
                substring(qdrant_point_id, 1, 20) as id_prefix,
                COUNT(*) as count
            FROM paper_chunks
            WHERE qdrant_point_id IS NOT NULL
            GROUP BY id_prefix
            ORDER BY count DESC
            LIMIT 5
        """)
        
        print("\nСэмплы qdrant_point_id из БД:")
        for prefix, count in cur.fetchall():
            print(f"  {prefix}... (count: {count})")
        
        # Check specific paper
        test_arxiv_id = '2508.19244'
        cur.execute("""
            SELECT pc.chunk_index, pc.qdrant_point_id
            FROM paper_chunks pc
            JOIN raw_papers p ON pc.paper_id = p.id
            WHERE p.arxiv_id = %s
            ORDER BY pc.chunk_index
            LIMIT 3
        """, (test_arxiv_id,))
        
        print(f"\nЧанки для arxiv_id {test_arxiv_id}:")
        for chunk_idx, qdrant_id in cur.fetchall():
            print(f"  Chunk {chunk_idx}: {qdrant_id}")
            
            # Check what ID would be generated
            format_with_chunk = f"{test_arxiv_id}_chunk_{chunk_idx}"
            format_without_chunk = f"{test_arxiv_id}_{chunk_idx}"
            
            id_with_chunk = generate_id_md5(format_with_chunk)
            id_without_chunk = generate_id_md5(format_without_chunk)
            
            print(f"    Если бы использовался формат WITH 'chunk': {format_with_chunk}")
            print(f"      MD5 ID: {id_with_chunk}")
            print(f"    Если бы использовался формат WITHOUT 'chunk': {format_without_chunk}")
            print(f"      MD5 ID: {id_without_chunk}")
            print(f"    Хранится в БД: {qdrant_id}")
            print(f"    Соответствие: {'WITHOUT chunk' if qdrant_id == format_without_chunk else 'НЕ СООТВЕТСТВУЕТ'}")
        
        cur.close()
        conn.close()
        
    except Exception as e:
        print(f"Ошибка подключения к PostgreSQL: {e}")

def demonstrate_problem():
    """Demonstrate the core ID mismatch problem"""
    print("\n" + "=" * 80)
    print("⚠️  ДЕМОНСТРАЦИЯ ПРОБЛЕМЫ")
    print("=" * 80)
    
    test_cases = [
        ('2508.19244', 0),
        ('2508.19242', 34),
    ]
    
    for arxiv_id, chunk_index in test_cases:
        print(f"\nДля arxiv_id={arxiv_id}, chunk_index={chunk_index}:")
        
        # Format used in main.py and stored in PostgreSQL
        format_main = f"{arxiv_id}_{chunk_index}"
        id_main = generate_id_md5(format_main)
        
        # Format used in qdrant_manager.py
        format_qdrant = f"{arxiv_id}_chunk_{chunk_index}"
        id_qdrant = generate_id_md5(format_qdrant)
        
        print(f"  main.py использует: '{format_main}'")
        print(f"    → MD5 ID: {id_main}")
        print(f"  qdrant_manager.py использует: '{format_qdrant}'")
        print(f"    → MD5 ID: {id_qdrant}")
        print(f"  ID совпадают? {id_main == id_qdrant} ❌" if id_main != id_qdrant else "  ID совпадают? True ✅")

def main():
    """Run full diagnostics"""
    print("\n" + "🔍 ДИАГНОСТИКА ПРОБЛЕМЫ НЕСООТВЕТСТВИЯ ID В СИСТЕМЕ ARXIV COLLECTOR")
    print("=" * 80)
    
    # 1. Analyze files
    analyze_files()
    
    # 2. Check database
    check_database()
    
    # 3. Demonstrate problem
    demonstrate_problem()
    
    # 4. Summary
    print("\n" + "=" * 80)
    print("📊 ИТОГОВЫЙ ВЫВОД")
    print("=" * 80)
    print("""
ПРОБЛЕМА:
1. main.py сохраняет в PostgreSQL формат БЕЗ 'chunk': '{arxiv_id}_{chunk_index}'
2. qdrant_manager.py генерирует ID с форматом С 'chunk': '{arxiv_id}_chunk_{chunk_index}'
3. Из-за этого ID не совпадают и данные "теряются"

ФАЙЛЫ С НЕСООТВЕТСТВИЕМ:
- main.py: строки 898, 926 - использует формат БЕЗ 'chunk'
- qdrant_manager.py: строки 207, 417, 569, 1353 - использует формат С 'chunk'
- fix_sync_issues.py: строка 290 - использует формат БЕЗ 'chunk'
- sync_single_paper.py: строка 102 - использует формат БЕЗ 'chunk'
- sync_manager.py: строка 91 - использует формат БЕЗ 'chunk'
- reindex_papers.py: строка 207 - использует формат БЕЗ 'chunk'

РЕШЕНИЕ:
Необходимо унифицировать формат во всех файлах. Рекомендуется:
1. Выбрать единый формат (например, БЕЗ 'chunk' как в PostgreSQL)
2. Обновить qdrant_manager.py чтобы использовать тот же формат
3. Проверить и обновить все остальные файлы
4. Переиндексировать существующие данные в Qdrant с правильными ID
""")

if __name__ == "__main__":
    main()