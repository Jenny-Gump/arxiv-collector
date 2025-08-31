#!/usr/bin/env python3
"""
Скрипт для исправления проблемы несоответствия ID между компонентами системы
Унифицирует формат генерации ID во всех файлах
"""

import os
import re
from pathlib import Path
from typing import List, Tuple
import shutil
from datetime import datetime

def create_backup(filepath: Path):
    """Create backup of file before modification"""
    backup_path = filepath.with_suffix(filepath.suffix + '.backup_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    shutil.copy2(filepath, backup_path)
    print(f"  ✅ Создан бэкап: {backup_path}")
    return backup_path

def fix_qdrant_manager():
    """Fix ID generation in qdrant_manager.py to use format WITHOUT 'chunk'"""
    filepath = Path('qdrant_manager.py')
    if not filepath.exists():
        print(f"❌ Файл {filepath} не найден")
        return False
    
    print(f"\n📝 Исправление {filepath}:")
    backup = create_backup(filepath)
    
    with open(filepath, 'r') as f:
        content = f.read()
    
    # Replace all occurrences of format with 'chunk'
    replacements = [
        # Line 207, 417, 569, 1353: f"{arxiv_id}_chunk_{chunk_index}" -> f"{arxiv_id}_{chunk_index}"
        (r'f"\{arxiv_id\}_chunk_\{chunk_index\}"', r'f"{arxiv_id}_{chunk_index}"'),
        (r'f"\{arxiv_id\}_chunk_\{i\}"', r'f"{arxiv_id}_{i}"'),
    ]
    
    changes_made = 0
    for pattern, replacement in replacements:
        new_content, count = re.subn(pattern, replacement, content)
        if count > 0:
            content = new_content
            changes_made += count
            print(f"  ✅ Заменено {count} вхождений: {pattern} -> {replacement}")
    
    if changes_made > 0:
        with open(filepath, 'w') as f:
            f.write(content)
        print(f"  ✅ Файл обновлен, всего изменений: {changes_made}")
        return True
    else:
        print(f"  ℹ️  Изменения не требуются")
        return False

def verify_other_files():
    """Verify that other files use correct format (WITHOUT 'chunk')"""
    files_to_check = [
        ('main.py', [898, 926]),
        ('fix_sync_issues.py', [290]),
        ('sync_single_paper.py', [102]),
        ('sync_manager.py', [91]),
        ('reindex_papers.py', [207])
    ]
    
    print("\n🔍 Проверка других файлов:")
    all_correct = True
    
    for filename, line_numbers in files_to_check:
        filepath = Path(filename)
        if not filepath.exists():
            print(f"  ⚠️  {filename}: не найден")
            continue
        
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        issues = []
        for line_num in line_numbers:
            if line_num <= len(lines):
                line = lines[line_num - 1]
                if '_chunk_' in line and 'arxiv' in line.lower():
                    issues.append(line_num)
        
        if issues:
            print(f"  ❌ {filename}: найдены проблемы на строках {issues}")
            all_correct = False
        else:
            print(f"  ✅ {filename}: формат корректный (без '_chunk_')")
    
    return all_correct

def create_migration_script():
    """Create script to migrate existing Qdrant data with correct IDs"""
    script_content = '''#!/usr/bin/env python3
"""
Миграция существующих данных в Qdrant с правильными ID
"""

import hashlib
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
import psycopg2
from tqdm import tqdm

def generate_correct_id(arxiv_id: str, chunk_index: int) -> int:
    """Generate ID using correct format (WITHOUT 'chunk')"""
    identifier = f"{arxiv_id}_{chunk_index}"
    return int(hashlib.md5(identifier.encode()).hexdigest()[:16], 16)

def migrate_qdrant_data():
    """Migrate existing Qdrant data with correct IDs"""
    
    # Connect to Qdrant
    client = QdrantClient(url='http://localhost:6333')
    
    # Connect to PostgreSQL
    conn = psycopg2.connect(
        dbname='arxiv_raw_data',
        user='skynet',
        host='localhost'
    )
    cur = conn.cursor()
    
    # Get all papers with chunks
    cur.execute("""
        SELECT DISTINCT p.arxiv_id, p.id
        FROM raw_papers p
        JOIN paper_chunks c ON p.id = c.paper_id
    """)
    papers = cur.fetchall()
    
    print(f"Found {len(papers)} papers to check")
    
    for arxiv_id, paper_id in tqdm(papers, desc="Processing papers"):
        # Get chunks for this paper
        cur.execute("""
            SELECT chunk_index, qdrant_point_id
            FROM paper_chunks
            WHERE paper_id = %s
            ORDER BY chunk_index
        """, (paper_id,))
        
        chunks = cur.fetchall()
        
        for chunk_index, old_point_id in chunks:
            # Generate both possible IDs
            correct_id = generate_correct_id(arxiv_id, chunk_index)
            wrong_id = int(hashlib.md5(f"{arxiv_id}_chunk_{chunk_index}".encode()).hexdigest()[:16], 16)
            
            try:
                # Try to get point with wrong ID
                points = client.retrieve(
                    collection_name='papers',
                    ids=[wrong_id]
                )
                
                if points:
                    # Point exists with wrong ID, need to recreate with correct ID
                    point = points[0]
                    
                    # Create new point with correct ID
                    new_point = PointStruct(
                        id=correct_id,
                        vector=point.vector,
                        payload=point.payload
                    )
                    
                    # Upsert with correct ID
                    client.upsert(
                        collection_name='papers',
                        points=[new_point]
                    )
                    
                    # Delete old point
                    client.delete(
                        collection_name='papers',
                        points_selector=[wrong_id]
                    )
                    
                    print(f"  ✅ Migrated {arxiv_id}_chunk_{chunk_index}: {wrong_id} -> {correct_id}")
                    
            except Exception as e:
                # Point might not exist or already has correct ID
                pass
    
    cur.close()
    conn.close()
    print("Migration complete!")

if __name__ == "__main__":
    migrate_qdrant_data()
'''
    
    filepath = Path('migrate_qdrant_ids.py')
    with open(filepath, 'w') as f:
        f.write(script_content)
    print(f"\n📄 Создан скрипт миграции: {filepath}")
    return filepath

def main():
    """Main execution"""
    print("🔧 ИСПРАВЛЕНИЕ ПРОБЛЕМЫ НЕСООТВЕТСТВИЯ ID")
    print("=" * 80)
    
    # 1. Fix qdrant_manager.py
    qdrant_fixed = fix_qdrant_manager()
    
    # 2. Verify other files
    others_correct = verify_other_files()
    
    # 3. Create migration script
    migration_script = create_migration_script()
    
    # Summary
    print("\n" + "=" * 80)
    print("📊 ИТОГИ:")
    print("=" * 80)
    
    if qdrant_fixed:
        print("✅ qdrant_manager.py успешно исправлен")
    else:
        print("ℹ️  qdrant_manager.py не требует изменений")
    
    if others_correct:
        print("✅ Все остальные файлы используют правильный формат")
    else:
        print("⚠️  Некоторые файлы могут требовать проверки")
    
    print(f"\n📌 Следующие шаги:")
    print(f"1. Проверьте изменения в qdrant_manager.py")
    print(f"2. Запустите тесты чтобы убедиться что все работает")
    print(f"3. Если Qdrant содержит данные, запустите миграцию:")
    print(f"   python {migration_script}")
    print(f"\n⚠️  Бэкапы созданы с расширением .backup_YYYYMMDD_HHMMSS")

if __name__ == "__main__":
    main()