#!/usr/bin/env python3
"""
Простая проверка без загрузки моделей
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from postgres_manager import PostgresManager
from qdrant_manager import QdrantManager

print("=" * 60)
print("ПРОВЕРКА СИСТЕМЫ ИЗОБРАЖЕНИЙ")
print("=" * 60)

# 1. Проверяем БД
postgres = PostgresManager()
with postgres.get_connection() as conn:
    with conn.cursor() as cur:
        # Общая статистика
        cur.execute("""
            SELECT 
                COUNT(*) as total,
                COUNT(chunk_id) as with_chunks,
                COUNT(yandex_disk_url) as with_yandex,
                COUNT(yandex_full_path) as with_full_path
            FROM raw_images
        """)
        total, with_chunks, with_yandex, with_full_path = cur.fetchone()
        
        print(f"\n📊 PostgreSQL:")
        print(f"  Всего изображений: {total}")
        print(f"  Привязано к чанкам: {with_chunks} ({with_chunks*100//total if total else 0}%)")
        print(f"  На Яндекс.Диске: {with_yandex}")
        print(f"  С полным путем: {with_full_path}")
        
        # Проверяем связь с чанками
        cur.execute("""
            SELECT chunk_id, COUNT(*) as img_count
            FROM raw_images
            WHERE chunk_id IS NOT NULL
            GROUP BY chunk_id
            LIMIT 5
        """)
        
        print(f"\n🔗 Примеры привязки к чанкам:")
        for chunk_id, count in cur.fetchall():
            print(f"  Chunk {str(chunk_id)[:8]}...: {count} изображений")

# 2. Проверяем Qdrant
print(f"\n📦 Qdrant:")
qdrant = QdrantManager()

# Получаем несколько точек с изображениями
points, _ = qdrant.client.scroll(
    collection_name='arxiv_bge_m3',
    limit=100,
    with_payload=['chunk_id', 'image_positions']
)

chunks_with_positions = 0
total_positions = 0

for point in points:
    if point.payload.get('image_positions'):
        chunks_with_positions += 1
        total_positions += len(point.payload['image_positions'])

print(f"  Проверено точек: {len(points)}")
print(f"  С image_positions: {chunks_with_positions}")
print(f"  Всего позиций изображений: {total_positions}")

# 3. Проверяем соответствие
print(f"\n✅ ИТОГ:")
if with_chunks > 0 and with_chunks == total:
    print(f"  ✅ ВСЕ изображения привязаны к чанкам")
elif with_chunks > 0:
    print(f"  ⚠️  Только {with_chunks*100//total}% привязаны к чанкам")
else:
    print(f"  ❌ Изображения НЕ привязаны к чанкам")

if chunks_with_positions > 0:
    print(f"  ✅ Image positions сохраняются в Qdrant")
else:
    print(f"  ❌ Image positions НЕ найдены в Qdrant")

if with_yandex > 0:
    print(f"  ⚠️  Только {with_yandex} из {total} на Яндекс.Диске")
else:
    print(f"  ❌ Ни одного изображения на Яндекс.Диске")

print("=" * 60)