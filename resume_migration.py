#!/usr/bin/env python3
"""
Продолжение миграции с места остановки
"""
import logging
from migrate_to_bge_m3 import BGEMigration

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def resume_migration():
    """Продолжить миграцию с проверкой прогресса"""
    migration = BGEMigration()
    
    # Проверяем текущий прогресс
    source_info = migration.client.get_collection(migration.source_collection)
    target_info = migration.client.get_collection(migration.target_collection)
    
    already_migrated = target_info.points_count
    total_to_migrate = source_info.points_count
    
    logger.info(f"📊 Статус миграции:")
    logger.info(f"   Уже мигрировано: {already_migrated}/{total_to_migrate}")
    logger.info(f"   Осталось: {total_to_migrate - already_migrated}")
    logger.info(f"   Прогресс: {already_migrated/total_to_migrate*100:.1f}%")
    
    if already_migrated >= total_to_migrate:
        logger.info("✅ Миграция уже завершена!")
        return True
    
    # Получаем ID уже мигрированных документов
    migrated_ids = set()
    offset = None
    while len(migrated_ids) < already_migrated:
        result = migration.client.scroll(
            collection_name=migration.target_collection,
            limit=100,
            offset=offset,
            with_payload=False,
            with_vectors=False
        )
        points, offset = result
        for point in points:
            migrated_ids.add(point.id)
        if not points:
            break
    
    logger.info(f"📝 Найдено {len(migrated_ids)} мигрированных ID")
    
    # Продолжаем миграцию, пропуская уже мигрированные
    from tqdm import tqdm
    import json
    from datetime import datetime
    from qdrant_client.models import PointStruct, SparseVector
    
    batch_size = 5  # Меньший размер батча для стабильности
    migrated = already_migrated
    offset = None
    
    with tqdm(initial=already_migrated, total=total_to_migrate, desc="Продолжение миграции") as pbar:
        while migrated < total_to_migrate:
            # Получаем следующий батч
            results = migration.client.scroll(
                collection_name=migration.source_collection,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
            
            points, offset = results
            if not points:
                break
            
            # Фильтруем уже мигрированные
            points_to_migrate = [p for p in points if p.id not in migrated_ids]
            
            if not points_to_migrate:
                continue
            
            # Подготовка текстов для кодирования
            texts_to_encode = []
            for point in points_to_migrate:
                payload = point.payload
                text_parts = []
                
                if payload.get('title'):
                    text_parts.append(f"Title: {payload['title']}")
                if payload.get('abstract'):
                    text_parts.append(f"Abstract: {payload['abstract']}")
                if payload.get('summary'):
                    text_parts.append(f"Summary: {payload['summary']}")
                
                text = " ".join(text_parts)
                texts_to_encode.append(text)
            
            # Кодирование
            if texts_to_encode:
                logger.info(f"Кодирование батча из {len(texts_to_encode)} документов...")
                embeddings = migration.embedder.encode_batch(
                    texts_to_encode,
                    return_dense=True,
                    return_sparse=True,
                    return_colbert=False
                )
                
                # Создание новых точек
                new_points = []
                for i, point in enumerate(points_to_migrate):
                    new_payload = point.payload.copy() if point.payload else {}
                    new_payload['migrated_at'] = datetime.now().isoformat()
                    new_payload['migration_source'] = migration.source_collection
                    
                    new_point = PointStruct(
                        id=point.id,
                        vector={
                            "dense": embeddings['dense'][i].tolist()
                        },
                        payload=new_payload
                    )
                    
                    if 'sparse' in embeddings and embeddings['sparse'][i]:
                        sparse_data = embeddings['sparse'][i]
                        new_point.vector["sparse"] = SparseVector(
                            indices=sparse_data['indices'],
                            values=sparse_data['values']
                        )
                    
                    new_points.append(new_point)
                
                # Загрузка в целевую коллекцию с повторными попытками
                max_retries = 3
                for retry in range(max_retries):
                    try:
                        migration.client.upsert(
                            collection_name=migration.target_collection,
                            points=new_points,
                            wait=True
                        )
                        break
                    except Exception as e:
                        if retry < max_retries - 1:
                            logger.warning(f"Ошибка загрузки, попытка {retry+1}/{max_retries}: {e}")
                            import time
                            time.sleep(5)  # Пауза перед повтором
                        else:
                            logger.error(f"Не удалось загрузить батч после {max_retries} попыток")
                            raise
                
                migrated += len(new_points)
                pbar.update(len(new_points))
                logger.info(f"Мигрировано {migrated}/{total_to_migrate} документов")
    
    # Финальная проверка
    target_info = migration.client.get_collection(migration.target_collection)
    logger.info(f"✅ Миграция завершена: {target_info.points_count} документов в {migration.target_collection}")
    
    # Сохранение отчёта
    report = {
        'timestamp': datetime.now().isoformat(),
        'source_collection': migration.source_collection,
        'target_collection': migration.target_collection,
        'source_count': total_to_migrate,
        'target_count': target_info.points_count,
        'success': target_info.points_count == total_to_migrate
    }
    
    with open('migration_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    return True

if __name__ == "__main__":
    try:
        success = resume_migration()
        if success:
            print("\n✅ Миграция успешно завершена!")
        else:
            print("\n⚠️ Миграция завершена с предупреждениями")
    except Exception as e:
        print(f"\n❌ Ошибка миграции: {e}")
        import traceback
        traceback.print_exc()