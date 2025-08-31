#!/usr/bin/env python3
"""
Автоматическая проверка консистентности между PostgreSQL и Qdrant
Запускать после каждого сбора данных для раннего обнаружения проблем
"""

import os
import sys
import psycopg2
from qdrant_client import QdrantClient
from dotenv import load_dotenv
import logging
from datetime import datetime
from typing import Dict, List, Tuple

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

load_dotenv()


class ConsistencyChecker:
    def __init__(self):
        """Инициализация подключений"""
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
        
        # Пороги для алертов
        self.WARNING_THRESHOLD = 0.02  # 2% расхождение - предупреждение
        self.CRITICAL_THRESHOLD = 0.05  # 5% расхождение - критично
    
    def check_counts(self) -> Dict:
        """Проверка количества записей"""
        cur = self.pg_conn.cursor()
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'status': 'ok',
            'postgres': {},
            'qdrant': {},
            'discrepancies': []
        }
        
        try:
            # PostgreSQL counts
            cur.execute("SELECT COUNT(*) FROM raw_papers")
            results['postgres']['papers'] = cur.fetchone()[0]
            
            cur.execute("SELECT COUNT(*) FROM paper_chunks")
            results['postgres']['chunks'] = cur.fetchone()[0]
            
            cur.execute("""
                SELECT COUNT(*) 
                FROM paper_chunks 
                WHERE enriched_text IS NOT NULL
            """)
            results['postgres']['enriched_chunks'] = cur.fetchone()[0]
            
            # Qdrant count
            info = self.qdrant_client.get_collection(self.collection_name)
            results['qdrant']['points'] = info.points_count
            
            # Проверка расхождений
            chunk_diff = abs(results['postgres']['chunks'] - results['qdrant']['points'])
            chunk_percent = chunk_diff / results['postgres']['chunks'] if results['postgres']['chunks'] > 0 else 0
            
            if chunk_percent > self.CRITICAL_THRESHOLD:
                results['status'] = 'critical'
                results['discrepancies'].append({
                    'type': 'chunk_count_mismatch',
                    'severity': 'critical',
                    'postgres_chunks': results['postgres']['chunks'],
                    'qdrant_points': results['qdrant']['points'],
                    'difference': chunk_diff,
                    'percent': f"{chunk_percent*100:.2f}%"
                })
            elif chunk_percent > self.WARNING_THRESHOLD:
                results['status'] = 'warning'
                results['discrepancies'].append({
                    'type': 'chunk_count_mismatch',
                    'severity': 'warning',
                    'postgres_chunks': results['postgres']['chunks'],
                    'qdrant_points': results['qdrant']['points'],
                    'difference': chunk_diff,
                    'percent': f"{chunk_percent*100:.2f}%"
                })
            
            # Проверка enriched текстов
            if results['postgres']['enriched_chunks'] < results['postgres']['chunks']:
                missing_enriched = results['postgres']['chunks'] - results['postgres']['enriched_chunks']
                results['discrepancies'].append({
                    'type': 'missing_enriched_text',
                    'severity': 'warning',
                    'missing_count': missing_enriched,
                    'percent': f"{(missing_enriched/results['postgres']['chunks'])*100:.2f}%"
                })
            
        except Exception as e:
            results['status'] = 'error'
            results['error'] = str(e)
            logger.error(f"Error checking counts: {e}")
        finally:
            cur.close()
        
        return results
    
    def check_sync_status(self) -> Dict:
        """Проверка статуса синхронизации"""
        cur = self.pg_conn.cursor()
        
        results = {
            'total_papers': 0,
            'synced_papers': 0,
            'pending_papers': [],
            'failed_papers': []
        }
        
        try:
            # Общее количество статей
            cur.execute("SELECT COUNT(*) FROM raw_papers")
            results['total_papers'] = cur.fetchone()[0]
            
            # Синхронизированные статьи
            cur.execute("""
                SELECT COUNT(*) 
                FROM qdrant_sync 
                WHERE sync_status = 'synced'
            """)
            results['synced_papers'] = cur.fetchone()[0]
            
            # Несинхронизированные статьи
            cur.execute("""
                SELECT p.arxiv_id, p.title, s.sync_status
                FROM raw_papers p
                LEFT JOIN qdrant_sync s ON p.id = s.paper_id
                WHERE s.sync_status != 'synced' OR s.sync_status IS NULL
                LIMIT 10
            """)
            
            for row in cur.fetchall():
                arxiv_id, title, status = row
                if status == 'failed':
                    results['failed_papers'].append({
                        'arxiv_id': arxiv_id,
                        'title': title[:50] + '...'
                    })
                else:
                    results['pending_papers'].append({
                        'arxiv_id': arxiv_id,
                        'title': title[:50] + '...',
                        'status': status or 'not_started'
                    })
            
        except Exception as e:
            logger.error(f"Error checking sync status: {e}")
        finally:
            cur.close()
        
        return results
    
    def check_data_integrity(self) -> Dict:
        """Проверка целостности данных"""
        cur = self.pg_conn.cursor()
        
        results = {
            'orphaned_chunks': 0,
            'duplicate_arxiv_ids': [],
            'invalid_data': []
        }
        
        try:
            # Проверка орфанных чанков
            cur.execute("""
                SELECT COUNT(*) 
                FROM paper_chunks c
                WHERE NOT EXISTS (
                    SELECT 1 FROM raw_papers p 
                    WHERE p.id = c.paper_id
                )
            """)
            results['orphaned_chunks'] = cur.fetchone()[0]
            
            # Проверка дубликатов arxiv_id
            cur.execute("""
                SELECT arxiv_id, COUNT(*) as cnt
                FROM raw_papers
                GROUP BY arxiv_id
                HAVING COUNT(*) > 1
            """)
            
            for row in cur.fetchall():
                results['duplicate_arxiv_ids'].append({
                    'arxiv_id': row[0],
                    'count': row[1]
                })
            
            # Проверка невалидных данных
            cur.execute("""
                SELECT arxiv_id
                FROM raw_papers
                WHERE title IS NULL 
                   OR abstract IS NULL
                   OR full_text IS NULL
                   OR LENGTH(full_text) < 100
                LIMIT 10
            """)
            
            for row in cur.fetchall():
                results['invalid_data'].append(row[0])
            
        except Exception as e:
            logger.error(f"Error checking data integrity: {e}")
        finally:
            cur.close()
        
        return results
    
    def generate_report(self) -> None:
        """Генерация полного отчета"""
        print("=" * 80)
        print("📊 ОТЧЕТ О КОНСИСТЕНТНОСТИ ДАННЫХ")
        print("=" * 80)
        print(f"Время проверки: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print()
        
        # 1. Проверка количества
        counts = self.check_counts()
        
        print("1️⃣ КОЛИЧЕСТВО ЗАПИСЕЙ:")
        print("-" * 40)
        print(f"PostgreSQL:")
        print(f"  • Статей: {counts['postgres']['papers']}")
        print(f"  • Чанков: {counts['postgres']['chunks']}")
        print(f"  • С enriched text: {counts['postgres']['enriched_chunks']}")
        print(f"Qdrant:")
        print(f"  • Точек: {counts['qdrant']['points']}")
        
        if counts['discrepancies']:
            print("\n⚠️ ОБНАРУЖЕНЫ РАСХОЖДЕНИЯ:")
            for disc in counts['discrepancies']:
                icon = "🔴" if disc['severity'] == 'critical' else "🟡"
                print(f"{icon} {disc['type']}: {disc.get('percent', 'N/A')}")
                if disc['type'] == 'chunk_count_mismatch':
                    print(f"   PostgreSQL: {disc['postgres_chunks']}, Qdrant: {disc['qdrant_points']}")
                    print(f"   Разница: {disc['difference']} chunks")
        else:
            print("\n✅ Количество записей соответствует")
        
        # 2. Статус синхронизации
        print("\n2️⃣ СТАТУС СИНХРОНИЗАЦИИ:")
        print("-" * 40)
        
        sync = self.check_sync_status()
        sync_percent = (sync['synced_papers'] / sync['total_papers'] * 100) if sync['total_papers'] > 0 else 0
        
        print(f"Синхронизировано: {sync['synced_papers']}/{sync['total_papers']} ({sync_percent:.1f}%)")
        
        if sync_percent < 100:
            if sync['pending_papers']:
                print(f"\n🔄 Ожидают синхронизации ({len(sync['pending_papers'])}):")
                for paper in sync['pending_papers'][:5]:
                    print(f"  • {paper['arxiv_id']}: {paper['title']}")
                if len(sync['pending_papers']) > 5:
                    print(f"  ... и еще {len(sync['pending_papers']) - 5}")
            
            if sync['failed_papers']:
                print(f"\n❌ Ошибки синхронизации ({len(sync['failed_papers'])}):")
                for paper in sync['failed_papers'][:5]:
                    print(f"  • {paper['arxiv_id']}: {paper['title']}")
        else:
            print("✅ Все статьи синхронизированы")
        
        # 3. Целостность данных
        print("\n3️⃣ ЦЕЛОСТНОСТЬ ДАННЫХ:")
        print("-" * 40)
        
        integrity = self.check_data_integrity()
        
        issues = []
        if integrity['orphaned_chunks'] > 0:
            issues.append(f"🔴 Орфанные чанки: {integrity['orphaned_chunks']}")
        
        if integrity['duplicate_arxiv_ids']:
            issues.append(f"🔴 Дубликаты arxiv_id: {len(integrity['duplicate_arxiv_ids'])}")
            for dup in integrity['duplicate_arxiv_ids'][:3]:
                print(f"     • {dup['arxiv_id']} ({dup['count']} копий)")
        
        if integrity['invalid_data']:
            issues.append(f"🟡 Невалидные данные: {len(integrity['invalid_data'])} статей")
        
        if issues:
            for issue in issues:
                print(issue)
        else:
            print("✅ Проблем с целостностью не обнаружено")
        
        # 4. Итоговый статус
        print("\n" + "=" * 80)
        
        overall_status = "✅ СИСТЕМА В НОРМЕ"
        
        if counts['status'] == 'critical' or integrity['orphaned_chunks'] > 0 or integrity['duplicate_arxiv_ids']:
            overall_status = "🔴 ТРЕБУЕТСЯ НЕМЕДЛЕННОЕ ВМЕШАТЕЛЬСТВО"
        elif counts['status'] == 'warning' or sync_percent < 95:
            overall_status = "🟡 ТРЕБУЕТСЯ ВНИМАНИЕ"
        
        print(f"ИТОГОВЫЙ СТАТУС: {overall_status}")
        print("=" * 80)
        
        # Сохранение результатов
        self._save_results({
            'timestamp': datetime.now().isoformat(),
            'counts': counts,
            'sync': sync,
            'integrity': integrity,
            'overall_status': overall_status
        })
    
    def _save_results(self, results: Dict) -> None:
        """Сохранение результатов в файл"""
        import json
        
        filename = f"consistency_check_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"Results saved to {filename}")
    
    def run(self) -> None:
        """Запуск полной проверки"""
        try:
            self.generate_report()
        except Exception as e:
            logger.error(f"Critical error during consistency check: {e}")
            print(f"\n🔴 КРИТИЧЕСКАЯ ОШИБКА: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Очистка ресурсов"""
        if self.pg_conn:
            self.pg_conn.close()


if __name__ == "__main__":
    checker = ConsistencyChecker()
    checker.run()