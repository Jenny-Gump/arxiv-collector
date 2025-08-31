#!/usr/bin/env python3
"""
Специализированный коллектор для статей по Prompt Engineering
Собирает статьи по теме prompt engineering за последний год
"""

import subprocess
import sys
import time
import argparse
from pathlib import Path
from datetime import datetime, timedelta
import json

# Ключевые термины для поиска prompt engineering статей
PROMPT_ENGINEERING_QUERIES = [
    # Основные термины
    '"prompt engineering"',
    '"in-context learning"',
    '"chain-of-thought"',
    '"few-shot prompting"',
    '"zero-shot prompting"',
    
    # Дополнительные термины
    '"prompt optimization"',
    '"prompt tuning"',
    '"instruction tuning"',
    '"prompt design"',
    '"prompting strategies"',
    
    # Специфичные методы
    '"chain of thought prompting"',
    '"self-consistency prompting"',
    '"tree of thoughts"',
    '"reasoning prompts"',
    '"constitutional AI"',
    
    # LLM-specific
    '"large language model prompting"',
    '"LLM prompting"',
    '"GPT prompting"',
    '"Claude prompting"'
]

def build_search_query(terms_batch):
    """Построение поискового запроса для ArXiv"""
    # Объединяем термины через OR
    query_parts = []
    for term in terms_batch:
        # Ищем в заголовке и аннотации
        query_parts.append(f'(ti:{term} OR abs:{term})')
    
    return ' OR '.join(query_parts)

def collect_batch(query, days, papers_per_batch, batch_num):
    """Сбор одной партии статей"""
    print(f"\n📦 Batch {batch_num}: Collecting {papers_per_batch} papers")
    print(f"🔍 Query subset: {query[:100]}...")
    
    cmd = [
        sys.executable, "collect_safe.py",
        "--keywords", query,
        "--days", str(days),
        "--papers", str(papers_per_batch)
    ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,  # 10 минут на партию
            cwd=Path(__file__).parent
        )
        
        if result.returncode == 0:
            print(f"✅ Batch {batch_num} completed successfully")
            return True
        else:
            print(f"⚠️ Batch {batch_num} had issues: {result.stderr[:200]}")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"⏱️ Batch {batch_num} timed out")
        return False
    except Exception as e:
        print(f"❌ Batch {batch_num} error: {e}")
        return False

def collect_prompt_engineering_papers(days=365, total_papers=1000, papers_per_batch=50):
    """
    Основная функция сбора статей по prompt engineering
    
    Args:
        days: Количество дней назад для поиска
        total_papers: Общее количество статей для сбора
        papers_per_batch: Количество статей в одной партии
    """
    print("🚀 Starting Prompt Engineering Paper Collection")
    print("=" * 60)
    print(f"📅 Period: last {days} days")
    print(f"📊 Target: {total_papers} papers")
    print(f"📦 Batch size: {papers_per_batch} papers")
    print(f"🔍 Search terms: {len(PROMPT_ENGINEERING_QUERIES)} different queries")
    print("=" * 60)
    
    # Статистика
    stats = {
        "start_time": datetime.now().isoformat(),
        "total_target": total_papers,
        "successful_batches": 0,
        "failed_batches": 0,
        "queries_used": []
    }
    
    # Разбиваем запросы на группы для разнообразия
    batches_needed = total_papers // papers_per_batch
    queries_per_batch = max(2, len(PROMPT_ENGINEERING_QUERIES) // batches_needed)
    
    batch_num = 0
    papers_collected = 0
    
    # Собираем по партиям с разными запросами
    for i in range(0, len(PROMPT_ENGINEERING_QUERIES), queries_per_batch):
        if papers_collected >= total_papers:
            break
            
        batch_num += 1
        
        # Берем подмножество запросов
        query_subset = PROMPT_ENGINEERING_QUERIES[i:i+queries_per_batch]
        query = build_search_query(query_subset)
        
        stats["queries_used"].extend(query_subset)
        
        # Собираем партию
        success = collect_batch(query, days, papers_per_batch, batch_num)
        
        if success:
            stats["successful_batches"] += 1
            papers_collected += papers_per_batch
        else:
            stats["failed_batches"] += 1
        
        # Прогресс
        print(f"\n📊 Progress: {papers_collected}/{total_papers} papers collected")
        print(f"   Successful batches: {stats['successful_batches']}")
        print(f"   Failed batches: {stats['failed_batches']}")
        
        # Пауза между партиями (соблюдение rate limits)
        if batch_num < batches_needed:
            print(f"⏸️ Waiting 10 seconds before next batch...")
            time.sleep(10)
    
    # Финальная статистика
    stats["end_time"] = datetime.now().isoformat()
    stats["papers_collected"] = papers_collected
    
    print("\n" + "=" * 60)
    print("🎉 Collection Complete!")
    print("=" * 60)
    print(f"✅ Papers collected: {papers_collected}/{total_papers}")
    print(f"📦 Successful batches: {stats['successful_batches']}")
    print(f"❌ Failed batches: {stats['failed_batches']}")
    print(f"⏱️ Duration: {datetime.fromisoformat(stats['end_time']) - datetime.fromisoformat(stats['start_time'])}")
    
    # Сохраняем статистику
    stats_file = Path(__file__).parent / "prompt_engineering_collection_stats.json"
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"\n📊 Statistics saved to: {stats_file}")
    
    return stats

def main():
    parser = argparse.ArgumentParser(
        description="Collect ArXiv papers on Prompt Engineering",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Collect 100 papers from last year
  python collect_prompt_engineering.py --papers 100 --days 365
  
  # Collect 500 papers from last 6 months, 25 per batch
  python collect_prompt_engineering.py --papers 500 --days 180 --batch-size 25
  
  # Quick test with 10 papers from last month
  python collect_prompt_engineering.py --papers 10 --days 30 --batch-size 5
        """
    )
    
    parser.add_argument(
        "--days", 
        type=int, 
        default=365,
        help="Number of days to look back (default: 365)"
    )
    
    parser.add_argument(
        "--papers", 
        type=int, 
        default=100,
        help="Total number of papers to collect (default: 100)"
    )
    
    parser.add_argument(
        "--batch-size", 
        type=int, 
        default=50,
        help="Papers per batch (default: 50)"
    )
    
    args = parser.parse_args()
    
    # Валидация
    if args.papers < 1:
        print("❌ Error: --papers must be at least 1")
        sys.exit(1)
    
    if args.batch_size < 1:
        print("❌ Error: --batch-size must be at least 1")
        sys.exit(1)
    
    if args.batch_size > args.papers:
        args.batch_size = args.papers
        print(f"ℹ️ Adjusted batch size to {args.batch_size} (total papers)")
    
    # Запуск сбора
    collect_prompt_engineering_papers(
        days=args.days,
        total_papers=args.papers,
        papers_per_batch=args.batch_size
    )

if __name__ == "__main__":
    main()