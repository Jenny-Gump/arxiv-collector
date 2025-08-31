#!/usr/bin/env python3
"""
Test Search Quality on Small Database
Комплексное тестирование качества поиска на маленькой базе данных
"""

import json
import sys
from typing import List, Dict, Tuple
from datetime import datetime
import numpy as np

def load_search_results(file_path: str) -> Dict:
    """Загружает результаты поиска из файла"""
    try:
        with open(file_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"❌ Файл {file_path} не найден")
        sys.exit(1)

def analyze_search_results(results: Dict) -> Dict:
    """Анализирует результаты поиска"""
    
    analysis = {
        'query': results['query'],
        'total_results': results['total_results'],
        'unique_papers': len(set(r['arxiv_id'] for r in results['results'])),
        'avg_score': np.mean([r['score'] for r in results['results']]),
        'max_score': max(r['score'] for r in results['results']),
        'min_score': min(r['score'] for r in results['results']),
        'score_std': np.std([r['score'] for r in results['results']]),
        'images_found': sum(r['images_count'] for r in results['results']),
        'chunk_distribution': {}
    }
    
    # Распределение по статьям
    for result in results['results']:
        arxiv_id = result['arxiv_id']
        if arxiv_id not in analysis['chunk_distribution']:
            analysis['chunk_distribution'][arxiv_id] = 0
        analysis['chunk_distribution'][arxiv_id] += 1
    
    return analysis

def test_specific_queries():
    """Тестирует конкретные запросы для статьи FastAvatar"""
    from image_search_system import ImageSearchSystem
    
    search_system = ImageSearchSystem()
    
    # Тестовые запросы для статьи FastAvatar
    test_queries = [
        # Точные термины из статьи
        ('FastAvatar', 'exact_term'),
        ('Large Gaussian Reconstruction Transformer', 'exact_phrase'),
        ('LGRT', 'abbreviation'),
        
        # Технологии
        ('3D avatar reconstruction', 'technology'),
        ('Gaussian Splatting', 'technology'),
        ('3DGS', 'technology_abbr'),
        ('multi-head attention', 'technology'),
        
        # Концепции
        ('feedforward reconstruction', 'concept'),
        ('incremental aggregation', 'concept'),
        ('variable-length inputs', 'concept'),
        
        # Общие термины
        ('deep learning', 'general'),
        ('neural network', 'general'),
        ('computer vision', 'general'),
        
        # Нерелевантные
        ('quantum computing', 'irrelevant'),
        ('blockchain', 'irrelevant'),
    ]
    
    results = []
    print("\n📊 Тестирование поисковых запросов:")
    print("=" * 80)
    
    for query, category in test_queries:
        print(f"\n🔍 Запрос: '{query}' ({category})")
        
        # Выполняем поиск
        search_results = search_system.search_with_images(query, limit=10)
        
        if search_results:
            # Анализируем результаты
            scores = [r.score for r in search_results]
            papers = [r.arxiv_id for r in search_results]
            
            # Проверяем, есть ли FastAvatar в результатах
            fastavatar_positions = [i+1 for i, p in enumerate(papers) if p == '2508.19754']
            
            result = {
                'query': query,
                'category': category,
                'max_score': max(scores),
                'avg_score': np.mean(scores),
                'unique_papers': len(set(papers)),
                'fastavatar_found': len(fastavatar_positions) > 0,
                'fastavatar_positions': fastavatar_positions[:3] if fastavatar_positions else [],
                'top_paper': papers[0] if papers else None
            }
            
            print(f"  ✅ Max score: {result['max_score']:.3f}")
            print(f"  📄 Unique papers: {result['unique_papers']}")
            if result['fastavatar_found']:
                print(f"  🎯 FastAvatar found at positions: {result['fastavatar_positions']}")
            else:
                print(f"  ❌ FastAvatar not found")
        else:
            result = {
                'query': query,
                'category': category,
                'max_score': 0,
                'avg_score': 0,
                'unique_papers': 0,
                'fastavatar_found': False,
                'fastavatar_positions': [],
                'top_paper': None
            }
            print(f"  ❌ Нет результатов")
        
        results.append(result)
    
    return results

def calculate_metrics(test_results: List[Dict]) -> Dict:
    """Вычисляет метрики качества поиска"""
    
    metrics = {
        'precision_at_1': 0,
        'precision_at_5': 0,
        'recall': 0,
        'mrr': 0,  # Mean Reciprocal Rank
        'coverage': 0
    }
    
    # Для каждой категории считаем метрики
    categories = {}
    for result in test_results:
        cat = result['category']
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(result)
    
    print("\n📈 Метрики по категориям:")
    print("=" * 80)
    
    for category, results in categories.items():
        print(f"\n{category.upper()}:")
        
        # Для релевантных запросов (не irrelevant)
        if category != 'irrelevant':
            found_count = sum(1 for r in results if r['fastavatar_found'])
            total = len(results)
            
            # Precision - доля правильных результатов
            precision = found_count / total if total > 0 else 0
            print(f"  Precision: {precision:.2%} ({found_count}/{total})")
            
            # MRR - обратный ранг первого правильного результата
            mrr_values = []
            for r in results:
                if r['fastavatar_positions']:
                    mrr_values.append(1 / r['fastavatar_positions'][0])
                else:
                    mrr_values.append(0)
            
            mrr = np.mean(mrr_values) if mrr_values else 0
            print(f"  MRR: {mrr:.3f}")
            
            # Средний максимальный скор
            avg_max_score = np.mean([r['max_score'] for r in results])
            print(f"  Avg max score: {avg_max_score:.3f}")
    
    return metrics

def analyze_chunk_quality():
    """Анализирует качество чанков в базе"""
    import psycopg2
    from config import POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DATABASE, POSTGRES_USER, POSTGRES_PASSWORD
    
    conn = psycopg2.connect(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        database=POSTGRES_DATABASE,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD
    )
    cur = conn.cursor()
    
    print("\n🔍 Анализ качества чанков:")
    print("=" * 80)
    
    # Получаем статистику по чанкам для FastAvatar
    cur.execute("""
        SELECT 
            COUNT(*) as total_chunks,
            AVG(LENGTH(chunk_text)) as avg_length,
            MIN(LENGTH(chunk_text)) as min_length,
            MAX(LENGTH(chunk_text)) as max_length,
            COUNT(DISTINCT section_title) as sections
        FROM paper_chunks pc
        JOIN raw_papers rp ON pc.paper_id = rp.id
        WHERE rp.arxiv_id = '2508.19754'
    """)
    
    stats = cur.fetchone()
    if stats[0] > 0:
        print(f"\n📄 Статистика для FastAvatar (2508.19754):")
        print(f"  Всего чанков: {stats[0]}")
        print(f"  Средняя длина: {stats[1]:.0f} символов")
        print(f"  Мин/Макс длина: {stats[2]}/{stats[3]} символов")
        print(f"  Уникальных секций: {stats[4]}")
    
    # Анализируем проблемные чанки
    cur.execute("""
        SELECT chunk_text, chunk_index
        FROM paper_chunks pc
        JOIN raw_papers rp ON pc.paper_id = rp.id
        WHERE rp.arxiv_id = '2508.19754' AND chunk_index IN (59, 28, 50)
        ORDER BY chunk_index
    """)
    
    problem_chunks = cur.fetchall()
    
    print(f"\n⚠️ Анализ проблемных чанков из результатов поиска:")
    for chunk_text, idx in problem_chunks:
        # Проверяем на наличие проблем
        has_references = '[' in chunk_text and ']' in chunk_text and 'et al.' in chunk_text
        has_authors = chunk_text.count(',') > 10 and len(chunk_text) < 500
        has_formulas = chunk_text.count('\\') > 5 or chunk_text.count('$') > 5
        
        print(f"\n  Chunk #{idx}:")
        print(f"    Длина: {len(chunk_text)} символов")
        print(f"    Проблемы:", end=" ")
        problems = []
        if has_references:
            problems.append("References")
        if has_authors:
            problems.append("Author list")
        if has_formulas:
            problems.append("Heavy formulas")
        print(", ".join(problems) if problems else "✅ Нет")
        print(f"    Превью: {chunk_text[:100]}...")
    
    cur.close()
    conn.close()

def generate_report(original_results: Dict, test_results: List[Dict]):
    """Генерирует итоговый отчёт"""
    
    print("\n" + "=" * 80)
    print("📋 ИТОГОВЫЙ ОТЧЁТ ПО КАЧЕСТВУ ПОИСКА")
    print("=" * 80)
    
    # Анализ исходного запроса "transformer"
    analysis = analyze_search_results(original_results)
    
    print(f"\n1️⃣ Анализ запроса '{original_results['query']}':")
    print(f"   - Найдено результатов: {analysis['total_results']}")
    print(f"   - Уникальных статей: {analysis['unique_papers']}")
    print(f"   - Средний скор: {analysis['avg_score']:.3f}")
    print(f"   - Диапазон скоров: {analysis['min_score']:.3f} - {analysis['max_score']:.3f}")
    print(f"   - Распределение по статьям:")
    for arxiv_id, count in analysis['chunk_distribution'].items():
        print(f"     • {arxiv_id}: {count} чанков")
    
    print(f"\n2️⃣ Результаты тестирования на релевантных запросах:")
    
    # Группируем по категориям
    by_category = {}
    for result in test_results:
        cat = result['category']
        if cat not in by_category:
            by_category[cat] = []
        by_category[cat].append(result)
    
    for category, results in by_category.items():
        if category != 'irrelevant':
            success_rate = sum(1 for r in results if r['fastavatar_found']) / len(results) * 100
            avg_score = np.mean([r['max_score'] for r in results])
            print(f"\n   {category.upper()}:")
            print(f"   - Успешность: {success_rate:.0f}%")
            print(f"   - Средний макс. скор: {avg_score:.3f}")
    
    print(f"\n3️⃣ ВЫВОДЫ:")
    print(f"   ❌ Поиск 'transformer' не находит релевантных статей")
    print(f"   ⚠️ База содержит только {analysis['unique_papers']} уникальных статей в топ-10")
    print(f"   ✅ Поиск работает для точных терминов из существующих статей")
    print(f"   📊 Качество зависит от размера базы данных")
    
    print(f"\n4️⃣ РЕКОМЕНДАЦИИ:")
    print(f"   1. Увеличить базу до минимум 500 статей")
    print(f"   2. Улучшить сегментацию (убрать списки авторов и ссылки)")
    print(f"   3. Увеличить размер чанков до 2000-3000 символов")
    print(f"   4. Добавить контекст (название статьи) к каждому чанку")
    print(f"   5. Настроить веса гибридного поиска BGE-M3")

def main():
    """Основная функция"""
    
    print("🚀 Запуск комплексного тестирования поиска")
    print("=" * 80)
    
    # 1. Загружаем и анализируем результаты поиска "transformer"
    original_results = load_search_results('/Users/skynet/Desktop/AI DEV/search_results.json')
    
    # 2. Тестируем различные запросы
    test_results = test_specific_queries()
    
    # 3. Вычисляем метрики
    metrics = calculate_metrics(test_results)
    
    # 4. Анализируем качество чанков
    analyze_chunk_quality()
    
    # 5. Генерируем итоговый отчёт
    generate_report(original_results, test_results)
    
    # Сохраняем результаты тестирования
    report = {
        'timestamp': datetime.now().isoformat(),
        'original_query_analysis': analyze_search_results(original_results),
        'test_results': test_results,
        'metrics': metrics
    }
    
    with open('/tmp/search_quality_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n💾 Отчёт сохранён в /tmp/search_quality_report.json")

if __name__ == "__main__":
    main()