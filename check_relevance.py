#!/usr/bin/env python3
"""
Быстрая проверка релевантности статей в базе
"""

import psycopg2
from dotenv import load_dotenv
import os
import sys

load_dotenv()

def check_relevance(limit=None, show_details=False):
    conn = psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=os.getenv('POSTGRES_PORT', 5432),
        database=os.getenv('POSTGRES_DB', 'arxiv_raw_data'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD')
    )
    cursor = conn.cursor()
    
    # Получить статьи
    if limit:
        cursor.execute(f'SELECT arxiv_id, title, abstract, full_text FROM raw_papers ORDER BY created_at DESC LIMIT {limit}')
    else:
        cursor.execute('SELECT arxiv_id, title, abstract, full_text FROM raw_papers ORDER BY created_at DESC')
    
    papers = cursor.fetchall()
    
    # Критерии релевантности
    relevant_papers = []
    not_relevant_papers = []
    papers_with_keywords = []
    
    for arxiv_id, title, abstract, full_text_content in papers:
        title_lower = title.lower() if title else ''
        abstract_lower = abstract.lower() if abstract else ''
        # Используем полный текст если есть, иначе только title + abstract
        if full_text_content:
            full_text = full_text_content.lower()
        else:
            full_text = f"{title_lower} {abstract_lower}"
        
        # Подсчитываем общее количество слов
        word_count = len(full_text.split())
        
        # Подсчет вхождений ключевых слов
        keyword_counts = {}
        keyword_percentages = {}
        
        # Основные ключевые слова для проверки
        keywords_to_check = {
            'prompt': 0,
            'prompting': 0,
            'few-shot': 0,
            'zero-shot': 0,
            'in-context': 0,
            'chain-of-thought': 0,
            'cot': 0,
            'llm': 0,
            'language model': 0,
            'gpt': 0,
            'instruction': 0
        }
        
        # Считаем вхождения каждого ключевого слова
        words_list = full_text.split()
        keyword_word_counts = {}  # Сколько СЛОВ занимает каждое ключевое слово
        
        for keyword in keywords_to_check:
            if keyword == 'cot':
                # COT проверяем как отдельное слово
                count = words_list.count(keyword)
                word_impact = count  # COT - одно слово
            else:
                # Для остальных считаем все вхождения подстроки
                count = full_text.count(keyword)
                # Подсчитываем сколько слов в ключевой фразе
                words_in_keyword = len(keyword.split())
                word_impact = count * words_in_keyword  # Умножаем на количество слов в фразе
            
            keyword_counts[keyword] = count
            keyword_word_counts[keyword] = word_impact
            
            if word_count > 0:
                # Процент = (количество слов ключевого слова / общее кол-во слов) * 100
                keyword_percentages[keyword] = (word_impact / word_count) * 100
            else:
                keyword_percentages[keyword] = 0
        
        # Для общего процента нужно учитывать пересечения
        # Простой подход: берем максимальные непересекающиеся вхождения
        # Более точный подход требует сложного анализа пересечений
        
        # Упрощенный расчет: суммируем только уникальные слова
        # Исключаем "prompting" из подсчета если уже считали "prompt"
        adjusted_total = 0
        if keyword_counts['prompt'] > 0:
            adjusted_total += keyword_word_counts['prompt']
            # Не добавляем prompting, так как он включен в prompt
        else:
            adjusted_total += keyword_word_counts['prompting']
        
        # Добавляем остальные ключевые слова
        for keyword in ['few-shot', 'zero-shot', 'in-context', 'chain-of-thought', 
                       'cot', 'llm', 'language model', 'gpt', 'instruction']:
            adjusted_total += keyword_word_counts[keyword]
        
        total_keyword_percentage = (adjusted_total / word_count * 100) if word_count > 0 else 0
        
        # Сохраняем данные о статье
        papers_with_keywords.append({
            'arxiv_id': arxiv_id,
            'title': title,
            'word_count': word_count,
            'keyword_counts': keyword_counts,
            'keyword_percentages': keyword_percentages,
            'total_percentage': total_keyword_percentage
        })
        
        score = 0
        reasons = []
        
        # ВЫСОКИЙ ПРИОРИТЕТ (3 балла)
        if 'prompt' in title_lower or 'prompting' in title_lower:
            score += 3
            reasons.append('prompt in title')
        
        # СРЕДНИЙ ПРИОРИТЕТ (2 балла)
        if 'prompt' in abstract_lower and any(term in abstract_lower for term in ['llm', 'language model', 'gpt', 'claude', 'chatgpt']):
            score += 2
            reasons.append('prompt+LLM')
        
        if any(term in abstract_lower for term in ['few-shot', 'zero-shot', 'few shot', 'zero shot', 'one-shot']):
            score += 2
            reasons.append('few/zero-shot')
        
        if any(term in abstract_lower for term in ['in-context', 'incontext', 'in context learning']):
            score += 2
            reasons.append('in-context')
        
        if ('chain' in abstract_lower and 'thought' in abstract_lower) or 'chain-of-thought' in abstract_lower or 'cot' in abstract_lower.split():
            score += 2
            reasons.append('chain-of-thought')
        
        # НИЗКИЙ ПРИОРИТЕТ (1 балл)
        if 'instruction' in abstract_lower and any(term in abstract_lower for term in ['tuning', 'following', 'finetuning']):
            score += 1
            reasons.append('instruction-tuning')
        
        # ШТРАФЫ (-2 балла)
        if any(term in abstract_lower for term in ['medical', 'clinical', 'biomedical', 'radiology', 'diagnosis']):
            score -= 2
            reasons.append('PENALTY: medical')
        
        if any(term in abstract_lower for term in ['robot', 'navigation', 'autonomous', 'vehicle', 'lidar']):
            score -= 2
            reasons.append('PENALTY: robotics')
        
        # Решение о релевантности (порог = 2 балла)
        is_relevant = score >= 2
        
        if is_relevant:
            relevant_papers.append((arxiv_id, title, score, reasons))
        else:
            not_relevant_papers.append((arxiv_id, title, score, reasons))
    
    # Вывод результатов
    total = len(papers)
    relevant_count = len(relevant_papers)
    relevance_rate = (relevant_count / total * 100) if total > 0 else 0
    
    print(f"\n📊 АНАЛИЗ РЕЛЕВАНТНОСТИ")
    print(f"{'='*60}")
    print(f"Проверено статей: {total}")
    print(f"Релевантных: {relevant_count} ({relevance_rate:.1f}%)")
    print(f"Нерелевантных: {len(not_relevant_papers)} ({100-relevance_rate:.1f}%)")
    
    # Анализ релевантности по проценту вхождений
    print(f"\n📈 АНАЛИЗ ПО ПЛОТНОСТИ КЛЮЧЕВЫХ СЛОВ:")
    print(f"{'='*70}")
    
    # Сортируем статьи по общему проценту ключевых слов
    sorted_papers = sorted(papers_with_keywords, key=lambda x: x['total_percentage'], reverse=True)
    
    # Показываем топ-10 самых релевантных по плотности ключевых слов
    print(f"\n🔝 ТОП-10 СТАТЕЙ ПО ПЛОТНОСТИ КЛЮЧЕВЫХ СЛОВ:")
    print(f"{'-'*70}")
    print(f"{'ArXiv ID':<15} {'Слов':<8} {'% ключевых':<12} {'Главное слово':<20}")
    print(f"{'-'*70}")
    
    for paper in sorted_papers[:10]:
        # Находим самое частое ключевое слово
        top_keyword = max(paper['keyword_counts'].items(), key=lambda x: x[1])
        top_keyword_name = top_keyword[0] if top_keyword[1] > 0 else "нет"
        top_keyword_percent = paper['keyword_percentages'][top_keyword[0]] if top_keyword[1] > 0 else 0
        
        print(f"{paper['arxiv_id']:<15} {paper['word_count']:<8} {paper['total_percentage']:<12.2f} {top_keyword_name} ({top_keyword_percent:.2f}%)")
    
    # Средняя статистика по всем статьям
    avg_total_percentage = sum(p['total_percentage'] for p in papers_with_keywords) / len(papers_with_keywords) if papers_with_keywords else 0
    
    print(f"\n📊 ОБЩАЯ СТАТИСТИКА ПЛОТНОСТИ:")
    print(f"{'='*70}")
    print(f"Средняя плотность ключевых слов: {avg_total_percentage:.2f}%")
    
    # Статистика по отдельным ключевым словам
    print(f"\n📝 СРЕДНЯЯ ПЛОТНОСТЬ КАЖДОГО КЛЮЧЕВОГО СЛОВА:")
    print(f"{'-'*70}")
    
    keyword_avg_percentages = {}
    for keyword in keywords_to_check:
        avg_percent = sum(p['keyword_percentages'][keyword] for p in papers_with_keywords) / len(papers_with_keywords) if papers_with_keywords else 0
        if avg_percent > 0:
            keyword_avg_percentages[keyword] = avg_percent
    
    # Сортируем по средней плотности
    sorted_avg_keywords = sorted(keyword_avg_percentages.items(), key=lambda x: x[1], reverse=True)
    
    for keyword, avg_percent in sorted_avg_keywords:
        # Считаем в скольких статьях встречается
        papers_with_this_keyword = sum(1 for p in papers_with_keywords if p['keyword_counts'][keyword] > 0)
        coverage = (papers_with_this_keyword / total * 100) if total > 0 else 0
        print(f"{keyword:<25} {avg_percent:.3f}% (в {coverage:.1f}% статей)")
    
    # Оценка
    print(f"\n🎯 ОЦЕНКА:")
    if relevance_rate >= 80:
        print(f"✅ ОТЛИЧНО! {relevance_rate:.1f}% релевантность")
    elif relevance_rate >= 60:
        print(f"⚠️  ХОРОШО: {relevance_rate:.1f}% релевантность")
    else:
        print(f"❌ ПЛОХО: {relevance_rate:.1f}% релевантность")
    
    # Полный список статей с процентами
    print(f"\n📋 ПОЛНЫЙ СПИСОК СТАТЕЙ С ПЛОТНОСТЬЮ КЛЮЧЕВЫХ СЛОВ:")
    print(f"{'='*80}")
    print(f"{'ArXiv ID':<15} {'% ключей':<10} {'Заголовок':<55}")
    print(f"{'-'*80}")
    
    for paper in sorted_papers:
        title_short = paper['title'][:52] + "..." if len(paper['title']) > 52 else paper['title']
        print(f"{paper['arxiv_id']:<15} {paper['total_percentage']:>8.2f}%  {title_short:<55}")
    
    # Детали если запрошено
    if show_details:
        print(f"\n📝 РЕЛЕВАНТНЫЕ (топ-10):")
        for arxiv_id, title, score, reasons in sorted(relevant_papers, key=lambda x: x[2], reverse=True)[:10]:
            print(f"  [{score}] {arxiv_id}: {title[:50]}...")
            print(f"       {', '.join(reasons)}")
        
        if not_relevant_papers:
            print(f"\n❌ НЕ РЕЛЕВАНТНЫЕ (топ-5):")
            for arxiv_id, title, score, reasons in not_relevant_papers[:5]:
                print(f"  [{score}] {arxiv_id}: {title[:50]}...")
                if reasons:
                    print(f"       {', '.join(reasons)}")
    
    cursor.close()
    conn.close()
    
    return relevance_rate

if __name__ == "__main__":
    # Параметры из командной строки
    import argparse
    parser = argparse.ArgumentParser(description='Check relevance of papers in database')
    parser.add_argument('--limit', type=int, help='Limit number of papers to check')
    parser.add_argument('--details', action='store_true', help='Show detailed results')
    parser.add_argument('--last', type=int, help='Check last N papers')
    
    args = parser.parse_args()
    
    if args.last:
        print(f"Проверяю последние {args.last} статей...")
        check_relevance(limit=args.last, show_details=args.details)
    else:
        check_relevance(limit=args.limit, show_details=args.details)