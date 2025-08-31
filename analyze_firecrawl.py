#!/usr/bin/env python3
"""
Анализ логов Firecrawl для получения детальной статистики по 20 статьям
"""

import json
import statistics
from pathlib import Path

def main():
    # Анализ логов Firecrawl
    log_file = Path('logs/firecrawl_usage.jsonl')
    logs = []

    with open(log_file, 'r') as f:
        for line in f:
            if line.strip():
                logs.append(json.loads(line))

    # Фильтруем успешные обработки
    successful = [l for l in logs if l.get('success')]
    failed = [l for l in logs if not l.get('success')]

    print('📊 СТАТИСТИКА FIRECRAWL ПО 20 ПОСЛЕДНИМ СТАТЬЯМ')
    print('=' * 60)

    # Анализ по источникам
    by_source = {'pdf': [], 'html': []}
    for log in successful:
        source = log.get('source_type', 'pdf')
        by_source[source].append(log)

    print(f'Успешно обработано: {len(successful)} статей')
    print(f'  - PDF: {len(by_source["pdf"])} статей')
    print(f'  - HTML: {len(by_source["html"])} статей')
    print(f'Неудачных попыток: {len(failed)}')

    # Детальная статистика по PDF
    pdf_stats = []
    for log in by_source['pdf'][:20]:  # Последние 20 PDF
        pdf_stats.append({
            'arxiv_id': log['arxiv_id'],
            'pages': log['pages'],
            'credits': log['credits'],
            'markdown_size': log['markdown_size'],
            'cost_usd': log['credits'] * 0.01,  # $0.01 per credit
            'chars_per_page': log['markdown_size'] / max(1, log['pages'])
        })

    # Детальная статистика по HTML
    html_stats = []
    for log in by_source['html'][:20]:  # Последние 20 HTML
        html_stats.append({
            'arxiv_id': log['arxiv_id'],
            'credits': log['credits'],
            'markdown_size': log['markdown_size'],
            'cost_usd': log['credits'] * 0.01
        })

    # Сохраняем детальные данные
    detailed_stats = {
        'summary': {
            'total_processed': len(successful),
            'pdf_count': len(by_source['pdf']),
            'html_count': len(by_source['html']),
            'failed_count': len(failed)
        },
        'pdf_papers': pdf_stats,
        'html_papers': html_stats,
        'pdf_aggregates': {
            'avg_pages': statistics.mean([s['pages'] for s in pdf_stats]) if pdf_stats else 0,
            'avg_credits': statistics.mean([s['credits'] for s in pdf_stats]) if pdf_stats else 0,
            'avg_markdown_size': statistics.mean([s['markdown_size'] for s in pdf_stats]) if pdf_stats else 0,
            'total_cost_usd': sum([s['cost_usd'] for s in pdf_stats]),
            'cost_per_page': statistics.mean([s['credits'] for s in pdf_stats]) / statistics.mean([s['pages'] for s in pdf_stats]) if pdf_stats else 0
        },
        'html_aggregates': {
            'avg_credits': statistics.mean([s['credits'] for s in html_stats]) if html_stats else 0,
            'avg_markdown_size': statistics.mean([s['markdown_size'] for s in html_stats]) if html_stats else 0,
            'total_cost_usd': sum([s['cost_usd'] for s in html_stats])
        }
    }

    with open('firecrawl_detailed_stats.json', 'w') as f:
        json.dump(detailed_stats, f, indent=2)

    # Печатаем детали по каждой статье
    print('\n📄 ДЕТАЛИ ПО PDF СТАТЬЯМ:')
    print('-' * 60)
    for i, stat in enumerate(pdf_stats[:10], 1):
        print(f'{i}. ArXiv {stat["arxiv_id"]}:')
        print(f'   Страниц: {stat["pages"]}')
        print(f'   Кредитов: {stat["credits"]} (${stat["cost_usd"]:.2f})')
        print(f'   Markdown: {stat["markdown_size"]:,} символов')
        print(f'   Символов/страница: {stat["chars_per_page"]:.0f}')

    print('\n📄 ДЕТАЛИ ПО HTML СТАТЬЯМ:')
    print('-' * 60)
    for i, stat in enumerate(html_stats[:5], 1):
        print(f'{i}. ArXiv {stat["arxiv_id"]}:')
        print(f'   Кредитов: {stat["credits"]} (${stat["cost_usd"]:.2f})')
        print(f'   Markdown: {stat["markdown_size"]:,} символов')

    print(f'\n💰 ЭКОНОМИКА ПАРСИНГА:')
    print(f'  PDF: {detailed_stats["pdf_aggregates"]["cost_per_page"]:.2f} кредит/страница')
    print(f'  HTML: {detailed_stats["html_aggregates"]["avg_credits"]:.2f} кредит/документ')
    print(f'\n✅ Данные сохранены в firecrawl_detailed_stats.json')

if __name__ == "__main__":
    main()