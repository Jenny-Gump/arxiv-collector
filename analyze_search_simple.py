#!/usr/bin/env python3
"""
Simple Search Quality Analysis
Простой анализ качества поиска
"""

import json
import numpy as np

# Загружаем результаты
with open('/Users/skynet/Desktop/AI DEV/search_results.json', 'r') as f:
    results = json.load(f)

print("=" * 80)
print("📊 АНАЛИЗ РЕЗУЛЬТАТОВ ПОИСКА 'transformer'")
print("=" * 80)

# Базовая статистика
print(f"\n📈 Базовая статистика:")
print(f"  Запрос: '{results['query']}'")
print(f"  Найдено результатов: {results['total_results']}")

# Анализ скоров
scores = [r['score'] for r in results['results']]
print(f"\n📊 Анализ скоров:")
print(f"  Максимальный: {max(scores):.4f}")
print(f"  Минимальный: {min(scores):.4f}")
print(f"  Средний: {np.mean(scores):.4f}")
print(f"  Медиана: {np.median(scores):.4f}")
print(f"  Стандартное отклонение: {np.std(scores):.4f}")

# Анализ статей
papers = {}
for r in results['results']:
    arxiv_id = r['arxiv_id']
    if arxiv_id not in papers:
        papers[arxiv_id] = []
    papers[arxiv_id].append(r['chunk_index'])

print(f"\n📄 Распределение по статьям:")
print(f"  Уникальных статей: {len(papers)}")
for arxiv_id, chunks in papers.items():
    print(f"  • {arxiv_id}: {len(chunks)} чанков (индексы: {sorted(chunks)[:5]}{'...' if len(chunks) > 5 else ''})")

# Анализ содержимого
print(f"\n📝 Анализ содержимого чанков:")
for i, r in enumerate(results['results'][:3], 1):
    print(f"\n  Результат #{i}:")
    print(f"    ArXiv ID: {r['arxiv_id']}")
    print(f"    Chunk: #{r['chunk_index']}")
    print(f"    Score: {r['score']:.4f}")
    print(f"    Images: {r['images_count']}")
    
    # Анализ текста
    text = r['text_preview']
    has_references = 'et al.' in text or '[' in text
    has_authors = text.count(',') > 5 and len(text.split()) < 50
    has_math = '\\' in text or '$' in text
    
    print(f"    Проблемы:", end=" ")
    problems = []
    if has_references:
        problems.append("References")
    if has_authors:
        problems.append("Authors")
    if has_math:
        problems.append("Math")
    print(", ".join(problems) if problems else "✅ Нет")
    print(f"    Превью: {text[:100]}...")

# Оценка результатов
print(f"\n⚠️ ОЦЕНКА РЕЗУЛЬТАТОВ:")
print(f"  1. Низкая релевантность - все результаты из {len(papers)} статей")
print(f"  2. Низкие скоры - максимум {max(scores):.3f} (должно быть >0.7)")
print(f"  3. Нет статей про трансформеры - только 3D аватары")
print(f"  4. Проблемы с чанками - списки авторов и ссылки")

print(f"\n💡 РЕКОМЕНДАЦИИ:")
print(f"  1. База слишком мала - нужно минимум 500 статей")
print(f"  2. Нужны статьи по теме ML/AI/transformers")
print(f"  3. Улучшить сегментацию - фильтровать мусор")
print(f"  4. Увеличить размер чанков до 2500+ символов")
print(f"  5. Добавить контекст к чанкам")