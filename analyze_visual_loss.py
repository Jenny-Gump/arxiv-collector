#!/usr/bin/env python3
"""
Analyze what visual content is lost during PDF text extraction
"""
import os
import re
from dotenv import load_dotenv
from qdrant_client import QdrantClient
import random

load_dotenv()

def analyze_visual_content_loss():
    client = QdrantClient(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY')
    )
    
    # Get 5 random papers for analysis
    result = client.scroll(
        collection_name='arxiv_papers_full',
        limit=100,
        with_payload=True,
        with_vectors=False
    )
    
    papers = random.sample(result[0], min(5, len(result[0])))
    
    print("\n" + "="*80)
    print("📊 АНАЛИЗ ПОТЕРЬ ВИЗУАЛЬНОГО КОНТЕНТА В PDF EXTRACTION")
    print("="*80)
    
    total_stats = {
        'figures': 0,
        'tables': 0,
        'equations': 0,
        'citations': 0,
        'papers_analyzed': len(papers)
    }
    
    for i, paper in enumerate(papers, 1):
        payload = paper.payload
        arxiv_id = payload.get('arxiv_id', 'unknown')
        title = payload.get('title', 'Untitled')
        full_text = payload.get('full_text', '')
        
        print(f"\n{i}. Paper: {arxiv_id}")
        print(f"   Title: {title[:60]}...")
        print(f"   Text length: {len(full_text):,} chars")
        
        # Analyze references to visual content
        stats = {}
        
        # Figures
        figures = re.findall(r'[Ff]igure\s+\d+', full_text)
        stats['figures'] = len(figures)
        total_stats['figures'] += len(figures)
        
        # Tables  
        tables = re.findall(r'[Tt]able\s+\d+', full_text)
        stats['tables'] = len(tables)
        total_stats['tables'] += len(tables)
        
        # Equations (various formats)
        equations = len(re.findall(r'[Ee]quation\s+\d+', full_text))
        equations += len(re.findall(r'[Ee]q\.\s*\d+', full_text))
        equations += len(re.findall(r'\(\d+\)', full_text))  # Numbered equations
        stats['equations'] = equations
        total_stats['equations'] += equations
        
        # Citations
        citations = len(re.findall(r'\[\d+\]', full_text))
        stats['citations'] = citations
        total_stats['citations'] += citations
        
        print(f"   Found references to:")
        print(f"     - Figures: {stats['figures']}")
        print(f"     - Tables: {stats['tables']}")
        print(f"     - Equations: {stats['equations']}")
        print(f"     - Citations: {stats['citations']}")
        
        # Check for actual content vs references
        if stats['figures'] > 0:
            # Look for image data or figure captions
            has_figure_content = bool(re.search(r'[Ff]igure\s+\d+[:\.]', full_text))
            print(f"     ⚠️  Figure captions preserved: {'Yes' if has_figure_content else 'No'}")
            print(f"     ❌ Actual images: Lost (PDFs contain binary image data)")
        
        if stats['equations'] > 0:
            # Check for LaTeX math
            has_math = bool(re.search(r'[αβγδεζηθικλμνξοπρστυφχψω]', full_text))
            print(f"     ⚠️  Math symbols preserved: {'Partially' if has_math else 'No'}")
            print(f"     ❌ LaTeX formatting: Lost")
    
    # Summary
    print("\n" + "="*80)
    print("📈 ОБЩАЯ СТАТИСТИКА ПОТЕРЬ")
    print("="*80)
    
    avg_figures = total_stats['figures'] / total_stats['papers_analyzed']
    avg_tables = total_stats['tables'] / total_stats['papers_analyzed']
    avg_equations = total_stats['equations'] / total_stats['papers_analyzed']
    
    print(f"Проанализировано статей: {total_stats['papers_analyzed']}")
    print(f"\nСреднее количество потерянных элементов на статью:")
    print(f"  - Изображений/графиков: {avg_figures:.1f}")
    print(f"  - Таблиц: {avg_tables:.1f}")
    print(f"  - Формул: {avg_equations:.1f}")
    
    print("\n🔴 ЧТО МЫ ТЕРЯЕМ:")
    print("  1. Все изображения, графики, диаграммы")
    print("  2. Форматирование таблиц (данные частично сохраняются как текст)")
    print("  3. Математические формулы в LaTeX (текст сохраняется, но теряется форматирование)")
    print("  4. Схемы и алгоритмы в виде блок-схем")
    print("  5. Код с подсветкой синтаксиса")
    
    print("\n🟡 ЧТО ЧАСТИЧНО СОХРАНЯЕТСЯ:")
    print("  1. Подписи к рисункам и таблицам")
    print("  2. Текстовое содержимое таблиц (но без структуры)")
    print("  3. Простые математические выражения как текст")
    print("  4. Ссылки на литературу (но без форматирования)")
    
    print("\n🟢 ВОЗМОЖНЫЕ РЕШЕНИЯ:")
    print("  1. Использовать PyMuPDF (fitz) для извлечения изображений отдельно")
    print("  2. Сохранять LaTeX исходники статей (если доступны на arXiv)")
    print("  3. Использовать OCR для изображений с текстом/формулами")
    print("  4. Применить специализированные парсеры для научных PDF (GROBID, Science Parse)")
    print("  5. Хранить ссылки на оригинальные PDF для визуального контента")
    print("  6. Использовать multimodal embeddings (CLIP) для изображений")
    
    return total_stats

if __name__ == "__main__":
    stats = analyze_visual_content_loss()
    
    print("\n" + "="*80)
    print("💡 РЕКОМЕНДАЦИЯ:")
    print("="*80)
    print("Для полноценной работы с научными статьями рекомендуется:")
    print("1. Хранить оригинальные PDF для доступа к визуальному контенту")
    print("2. Извлекать и индексировать изображения отдельно")
    print("3. Использовать специализированные инструменты для парсинга научных PDF")
    print("4. Рассмотреть использование LaTeX source с arXiv (где доступно)")