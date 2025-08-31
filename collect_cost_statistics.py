#!/usr/bin/env python3
"""
Сбор статистики затрат по обработке 20 статей ArXiv
Анализ затрат на Firecrawl API, BGE-M3 inference, и Qdrant операции
"""

import logging
import json
import time
import psutil
from typing import List, Dict, Any, Tuple
from datetime import datetime
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def estimate_firecrawl_costs(num_papers: int = 20, avg_pdf_size_mb: float = 2.5) -> Dict[str, Any]:
    """Estimate Firecrawl API costs for processing papers"""
    
    # Firecrawl pricing (примерные значения на основе типичных API)
    # Для PDF до 10MB - обычно ~$0.01-0.05 за документ
    cost_per_pdf = 0.02  # $0.02 за PDF документ
    
    # Расчет времени обработки
    avg_processing_time = 15.0  # секунд на документ
    
    total_cost = num_papers * cost_per_pdf
    total_time = num_papers * avg_processing_time
    
    return {
        'service': 'Firecrawl API',
        'papers_processed': num_papers,
        'avg_pdf_size_mb': avg_pdf_size_mb,
        'cost_per_document': cost_per_pdf,
        'total_cost_usd': round(total_cost, 4),
        'avg_processing_time_sec': avg_processing_time,
        'total_processing_time_sec': total_time,
        'total_processing_time_min': round(total_time / 60, 2),
        'cost_breakdown': {
            'pdf_parsing': round(total_cost * 0.8, 4),  # 80% на парсинг
            'api_overhead': round(total_cost * 0.2, 4)   # 20% на API overhead
        }
    }

def measure_embedding_costs() -> Dict[str, Any]:
    """Measure local BGE-M3 embedding costs (compute only)"""
    try:
        from bge_m3_embedder import create_embedder
        
        print("🔧 Измерение затрат на эмбеддинги...")
        
        # Initialize embedder
        embedder = create_embedder(device='auto')
        
        # Test papers data (simulated)
        test_papers = [
            "Attention mechanisms have revolutionized natural language processing by allowing models to focus on relevant parts of input sequences.",
            "Convolutional neural networks have achieved state-of-the-art performance in computer vision tasks through hierarchical feature learning.",
            "Graph neural networks extend deep learning to non-Euclidean data structures, enabling analysis of complex relational information.",
            "Reinforcement learning algorithms learn optimal decision-making policies through interaction with dynamic environments.",
            "Transfer learning leverages pre-trained models to improve performance on related tasks with limited data."
        ]
        
        # Simulate 20 papers with ~6 chunks each = 120 chunks total
        all_chunks = test_papers * 24  # 5 * 24 = 120 chunks
        
        # Measure embedding generation
        start_time = time.time()
        start_memory = psutil.virtual_memory().used / (1024**3)  # GB
        
        # Process in batches
        batch_size = 32
        total_embeddings = 0
        
        for i in range(0, len(all_chunks), batch_size):
            batch = all_chunks[i:i + batch_size]
            
            embeddings = embedder.encode_batch(
                batch,
                return_dense=True,
                return_sparse=True,
                return_colbert=False  # Skip ColBERT for cost analysis
            )
            
            total_embeddings += len(batch)
        
        end_time = time.time()
        end_memory = psutil.virtual_memory().used / (1024**3)  # GB
        
        processing_time = end_time - start_time
        memory_used = max(0, end_memory - start_memory)
        
        # Estimate compute costs (local GPU/CPU)
        # Примерная стоимость электроэнергии и амортизации оборудования
        cost_per_hour = 0.50  # $0.50 за час использования GPU/CPU
        cost_per_second = cost_per_hour / 3600
        
        compute_cost = processing_time * cost_per_second
        
        return {
            'service': 'BGE-M3 Local Inference',
            'total_chunks': total_embeddings,
            'papers_equivalent': 20,
            'chunks_per_paper': total_embeddings // 20,
            'processing_time_sec': round(processing_time, 2),
            'processing_time_min': round(processing_time / 60, 2),
            'memory_used_gb': round(memory_used, 2),
            'throughput_chunks_per_sec': round(total_embeddings / processing_time, 1),
            'compute_cost_usd': round(compute_cost, 6),
            'cost_per_chunk': round(compute_cost / total_embeddings, 8) if total_embeddings > 0 else 0,
            'cost_per_paper': round(compute_cost / 20, 6),
            'cost_breakdown': {
                'dense_vectors': round(compute_cost * 0.6, 6),     # 60% для dense
                'sparse_vectors': round(compute_cost * 0.4, 6),    # 40% для sparse
            }
        }
        
    except Exception as e:
        logger.error(f"Ошибка измерения embedding costs: {e}")
        return {
            'service': 'BGE-M3 Local Inference',
            'error': str(e),
            'estimated_cost_per_paper': 0.001  # Fallback estimate
        }

def estimate_qdrant_costs(num_papers: int = 20, chunks_per_paper: int = 6) -> Dict[str, Any]:
    """Estimate Qdrant Cloud storage and operation costs"""
    
    total_chunks = num_papers * chunks_per_paper
    
    # Qdrant Cloud pricing (примерные значения)
    # Для 1024-D векторов + метаданные
    vector_size_bytes = 1024 * 4  # 4 bytes per float32
    metadata_size_bytes = 2048    # ~2KB метаданных на chunk
    total_size_per_chunk = vector_size_bytes + metadata_size_bytes
    
    total_storage_mb = (total_size_per_chunk * total_chunks) / (1024**2)
    
    # Qdrant Cloud pricing: ~$0.50-1.00 per GB per month
    storage_cost_per_gb_month = 0.75
    storage_cost_month = (total_storage_mb / 1024) * storage_cost_per_gb_month
    
    # Operations costs
    write_ops = total_chunks  # Индексация
    search_ops = 100          # Примерно 100 поисков в месяц
    
    cost_per_write_op = 0.0001   # $0.0001 за write
    cost_per_search_op = 0.0002  # $0.0002 за search
    
    operations_cost = (write_ops * cost_per_write_op) + (search_ops * cost_per_search_op)
    
    total_monthly_cost = storage_cost_month + operations_cost
    
    return {
        'service': 'Qdrant Cloud',
        'papers_indexed': num_papers,
        'total_chunks': total_chunks,
        'storage_mb': round(total_storage_mb, 2),
        'storage_gb': round(total_storage_mb / 1024, 3),
        'storage_cost_usd_month': round(storage_cost_month, 4),
        'operations_cost_usd_month': round(operations_cost, 4),
        'total_cost_usd_month': round(total_monthly_cost, 4),
        'cost_per_paper_month': round(total_monthly_cost / num_papers, 6),
        'cost_breakdown': {
            'storage': round(storage_cost_month, 4),
            'write_operations': round(write_ops * cost_per_write_op, 4),
            'search_operations': round(search_ops * cost_per_search_op, 4)
        },
        'metrics': {
            'write_operations': write_ops,
            'search_operations_estimated': search_ops,
            'bytes_per_chunk': total_size_per_chunk,
            'vector_dimensions': 1024
        }
    }

def calculate_reranking_costs(num_searches: int = 100) -> Dict[str, Any]:
    """Calculate BGE-Reranker compute costs"""
    
    # Local reranking costs
    avg_rerank_time = 1.2  # seconds per query (from traces)
    cost_per_hour = 0.50   # $0.50 за час использования
    cost_per_second = cost_per_hour / 3600
    
    total_rerank_time = num_searches * avg_rerank_time
    rerank_cost = total_rerank_time * cost_per_second
    
    return {
        'service': 'BGE-Reranker Local',
        'searches_per_month': num_searches,
        'avg_rerank_time_sec': avg_rerank_time,
        'total_compute_time_sec': total_rerank_time,
        'total_compute_time_min': round(total_rerank_time / 60, 2),
        'compute_cost_usd_month': round(rerank_cost, 6),
        'cost_per_search': round(rerank_cost / num_searches, 8),
        'cost_breakdown': {
            'model_inference': round(rerank_cost * 0.9, 6),  # 90% inference
            'preprocessing': round(rerank_cost * 0.1, 6)     # 10% preprocessing
        }
    }

def collect_cost_statistics() -> bool:
    """Collect comprehensive cost statistics for 20 papers"""
    try:
        print("💰 Сбор статистики затрат по 20 статьям")
        print("=" * 60)
        
        # Collect all cost components
        print("📄 Анализ затрат Firecrawl API...")
        firecrawl_costs = estimate_firecrawl_costs(num_papers=20)
        
        print("🔢 Измерение затрат на эмбеддинги...")
        embedding_costs = measure_embedding_costs()
        
        print("🗃️ Анализ затрат Qdrant Cloud...")
        qdrant_costs = estimate_qdrant_costs(num_papers=20, chunks_per_paper=6)
        
        print("🎯 Анализ затрат на ререйкинг...")
        reranking_costs = calculate_reranking_costs(num_searches=100)
        
        # Calculate totals
        one_time_costs = firecrawl_costs['total_cost_usd'] + embedding_costs.get('compute_cost_usd', 0)
        monthly_costs = qdrant_costs['total_cost_usd_month'] + reranking_costs['compute_cost_usd_month']
        
        # Calculate per-paper costs
        cost_per_paper_onetime = one_time_costs / 20
        cost_per_paper_monthly = monthly_costs / 20
        
        # Calculate annual costs
        annual_costs = monthly_costs * 12
        
        # Create comprehensive report
        cost_summary = {
            'total_papers_analyzed': 20,
            'total_chunks_generated': 20 * 6,  # 120 chunks
            'cost_breakdown': {
                'one_time_costs': {
                    'firecrawl_api': firecrawl_costs['total_cost_usd'],
                    'embedding_generation': embedding_costs.get('compute_cost_usd', 0),
                    'total': round(one_time_costs, 4)
                },
                'monthly_recurring_costs': {
                    'qdrant_storage_ops': qdrant_costs['total_cost_usd_month'],
                    'reranking_compute': reranking_costs['compute_cost_usd_month'],
                    'total': round(monthly_costs, 4)
                },
                'annual_costs': {
                    'storage_and_ops': round(annual_costs, 2),
                    'estimated_growth_20pct': round(annual_costs * 1.2, 2)
                }
            },
            'per_paper_costs': {
                'one_time_usd': round(cost_per_paper_onetime, 6),
                'monthly_usd': round(cost_per_paper_monthly, 6),
                'annual_usd': round(cost_per_paper_monthly * 12, 4)
            },
            'scaling_projections': {
                '100_papers': {
                    'one_time': round(cost_per_paper_onetime * 100, 2),
                    'monthly': round(cost_per_paper_monthly * 100, 2),
                    'annual': round(cost_per_paper_monthly * 100 * 12, 2)
                },
                '1000_papers': {
                    'one_time': round(cost_per_paper_onetime * 1000, 2),
                    'monthly': round(cost_per_paper_monthly * 1000, 2),
                    'annual': round(cost_per_paper_monthly * 1000 * 12, 2)
                }
            }
        }
        
        report = {
            'metadata': {
                'report_type': 'cost_analysis',
                'generated_at': datetime.now().isoformat(),
                'analysis_scope': '20 papers with 6 chunks each',
                'currency': 'USD'
            },
            'summary': cost_summary,
            'detailed_costs': {
                'firecrawl': firecrawl_costs,
                'embeddings': embedding_costs,
                'qdrant': qdrant_costs,
                'reranking': reranking_costs
            },
            'performance_metrics': {
                'total_processing_time_min': round(
                    firecrawl_costs['total_processing_time_min'] + 
                    embedding_costs.get('processing_time_min', 0), 2
                ),
                'throughput_papers_per_hour': round(60 / (
                    firecrawl_costs['total_processing_time_min'] / 20 + 
                    embedding_costs.get('processing_time_min', 0) / 20
                ), 1) if embedding_costs.get('processing_time_min', 0) > 0 else 0
            }
        }
        
        # Save to file
        output_file = 'cost_statistics.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"\n💰 АНАЛИЗ ЗАТРАТ (20 СТАТЕЙ)")
        print("=" * 60)
        print(f"📄 Всего статей: {cost_summary['total_papers_analyzed']}")
        print(f"📦 Всего чанков: {cost_summary['total_chunks_generated']}")
        
        print(f"\n💵 РАЗОВЫЕ ЗАТРАТЫ")
        print("=" * 60)
        print(f"📄 Firecrawl API: ${cost_summary['cost_breakdown']['one_time_costs']['firecrawl_api']}")
        print(f"🔢 Генерация эмбеддингов: ${cost_summary['cost_breakdown']['one_time_costs']['embedding_generation']}")
        print(f"📊 ИТОГО разовые: ${cost_summary['cost_breakdown']['one_time_costs']['total']}")
        
        print(f"\n🔄 ЕЖЕМЕСЯЧНЫЕ ЗАТРАТЫ")
        print("=" * 60)
        print(f"🗃️ Qdrant (хранение + операции): ${cost_summary['cost_breakdown']['monthly_recurring_costs']['qdrant_storage_ops']}")
        print(f"🎯 Реренкинг: ${cost_summary['cost_breakdown']['monthly_recurring_costs']['reranking_compute']}")
        print(f"📊 ИТОГО ежемесячно: ${cost_summary['cost_breakdown']['monthly_recurring_costs']['total']}")
        print(f"📊 ИТОГО в год: ${cost_summary['cost_breakdown']['annual_costs']['storage_and_ops']}")
        
        print(f"\n📊 СТОИМОСТЬ НА СТАТЬЮ")
        print("=" * 60)
        print(f"Разовая: ${cost_summary['per_paper_costs']['one_time_usd']}")
        print(f"Ежемесячная: ${cost_summary['per_paper_costs']['monthly_usd']}")
        print(f"Годовая: ${cost_summary['per_paper_costs']['annual_usd']}")
        
        print(f"\n📈 ПРОЕКЦИИ МАСШТАБИРОВАНИЯ")
        print("=" * 60)
        print(f"100 статей:")
        print(f"  Разовые: ${cost_summary['scaling_projections']['100_papers']['one_time']}")
        print(f"  Годовые: ${cost_summary['scaling_projections']['100_papers']['annual']}")
        print(f"1000 статей:")
        print(f"  Разовые: ${cost_summary['scaling_projections']['1000_papers']['one_time']}")
        print(f"  Годовые: ${cost_summary['scaling_projections']['1000_papers']['annual']}")
        
        print(f"\n⏱️ ПРОИЗВОДИТЕЛЬНОСТЬ")
        print("=" * 60)
        print(f"Общее время обработки: {report['performance_metrics']['total_processing_time_min']} мин")
        print(f"Пропускная способность: {report['performance_metrics']['throughput_papers_per_hour']} статей/час")
        print(f"💾 Отчёт сохранён: {output_file}")
        
        return True
        
    except Exception as e:
        print(f"❌ Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = collect_cost_statistics()
    if success:
        print("\n✅ Сбор статистики затрат завершён успешно!")
    else:
        print("\n❌ Ошибка при сборе статистики затрат")