#!/usr/bin/env python3
"""
Проверка SLO системы на реальных данных
Анализ соответствия целевым показателям производительности P50/P95 ≤ 2s/5s
"""

import logging
import json
import statistics
from typing import List, Dict, Any, Tuple
from datetime import datetime
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_hybrid_search_data() -> Dict[str, Any]:
    """Load hybrid search traces data"""
    try:
        with open('hybrid_search_traces.json', 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        logger.warning("hybrid_search_traces.json not found")
        return {}

def load_quality_metrics_data() -> Dict[str, Any]:
    """Load search quality metrics data"""
    try:
        with open('search_quality_metrics.json', 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        logger.warning("search_quality_metrics.json not found")
        return {}

def load_cost_data() -> Dict[str, Any]:
    """Load cost statistics data"""
    try:
        with open('cost_statistics.json', 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        logger.warning("cost_statistics.json not found")
        return {}

def calculate_percentiles(values: List[float]) -> Dict[str, float]:
    """Calculate P50, P95, P99 percentiles"""
    if not values:
        return {'p50': 0.0, 'p95': 0.0, 'p99': 0.0}
    
    sorted_values = sorted(values)
    n = len(sorted_values)
    
    return {
        'p50': sorted_values[int(0.5 * n)] if n > 0 else 0.0,
        'p95': sorted_values[int(0.95 * n)] if n > 0 else 0.0,
        'p99': sorted_values[int(0.99 * n)] if n > 0 else 0.0,
        'count': n
    }

def verify_slo_compliance() -> bool:
    """Verify SLO compliance across all system components"""
    try:
        print("🎯 Проверка соответствия SLO системы")
        print("=" * 60)
        
        # Load all data sources
        hybrid_data = load_hybrid_search_data()
        quality_data = load_quality_metrics_data()
        cost_data = load_cost_data()
        
        # SLO targets
        SLO_TARGETS = {
            'p50_latency_sec': 2.0,    # P50 ≤ 2 seconds
            'p95_latency_sec': 5.0,    # P95 ≤ 5 seconds
            'hit_rate_min': 0.9,       # Hit@10 ≥ 90%
            'throughput_min': 100.0,   # ≥ 100 docs/hour processing
            'cost_per_paper_max': 1.0  # ≤ $1 per paper total cost
        }
        
        slo_results = {}
        
        # 1. Latency SLO Analysis (from hybrid search traces)
        print("⏱️ Анализ латентности...")
        if hybrid_data and 'traces' in hybrid_data:
            latencies = [trace['timing']['total_time'] for trace in hybrid_data['traces']]
            latency_percentiles = calculate_percentiles(latencies)
            
            p50_compliant = latency_percentiles['p50'] <= SLO_TARGETS['p50_latency_sec']
            p95_compliant = latency_percentiles['p95'] <= SLO_TARGETS['p95_latency_sec']
            
            slo_results['latency'] = {
                'p50_actual': round(latency_percentiles['p50'], 3),
                'p50_target': SLO_TARGETS['p50_latency_sec'],
                'p50_compliant': p50_compliant,
                'p95_actual': round(latency_percentiles['p95'], 3),
                'p95_target': SLO_TARGETS['p95_latency_sec'],
                'p95_compliant': p95_compliant,
                'overall_compliant': p50_compliant and p95_compliant,
                'sample_count': latency_percentiles['count'],
                'avg_latency': round(statistics.mean(latencies), 3) if latencies else 0
            }
            
            # Component breakdown
            embedding_times = [trace['timing']['embedding_time'] for trace in hybrid_data['traces']]
            search_times = [trace['timing']['search_time'] for trace in hybrid_data['traces']]
            rerank_times = [trace['timing']['rerank_time'] for trace in hybrid_data['traces']]
            
            slo_results['latency']['breakdown'] = {
                'avg_embedding_time': round(statistics.mean(embedding_times), 3),
                'avg_search_time': round(statistics.mean(search_times), 3),
                'avg_rerank_time': round(statistics.mean(rerank_times), 3),
                'rerank_dominance_pct': round((statistics.mean(rerank_times) / statistics.mean(latencies)) * 100, 1)
            }
        else:
            slo_results['latency'] = {'error': 'No hybrid search data available'}
        
        # 2. Quality SLO Analysis
        print("🎯 Анализ качества поиска...")
        if quality_data and 'summary_metrics' in quality_data:
            # Get best performing method metrics
            best_method = None
            best_hit_rate = 0
            
            for method_name, metrics in quality_data['summary_metrics'].items():
                if metrics['avg_hit_at_10'] > best_hit_rate:
                    best_hit_rate = metrics['avg_hit_at_10']
                    best_method = method_name
            
            if best_method:
                best_metrics = quality_data['summary_metrics'][best_method]
                hit_rate_compliant = best_metrics['avg_hit_at_10'] >= SLO_TARGETS['hit_rate_min']
                
                slo_results['quality'] = {
                    'best_method': best_method,
                    'hit_at_10_actual': best_metrics['avg_hit_at_10'],
                    'hit_at_10_target': SLO_TARGETS['hit_rate_min'],
                    'hit_at_10_compliant': hit_rate_compliant,
                    'ndcg_at_10': best_metrics['avg_ndcg_at_10'],
                    'queries_tested': best_metrics['queries_tested'],
                    'overall_compliant': hit_rate_compliant
                }
            else:
                slo_results['quality'] = {'error': 'No quality metrics available'}
        else:
            slo_results['quality'] = {'error': 'No quality data available'}
        
        # 3. Throughput SLO Analysis 
        print("🚀 Анализ пропускной способности...")
        if cost_data and 'performance_metrics' in cost_data:
            throughput = cost_data['performance_metrics'].get('throughput_papers_per_hour', 0)
            throughput_compliant = throughput >= SLO_TARGETS['throughput_min']
            
            slo_results['throughput'] = {
                'papers_per_hour_actual': throughput,
                'papers_per_hour_target': SLO_TARGETS['throughput_min'],
                'throughput_compliant': throughput_compliant,
                'overall_compliant': throughput_compliant
            }
        else:
            slo_results['throughput'] = {'error': 'No throughput data available'}
        
        # 4. Cost SLO Analysis
        print("💰 Анализ затрат...")
        if cost_data and 'summary' in cost_data:
            annual_cost_per_paper = cost_data['summary']['per_paper_costs']['annual_usd']
            cost_compliant = annual_cost_per_paper <= SLO_TARGETS['cost_per_paper_max']
            
            slo_results['cost'] = {
                'annual_cost_per_paper_actual': annual_cost_per_paper,
                'annual_cost_per_paper_target': SLO_TARGETS['cost_per_paper_max'],
                'cost_compliant': cost_compliant,
                'one_time_cost': cost_data['summary']['per_paper_costs']['one_time_usd'],
                'monthly_cost': cost_data['summary']['per_paper_costs']['monthly_usd'],
                'overall_compliant': cost_compliant
            }
        else:
            slo_results['cost'] = {'error': 'No cost data available'}
        
        # 5. Overall SLO Compliance
        compliance_checks = []
        for category, result in slo_results.items():
            if 'overall_compliant' in result:
                compliance_checks.append(result['overall_compliant'])
        
        overall_compliance = all(compliance_checks) if compliance_checks else False
        compliance_rate = sum(compliance_checks) / len(compliance_checks) if compliance_checks else 0
        
        # Generate recommendations
        recommendations = []
        
        if 'latency' in slo_results and not slo_results['latency'].get('overall_compliant', False):
            if slo_results['latency'].get('breakdown', {}).get('rerank_dominance_pct', 0) > 60:
                recommendations.append("Оптимизировать BGE-Reranker (доминирует в латентности)")
            recommendations.append("Рассмотреть GPU ускорение для реренкинга")
        
        if 'quality' in slo_results and not slo_results['quality'].get('overall_compliant', False):
            recommendations.append("Настроить веса гибридного поиска для улучшения качества")
        
        if 'throughput' in slo_results and not slo_results['throughput'].get('overall_compliant', False):
            recommendations.append("Оптимизировать batch processing для увеличения пропускной способности")
        
        if 'cost' in slo_results and not slo_results['cost'].get('overall_compliant', False):
            recommendations.append("Рассмотреть альтернативы Firecrawl API для снижения затрат")
        
        # Create comprehensive report
        slo_report = {
            'metadata': {
                'report_type': 'slo_compliance_verification',
                'generated_at': datetime.now().isoformat(),
                'slo_targets': SLO_TARGETS,
                'data_sources': {
                    'hybrid_search_available': bool(hybrid_data),
                    'quality_metrics_available': bool(quality_data),
                    'cost_data_available': bool(cost_data)
                }
            },
            'compliance_summary': {
                'overall_compliant': overall_compliance,
                'compliance_rate': round(compliance_rate, 2),
                'total_checks': len(compliance_checks),
                'passed_checks': sum(compliance_checks)
            },
            'detailed_results': slo_results,
            'recommendations': recommendations,
            'action_items': [
                "Мониторинг P95 латентности в продакшене",
                "Настройка автоматических алертов при нарушении SLO",
                "Еженедельный review метрик качества",
                "Оптимизация наиболее медленных компонентов"
            ]
        }
        
        # Save report
        output_file = 'slo_compliance_report.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(slo_report, f, indent=2, ensure_ascii=False)
        
        # Display results
        print(f"\n🎯 РЕЗУЛЬТАТЫ ПРОВЕРКИ SLO")
        print("=" * 60)
        print(f"📊 Общее соответствие: {'✅ PASS' if overall_compliance else '❌ FAIL'}")
        print(f"📈 Процент соответствия: {compliance_rate:.1%} ({sum(compliance_checks)}/{len(compliance_checks)})")
        
        print(f"\n📊 ДЕТАЛЬНЫЕ РЕЗУЛЬТАТЫ")
        print("=" * 60)
        
        # Latency results
        if 'latency' in slo_results and 'error' not in slo_results['latency']:
            lat = slo_results['latency']
            print(f"⏱️ Латентность:")
            print(f"   P50: {lat['p50_actual']}s / {lat['p50_target']}s {'✅' if lat['p50_compliant'] else '❌'}")
            print(f"   P95: {lat['p95_actual']}s / {lat['p95_target']}s {'✅' if lat['p95_compliant'] else '❌'}")
            print(f"   Доминирует Rerank: {lat['breakdown']['rerank_dominance_pct']}%")
        
        # Quality results
        if 'quality' in slo_results and 'error' not in slo_results['quality']:
            qual = slo_results['quality']
            print(f"🎯 Качество:")
            print(f"   Hit@10: {qual['hit_at_10_actual']:.3f} / {qual['hit_at_10_target']:.1f} {'✅' if qual['hit_at_10_compliant'] else '❌'}")
            print(f"   nDCG@10: {qual['ndcg_at_10']:.3f}")
            print(f"   Лучший метод: {qual['best_method']}")
        
        # Throughput results
        if 'throughput' in slo_results and 'error' not in slo_results['throughput']:
            thr = slo_results['throughput']
            print(f"🚀 Пропускная способность:")
            print(f"   Статей/час: {thr['papers_per_hour_actual']:.1f} / {thr['papers_per_hour_target']:.1f} {'✅' if thr['throughput_compliant'] else '❌'}")
        
        # Cost results
        if 'cost' in slo_results and 'error' not in slo_results['cost']:
            cost = slo_results['cost']
            print(f"💰 Затраты:")
            print(f"   $/статья/год: ${cost['annual_cost_per_paper_actual']:.4f} / ${cost['annual_cost_per_paper_target']:.2f} {'✅' if cost['cost_compliant'] else '❌'}")
        
        if recommendations:
            print(f"\n🔧 РЕКОМЕНДАЦИИ")
            print("=" * 60)
            for i, rec in enumerate(recommendations, 1):
                print(f"{i}. {rec}")
        
        print(f"\n💾 Отчёт сохранён: {output_file}")
        
        return True
        
    except Exception as e:
        print(f"❌ Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = verify_slo_compliance()
    if success:
        print("\n✅ Проверка SLO завершена успешно!")
    else:
        print("\n❌ Ошибка при проверке SLO")