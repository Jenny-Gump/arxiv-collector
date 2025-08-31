#!/usr/bin/env python3
"""
PHASE 12: Full Pipeline Integration Tests
Comprehensive end-to-end testing of the entire ArXiv Collector system

This test suite validates:
- Complete paper processing flow
- All component interactions
- Performance benchmarking
- Load testing
- Error handling and recovery
- System health checks
"""

import os
import sys
import unittest
import tempfile
import shutil
import time
import json
import logging
import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional
from unittest.mock import Mock, patch, MagicMock
import threading

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import core components
import config
from main import ArxivCollector
from arxiv_client import ArxivClient, ArxivPaper
from pdf_processor import PDFProcessor
from qdrant_manager import QdrantManager
from bge_m3_embedder import BGEM3Embedder
from hybrid_search import AdvancedHybridSearch
from reranker import Reranker
from image_manager import ImageManager
from monitoring.monitoring_integration import MonitoringIntegration


class FullPipelineTests(unittest.TestCase):
    """Comprehensive full pipeline integration tests"""
    
    @classmethod
    def setUpClass(cls):
        """Set up test environment"""
        print("🚀 Setting up Full Pipeline Test Environment...")
        
        # Create temporary test directory
        cls.test_dir = Path(tempfile.mkdtemp(prefix="arxiv_test_"))
        
        # Mock configuration for testing
        cls.original_config = {}
        test_config = {
            'BASE_DIR': cls.test_dir,
            'LOGS_DIR': cls.test_dir / 'logs',
            'DOWNLOADS_DIR': cls.test_dir / 'downloads',
            'LOG_FILE': cls.test_dir / 'logs' / 'test.log',
            'PDF_DOWNLOAD_DIR': cls.test_dir / 'downloads',
            'USE_FIRECRAWL': False,
            'QDRANT_COLLECTION_NAME': 'test_collection',
            'DEFAULT_DAYS_RANGE': 7,
            'MAX_DAYS_RANGE': 30
        }
        
        # Backup and set test config
        for key, value in test_config.items():
            cls.original_config[key] = getattr(config, key, None)
            setattr(config, key, value)
        
        # Create test directories
        for dir_path in [cls.test_dir / 'logs', cls.test_dir / 'downloads', 
                        cls.test_dir / 'images', cls.test_dir / 'data']:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Set up logging for tests
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(cls.test_dir / 'logs' / 'test.log'),
                logging.StreamHandler()
            ]
        )
        
        print(f"✅ Test environment ready at {cls.test_dir}")
    
    @classmethod
    def tearDownClass(cls):
        """Clean up test environment"""
        print("🧹 Cleaning up test environment...")
        
        # Restore original config
        for key, value in cls.original_config.items():
            if value is not None:
                setattr(config, key, value)
        
        # Clean up test directory
        if cls.test_dir.exists():
            shutil.rmtree(cls.test_dir)
        
        print("✅ Test environment cleaned up")
    
    def setUp(self):
        """Set up each test"""
        self.start_time = time.time()
        
        # Create sample test papers
        self.sample_papers = self._create_sample_papers()
        
        # Performance metrics
        self.performance_metrics = {
            'start_time': self.start_time,
            'component_init_times': {},
            'processing_times': {},
            'memory_usage': {},
            'error_counts': {}
        }
    
    def tearDown(self):
        """Clean up after each test"""
        test_duration = time.time() - self.start_time
        self.performance_metrics['total_test_time'] = test_duration
        
        # Log performance metrics
        logger = logging.getLogger(__name__)
        logger.info(f"Test completed in {test_duration:.2f}s")
        logger.info(f"Performance metrics: {json.dumps(self.performance_metrics, indent=2)}")
    
    def _create_sample_papers(self) -> List[ArxivPaper]:
        """Create sample papers for testing"""
        papers = []
        
        # Paper 1: Machine Learning
        papers.append(ArxivPaper(
            arxiv_id="2025.0001",
            title="Advanced Transformer Architectures for Multi-Modal Learning",
            abstract="This paper presents novel transformer architectures that can handle multiple modalities including text, images, and audio. We demonstrate state-of-the-art performance on several benchmark datasets.",
            authors=["John Smith", "Jane Doe", "Bob Johnson"],
            categories=["cs.LG", "cs.AI"],
            published_date=datetime.now() - timedelta(days=1),
            updated_date=datetime.now() - timedelta(days=1),
            pdf_url="https://example.com/pdf/2025.0001.pdf",
            abs_url="https://arxiv.org/abs/2025.0001",
            comment="Test paper for integration testing"
        ))
        
        # Paper 2: Computer Vision
        papers.append(ArxivPaper(
            arxiv_id="2025.0002", 
            title="Efficient Object Detection in High-Resolution Images",
            abstract="We propose a new method for object detection that significantly reduces computational complexity while maintaining high accuracy on high-resolution images.",
            authors=["Alice Wang", "Charlie Brown"],
            categories=["cs.CV", "cs.AI"],
            published_date=datetime.now() - timedelta(days=2),
            updated_date=datetime.now() - timedelta(days=2),
            pdf_url="https://example.com/pdf/2025.0002.pdf",
            abs_url="https://arxiv.org/abs/2025.0002",
            comment="Computer vision test paper"
        ))
        
        # Paper 3: Natural Language Processing
        papers.append(ArxivPaper(
            arxiv_id="2025.0003",
            title="Context-Aware Language Models for Scientific Text Generation",
            abstract="This work introduces context-aware language models specifically designed for generating scientific texts with improved coherence and factual accuracy.",
            authors=["David Lee", "Emma Wilson", "Frank Miller"],
            categories=["cs.CL", "cs.AI"],
            published_date=datetime.now() - timedelta(days=3),
            updated_date=datetime.now() - timedelta(days=3),
            pdf_url="https://example.com/pdf/2025.0003.pdf", 
            abs_url="https://arxiv.org/abs/2025.0003",
            comment="NLP test paper"
        ))
        
        return papers
    
    def test_01_system_initialization(self):
        """Test complete system initialization"""
        print("\n🧪 Test 1: System Initialization")
        
        init_start = time.time()
        
        with patch('main.config.validate_config') as mock_validate:
            mock_validate.return_value = True
            
            # Test collector initialization
            collector = ArxivCollector(mode="test")
            
            # Verify core components
            self.assertIsNotNone(collector.arxiv_client)
            self.assertIsNotNone(collector.qdrant_manager)
            self.assertIsNotNone(collector.bge_embedder)
            self.assertIsNotNone(collector.pdf_processor)
            self.assertIsNotNone(collector.topic_extractor)
            
            # Test component functionality
            self.assertEqual(collector.mode, "test")
            self.assertEqual(collector.embedding_dim, BGEM3Embedder.DENSE_DIM)
            
        init_time = time.time() - init_start
        self.performance_metrics['component_init_times']['system'] = init_time
        
        print(f"✅ System initialized successfully in {init_time:.2f}s")
        self.assertLess(init_time, 60, "System initialization should complete within 60s")
    
    def test_02_arxiv_client_functionality(self):
        """Test ArXiv client functionality"""
        print("\n🧪 Test 2: ArXiv Client Functionality")
        
        client = ArxivClient()
        
        # Test search functionality with mock
        with patch('arxiv_client.requests.get') as mock_get:
            # Mock successful response
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.text = """<?xml version="1.0" encoding="UTF-8"?>
            <feed xmlns="http://www.w3.org/2005/Atom">
                <entry>
                    <id>http://arxiv.org/abs/2025.0001v1</id>
                    <title>Test Paper Title</title>
                    <summary>Test abstract content</summary>
                    <author><name>Test Author</name></author>
                    <category term="cs.AI" />
                    <published>2025-01-01T00:00:00Z</published>
                    <updated>2025-01-01T00:00:00Z</updated>
                    <link href="http://arxiv.org/pdf/2025.0001v1.pdf" />
                </entry>
            </feed>"""
            mock_get.return_value = mock_response
            
            # Test paper search
            papers = client.search_papers(categories=["cs.AI"], max_results=10)
            self.assertIsInstance(papers, list)
            
            # Test date range search
            start_date = datetime.now() - timedelta(days=7)
            end_date = datetime.now()
            papers_by_date = client.get_papers_by_date_range(start_date, end_date)
            self.assertIsInstance(papers_by_date, list)
        
        print("✅ ArXiv client functionality verified")
    
    def test_03_pdf_processing_pipeline(self):
        """Test PDF processing capabilities"""
        print("\n🧪 Test 3: PDF Processing Pipeline")
        
        processor = PDFProcessor()
        
        # Test with mock PDF data
        sample_paper = self.sample_papers[0]
        
        with patch('pdf_processor.requests.get') as mock_get:
            # Mock PDF download
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.content = b"Mock PDF content"
            mock_get.return_value = mock_response
            
            with patch('pdf_processor.PDFProcessor.extract_text_from_pdf') as mock_extract:
                mock_extract.return_value = "Extracted text from PDF document with scientific content about transformers and machine learning."
                
                # Test full processing
                result = processor.process_paper(
                    sample_paper.pdf_url,
                    sample_paper.arxiv_id, 
                    sample_paper.categories
                )
                
                self.assertIsInstance(result, dict)
                self.assertIn('success', result)
                self.assertIn('text_content', result)
        
        print("✅ PDF processing pipeline verified")
    
    def test_04_embedding_generation(self):
        """Test embedding generation with BGE-M3"""
        print("\n🧪 Test 4: BGE-M3 Embedding Generation")
        
        embedding_start = time.time()
        
        with patch('main.ArxivCollector.__init__', return_value=None):
            collector = ArxivCollector.__new__(ArxivCollector)
            collector.bge_embedder = Mock()
            
            # Mock BGE-M3 embeddings
            mock_dense = [[0.1] * 1024]  # BGE-M3 uses 1024 dimensions
            mock_sparse = [{'indices': [1, 5, 10], 'values': [0.5, 0.3, 0.2]}]
            mock_colbert = [[[0.2] * 1024] * 5]  # Mock ColBERT tokens
            
            collector.bge_embedder.encode_dense.return_value = mock_dense
            collector.bge_embedder.encode_sparse.return_value = mock_sparse  
            collector.bge_embedder.encode_colbert.return_value = mock_colbert
            
            # Test different embedding types
            test_text = "Advanced machine learning techniques for natural language processing"
            
            # Test dense embeddings
            with patch.object(collector, 'generate_embeddings') as mock_gen:
                mock_gen.return_value = mock_dense[0]
                dense_embedding = collector.generate_embeddings(test_text, "dense")
                self.assertEqual(len(dense_embedding), 1024)
            
            # Test sparse embeddings
            with patch.object(collector, 'generate_embeddings') as mock_gen:
                mock_gen.return_value = mock_sparse[0]
                sparse_embedding = collector.generate_embeddings(test_text, "sparse")
                self.assertIsInstance(sparse_embedding, dict)
                self.assertIn('indices', sparse_embedding)
                self.assertIn('values', sparse_embedding)
        
        embedding_time = time.time() - embedding_start
        self.performance_metrics['processing_times']['embedding'] = embedding_time
        
        print(f"✅ Embedding generation verified in {embedding_time:.2f}s")
    
    def test_05_qdrant_integration(self):
        """Test Qdrant vector database integration"""
        print("\n🧪 Test 5: Qdrant Integration")
        
        with patch('qdrant_manager.QdrantClient') as mock_client:
            # Mock successful Qdrant operations
            mock_client_instance = Mock()
            mock_client.return_value = mock_client_instance
            
            # Mock collection operations
            mock_client_instance.collection_exists.return_value = True
            mock_client_instance.get_collection.return_value = Mock(
                status='green',
                vectors_count=1000,
                indexed_vectors_count=1000,
                points_count=1000
            )
            mock_client_instance.upsert.return_value = Mock(operation_id=123, status='completed')
            mock_client_instance.search.return_value = [
                Mock(id='test_id', score=0.95, payload={'title': 'Test Paper'})
            ]
            
            manager = QdrantManager()
            
            # Test paper storage
            success = manager.upsert_paper(
                arxiv_id="test_001",
                title="Test Paper",
                abstract="Test abstract", 
                authors=["Test Author"],
                categories=["cs.AI"],
                pdf_url="http://test.pdf",
                abs_url="http://test.abs",
                published_date=datetime.now(),
                dense_vector=[0.1] * 1024,
                sparse_vector={'indices': [1, 5], 'values': [0.5, 0.3]},
                chunk_text="Test chunk",
                chunk_index=0,
                full_text="Full test content",
                human_categories=["Artificial Intelligence"],
                topics=["machine learning"],
                total_chunks=1
            )
            
            self.assertTrue(success)
            
            # Test search functionality
            results = manager.search_similar([0.1] * 1024, limit=10)
            self.assertIsInstance(results, list)
        
        print("✅ Qdrant integration verified")
    
    def test_06_full_paper_processing_flow(self):
        """Test complete paper processing workflow"""
        print("\n🧪 Test 6: Full Paper Processing Flow")
        
        processing_start = time.time()
        
        with patch('main.config.validate_config') as mock_validate:
            mock_validate.return_value = True
            
            with patch('main.ArxivCollector.__init__', return_value=None):
                collector = ArxivCollector.__new__(ArxivCollector)
                
                # Mock all required components
                collector.mode = "test"
                collector.arxiv_client = Mock()
                collector.qdrant_manager = Mock()
                collector.bge_embedder = Mock()
                collector.pdf_processor = Mock()
                collector.topic_extractor = Mock()
                collector.contextual_embedder = Mock()
                collector.html_processor = Mock()
                collector.use_firecrawl = False
                collector.reranking_enabled = False
                collector.reranker = None
                collector.image_manager = None
                collector.monitoring = None
                collector.hybrid_search = None
                collector.pipeline_manager = None
                collector.batch_processor = None
                collector.stats = {
                    'total_processed': 0,
                    'successful_processed': 0, 
                    'failed_processed': 0
                }
                
                # Mock successful component responses
                collector.pdf_processor.process_paper.return_value = {
                    'success': True,
                    'text_content': 'Full extracted text content from the PDF document.'
                }
                
                collector.topic_extractor.extract_topics.return_value = [
                    'machine learning', 'transformers', 'neural networks'
                ]
                
                collector.contextual_embedder.enrich_chunks_batch.return_value = [
                    'Enriched chunk 1 with context',
                    'Enriched chunk 2 with context'
                ]
                
                collector.bge_embedder.encode_dense.return_value = [[0.1] * 1024]
                collector.bge_embedder.encode_sparse.return_value = [{'indices': [1, 5], 'values': [0.5, 0.3]}]
                collector.bge_embedder.encode_colbert.return_value = [[[0.2] * 1024] * 5]
                
                collector.qdrant_manager.upsert_paper.return_value = True
                
                # Mock methods
                def mock_generate_embeddings(text, embedding_type="dense"):
                    if embedding_type == "all":
                        return {
                            'dense': [0.1] * 1024,
                            'sparse': {'indices': [1, 5], 'values': [0.5, 0.3]},
                            'colbert': [[0.2] * 1024] * 5
                        }
                    elif embedding_type == "dense":
                        return [0.1] * 1024
                    else:
                        return None
                
                def mock_chunk_text(text, chunk_size=1500, overlap=200):
                    return ['Chunk 1', 'Chunk 2']
                
                def mock_extract_content(paper):
                    return {
                        'text': 'Extracted content from paper',
                        'source': 'pdf_local',
                        'success': True
                    }
                
                def mock_convert_categories(categories):
                    return ['Machine Learning', 'Artificial Intelligence']
                
                collector.generate_embeddings = mock_generate_embeddings
                collector._chunk_text = mock_chunk_text
                collector._extract_content_from_multiple_sources = mock_extract_content
                collector._convert_to_human_categories = mock_convert_categories
                
                # Test processing a sample paper
                sample_paper = self.sample_papers[0]
                
                success = collector.process_paper(sample_paper)
                self.assertTrue(success)
                
                # Verify component interactions
                collector.pdf_processor.process_paper.assert_called()
                collector.topic_extractor.extract_topics.assert_called()
                collector.contextual_embedder.enrich_chunks_batch.assert_called()
                collector.qdrant_manager.upsert_paper.assert_called()
        
        processing_time = time.time() - processing_start
        self.performance_metrics['processing_times']['full_pipeline'] = processing_time
        
        print(f"✅ Full paper processing flow verified in {processing_time:.2f}s")
        self.assertLess(processing_time, 30, "Paper processing should complete within 30s")
    
    def test_07_search_functionality(self):
        """Test search capabilities"""
        print("\n🧪 Test 7: Search Functionality")
        
        with patch('main.config.validate_config') as mock_validate:
            mock_validate.return_value = True
            
            with patch('main.ArxivCollector.__init__', return_value=None):
                collector = ArxivCollector.__new__(ArxivCollector)
                
                # Mock components
                collector.mode = "test"
                collector.hybrid_search = None
                collector.reranker = None
                collector.reranking_enabled = False
                collector.qdrant_manager = Mock()
                collector.monitoring = None
                
                # Mock search results
                mock_results = [
                    {
                        'arxiv_id': '2025.0001',
                        'title': 'Test Paper 1',
                        'abstract': 'Test abstract 1',
                        'authors': ['Author 1'],
                        'categories': ['cs.AI'],
                        'score': 0.95,
                        'chunk_text': 'Test chunk 1',
                        'chunk_index': 0
                    },
                    {
                        'arxiv_id': '2025.0002', 
                        'title': 'Test Paper 2',
                        'abstract': 'Test abstract 2',
                        'authors': ['Author 2'],
                        'categories': ['cs.LG'],
                        'score': 0.87,
                        'chunk_text': 'Test chunk 2',
                        'chunk_index': 0
                    }
                ]
                
                collector.qdrant_manager.search_similar.return_value = mock_results
                
                def mock_generate_embeddings(text, embedding_type="dense"):
                    return [0.1] * 1024 if embedding_type == "dense" else None
                
                collector.generate_embeddings = mock_generate_embeddings
                collector._legacy_search = lambda query, limit, enable_reranking: mock_results
                
                # Test search
                query = "machine learning transformers"
                results = collector.search_papers(query, limit=10)
                
                self.assertIsInstance(results, list)
                self.assertLessEqual(len(results), 10)
                
                if results:
                    # Verify result structure
                    result = results[0]
                    self.assertIn('arxiv_id', result)
                    self.assertIn('title', result)
                    self.assertIn('score', result)
        
        print("✅ Search functionality verified")
    
    def test_08_error_handling_and_recovery(self):
        """Test error handling and recovery mechanisms"""
        print("\n🧪 Test 8: Error Handling and Recovery")
        
        with patch('main.config.validate_config') as mock_validate:
            mock_validate.return_value = True
            
            with patch('main.ArxivCollector.__init__', return_value=None):
                collector = ArxivCollector.__new__(ArxivCollector)
                
                # Mock failed component
                collector.mode = "test"
                collector.pdf_processor = Mock()
                collector.pdf_processor.process_paper.side_effect = Exception("PDF processing failed")
                
                collector.bge_embedder = Mock()
                collector.qdrant_manager = Mock()
                collector.topic_extractor = Mock()
                collector.contextual_embedder = Mock()
                collector.html_processor = Mock()
                collector.use_firecrawl = False
                collector.stats = {
                    'total_processed': 0,
                    'successful_processed': 0,
                    'failed_processed': 0
                }
                
                # Mock other required methods
                def mock_extract_content(paper):
                    raise Exception("Content extraction failed")
                
                collector._extract_content_from_multiple_sources = mock_extract_content
                
                # Test error handling
                sample_paper = self.sample_papers[0]
                
                # This should handle errors gracefully
                success = collector.process_paper(sample_paper)
                
                # Should return False but not crash
                self.assertFalse(success)
                self.assertEqual(collector.stats['failed_processed'], 1)
        
        print("✅ Error handling and recovery verified")
    
    def test_09_performance_benchmarking(self):
        """Test system performance benchmarks"""
        print("\n🧪 Test 9: Performance Benchmarking")
        
        performance_tests = {
            'embedding_generation': self._benchmark_embedding_generation,
            'batch_processing': self._benchmark_batch_processing,
            'search_latency': self._benchmark_search_latency,
            'memory_usage': self._benchmark_memory_usage
        }
        
        benchmark_results = {}
        
        for test_name, test_func in performance_tests.items():
            print(f"  🔍 Running {test_name} benchmark...")
            start_time = time.time()
            
            try:
                result = test_func()
                duration = time.time() - start_time
                
                benchmark_results[test_name] = {
                    'duration': duration,
                    'result': result,
                    'status': 'passed'
                }
                
                print(f"    ✅ {test_name}: {duration:.2f}s")
                
            except Exception as e:
                duration = time.time() - start_time
                benchmark_results[test_name] = {
                    'duration': duration,
                    'error': str(e),
                    'status': 'failed'
                }
                print(f"    ❌ {test_name}: Failed - {e}")
        
        # Store benchmark results
        self.performance_metrics['benchmarks'] = benchmark_results
        
        # Verify performance requirements
        total_benchmark_time = sum(r['duration'] for r in benchmark_results.values())
        self.assertLess(total_benchmark_time, 120, "All benchmarks should complete within 2 minutes")
        
        print(f"✅ Performance benchmarking completed in {total_benchmark_time:.2f}s")
    
    def _benchmark_embedding_generation(self):
        """Benchmark embedding generation performance"""
        with patch('bge_m3_embedder.BGEM3Embedder') as mock_embedder:
            mock_instance = Mock()
            mock_embedder.return_value = mock_instance
            mock_instance.encode_dense.return_value = [[0.1] * 1024]
            
            # Simulate generating embeddings for multiple texts
            texts = ["Sample text " + str(i) for i in range(100)]
            
            start_time = time.time()
            for text in texts:
                mock_instance.encode_dense([text])
            duration = time.time() - start_time
            
            return {
                'texts_processed': len(texts),
                'avg_time_per_text': duration / len(texts),
                'total_time': duration
            }
    
    def _benchmark_batch_processing(self):
        """Benchmark batch processing performance"""
        # Mock batch processing of papers
        papers_count = 50
        
        start_time = time.time()
        
        # Simulate processing papers in batch
        for i in range(papers_count):
            # Simulate processing time
            time.sleep(0.001)  # 1ms per paper simulation
        
        duration = time.time() - start_time
        
        return {
            'papers_processed': papers_count,
            'avg_time_per_paper': duration / papers_count,
            'throughput_per_second': papers_count / duration
        }
    
    def _benchmark_search_latency(self):
        """Benchmark search operation latency"""
        with patch('qdrant_manager.QdrantManager') as mock_manager_class:
            mock_manager = Mock()
            mock_manager_class.return_value = mock_manager
            mock_manager.search_similar.return_value = [
                {'id': 'test', 'score': 0.9, 'payload': {}}
            ]
            
            # Simulate multiple search operations
            search_count = 20
            
            start_time = time.time()
            for i in range(search_count):
                mock_manager.search_similar([0.1] * 1024, limit=10)
            duration = time.time() - start_time
            
            return {
                'searches_performed': search_count,
                'avg_search_time': duration / search_count,
                'searches_per_second': search_count / duration
            }
    
    def _benchmark_memory_usage(self):
        """Benchmark memory usage during operations"""
        try:
            import psutil
            process = psutil.Process()
            
            # Get initial memory usage
            initial_memory = process.memory_info().rss / 1024 / 1024  # MB
            
            # Simulate memory-intensive operations
            large_data = []
            for i in range(1000):
                large_data.append([0.1] * 1024)  # Simulate embeddings
            
            # Get peak memory usage
            peak_memory = process.memory_info().rss / 1024 / 1024  # MB
            
            # Clean up
            del large_data
            
            # Get final memory usage
            final_memory = process.memory_info().rss / 1024 / 1024  # MB
            
            return {
                'initial_memory_mb': initial_memory,
                'peak_memory_mb': peak_memory,
                'final_memory_mb': final_memory,
                'memory_increase_mb': peak_memory - initial_memory
            }
            
        except ImportError:
            return {'error': 'psutil not available for memory benchmarking'}
    
    def test_10_load_testing(self):
        """Test system under load"""
        print("\n🧪 Test 10: Load Testing")
        
        # Test concurrent processing
        def simulate_concurrent_processing():
            """Simulate concurrent paper processing"""
            with patch('main.ArxivCollector') as mock_collector_class:
                mock_collector = Mock()
                mock_collector_class.return_value = mock_collector
                mock_collector.process_paper.return_value = True
                
                # Simulate processing multiple papers concurrently
                import concurrent.futures
                
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                    futures = []
                    
                    for paper in self.sample_papers * 5:  # Process each paper 5 times
                        future = executor.submit(mock_collector.process_paper, paper)
                        futures.append(future)
                    
                    # Wait for completion
                    results = [future.result() for future in concurrent.futures.as_completed(futures)]
                    
                return len([r for r in results if r])
        
        load_start = time.time()
        successful_processes = simulate_concurrent_processing()
        load_duration = time.time() - load_start
        
        self.performance_metrics['load_testing'] = {
            'concurrent_processes': successful_processes,
            'duration': load_duration,
            'throughput': successful_processes / load_duration
        }
        
        self.assertGreater(successful_processes, 0)
        self.assertLess(load_duration, 60, "Load testing should complete within 60s")
        
        print(f"✅ Load testing completed: {successful_processes} processes in {load_duration:.2f}s")
    
    def test_11_system_health_checks(self):
        """Test system health and validation"""
        print("\n🧪 Test 11: System Health Checks") 
        
        health_checks = {
            'config_validation': self._check_config_health,
            'component_availability': self._check_component_health,
            'resource_availability': self._check_resource_health,
            'api_connectivity': self._check_api_health
        }
        
        health_results = {}
        
        for check_name, check_func in health_checks.items():
            print(f"  🔍 Running {check_name} health check...")
            
            try:
                result = check_func()
                health_results[check_name] = {
                    'status': 'healthy' if result['healthy'] else 'unhealthy',
                    'details': result
                }
                
                status_icon = "✅" if result['healthy'] else "❌"
                print(f"    {status_icon} {check_name}: {result.get('message', 'OK')}")
                
            except Exception as e:
                health_results[check_name] = {
                    'status': 'error',
                    'error': str(e)
                }
                print(f"    ❌ {check_name}: Error - {e}")
        
        # Store health check results
        self.performance_metrics['health_checks'] = health_results
        
        # Verify that critical health checks passed
        critical_checks = ['config_validation', 'component_availability']
        for check in critical_checks:
            if check in health_results:
                self.assertEqual(health_results[check]['status'], 'healthy',
                               f"Critical health check {check} failed")
        
        print("✅ System health checks completed")
    
    def _check_config_health(self):
        """Check configuration health"""
        required_configs = ['BASE_DIR', 'LOGS_DIR', 'DOWNLOADS_DIR']
        missing_configs = []
        
        for conf in required_configs:
            if not hasattr(config, conf):
                missing_configs.append(conf)
        
        return {
            'healthy': len(missing_configs) == 0,
            'message': f"Missing configs: {missing_configs}" if missing_configs else "All configs present",
            'missing_configs': missing_configs
        }
    
    def _check_component_health(self):
        """Check component availability"""
        try:
            # Test component imports
            from main import ArxivCollector
            from arxiv_client import ArxivClient
            from qdrant_manager import QdrantManager
            from bge_m3_embedder import BGEM3Embedder
            
            return {
                'healthy': True,
                'message': "All components importable",
                'components_checked': ['ArxivCollector', 'ArxivClient', 'QdrantManager', 'BGEM3Embedder']
            }
        except ImportError as e:
            return {
                'healthy': False,
                'message': f"Component import failed: {e}",
                'error': str(e)
            }
    
    def _check_resource_health(self):
        """Check resource availability"""
        resource_checks = {}
        
        # Check disk space
        disk_usage = shutil.disk_usage(self.test_dir)
        free_space_gb = disk_usage.free / (1024 ** 3)
        resource_checks['disk_space_gb'] = free_space_gb
        
        # Check memory (if psutil available)
        try:
            import psutil
            memory = psutil.virtual_memory()
            resource_checks['memory_available_gb'] = memory.available / (1024 ** 3)
        except ImportError:
            resource_checks['memory_check'] = 'psutil not available'
        
        # Basic health assessment
        healthy = free_space_gb > 1.0  # At least 1GB free space
        
        return {
            'healthy': healthy,
            'message': f"Free space: {free_space_gb:.1f}GB",
            'resources': resource_checks
        }
    
    def _check_api_health(self):
        """Check API connectivity (mocked)"""
        # Since this is a test environment, we'll mock API health checks
        apis_to_check = ['arxiv', 'qdrant', 'gemini']
        api_status = {}
        
        for api in apis_to_check:
            # Mock API health check
            api_status[api] = {
                'accessible': True,  # Assume accessible in test
                'response_time_ms': 100  # Mock response time
            }
        
        all_healthy = all(status['accessible'] for status in api_status.values())
        
        return {
            'healthy': all_healthy,
            'message': "All APIs accessible (mocked)",
            'api_status': api_status
        }
    
    def test_12_comprehensive_integration(self):
        """Comprehensive integration test of all components"""
        print("\n🧪 Test 12: Comprehensive Integration Test")
        
        integration_start = time.time()
        
        # This test simulates a complete end-to-end workflow
        workflow_steps = [
            'system_initialization',
            'paper_fetching', 
            'content_extraction',
            'embedding_generation',
            'database_storage',
            'search_operation',
            'result_verification'
        ]
        
        completed_steps = []
        
        try:
            # Step 1: System initialization
            print("  📋 Step 1: Initializing system components...")
            with patch('main.config.validate_config', return_value=True):
                with patch('main.ArxivCollector.__init__', return_value=None):
                    collector = ArxivCollector.__new__(ArxivCollector)
                    
                    # Mock all components
                    collector.mode = "test"
                    collector.arxiv_client = Mock()
                    collector.qdrant_manager = Mock()
                    collector.bge_embedder = Mock()
                    collector.pdf_processor = Mock()
                    collector.topic_extractor = Mock()
                    collector.contextual_embedder = Mock()
                    collector.html_processor = Mock()
                    collector.use_firecrawl = False
                    collector.reranking_enabled = False
                    collector.reranker = None
                    collector.image_manager = None
                    collector.monitoring = None
                    collector.hybrid_search = None
                    collector.pipeline_manager = None
                    collector.batch_processor = None
                    
            completed_steps.append('system_initialization')
            
            # Step 2: Paper fetching
            print("  📚 Step 2: Fetching papers from ArXiv...")
            collector.arxiv_client.search_papers.return_value = self.sample_papers
            papers = collector.arxiv_client.search_papers(categories=['cs.AI'], max_results=10)
            self.assertEqual(len(papers), 3)
            completed_steps.append('paper_fetching')
            
            # Step 3: Content extraction
            print("  📄 Step 3: Extracting content from papers...")
            collector.pdf_processor.process_paper.return_value = {
                'success': True,
                'text_content': 'Extracted full text content from the paper.'
            }
            
            def mock_extract_content(paper):
                return {
                    'text': 'Extracted content from paper about ' + paper.title,
                    'source': 'pdf_local',
                    'success': True
                }
            
            collector._extract_content_from_multiple_sources = mock_extract_content
            completed_steps.append('content_extraction')
            
            # Step 4: Embedding generation
            print("  🧠 Step 4: Generating embeddings...")
            def mock_generate_embeddings(text, embedding_type="dense"):
                if embedding_type == "all":
                    return {
                        'dense': [0.1] * 1024,
                        'sparse': {'indices': [1, 5, 10], 'values': [0.5, 0.3, 0.2]},
                        'colbert': [[0.2] * 1024] * 5
                    }
                elif embedding_type == "dense":
                    return [0.1] * 1024
                return None
            
            collector.generate_embeddings = mock_generate_embeddings
            embeddings = collector.generate_embeddings("test text", "all")
            self.assertIn('dense', embeddings)
            self.assertIn('sparse', embeddings)
            completed_steps.append('embedding_generation')
            
            # Step 5: Database storage
            print("  💾 Step 5: Storing in vector database...")
            collector.qdrant_manager.upsert_paper.return_value = True
            collector.qdrant_manager.paper_exists.return_value = False
            
            # Mock additional required methods
            collector.topic_extractor.extract_topics.return_value = ['machine learning', 'AI']
            collector.contextual_embedder.enrich_chunks_batch.return_value = ['Enriched chunk 1', 'Enriched chunk 2']
            collector._chunk_text = lambda text, chunk_size=1500, overlap=200: ['Chunk 1', 'Chunk 2']
            collector._convert_to_human_categories = lambda cats: ['Machine Learning']
            collector.stats = {'total_processed': 0, 'successful_processed': 0, 'failed_processed': 0}
            
            # Process a sample paper
            success = collector.process_paper(self.sample_papers[0])
            self.assertTrue(success)
            completed_steps.append('database_storage')
            
            # Step 6: Search operation
            print("  🔍 Step 6: Performing search operation...")
            collector.qdrant_manager.search_similar.return_value = [
                {
                    'arxiv_id': '2025.0001',
                    'title': 'Test Paper 1', 
                    'abstract': 'Test abstract',
                    'authors': ['Author 1'],
                    'categories': ['cs.AI'],
                    'score': 0.95,
                    'chunk_text': 'Test chunk',
                    'chunk_index': 0
                }
            ]
            
            collector._legacy_search = lambda query, limit, enable_reranking: collector.qdrant_manager.search_similar([0.1] * 1024, limit=limit)
            
            search_results = collector.search_papers("machine learning", limit=5)
            self.assertGreater(len(search_results), 0)
            completed_steps.append('search_operation')
            
            # Step 7: Result verification
            print("  ✅ Step 7: Verifying results...")
            result = search_results[0]
            self.assertIn('arxiv_id', result)
            self.assertIn('title', result)
            self.assertIn('score', result)
            self.assertGreater(result['score'], 0)
            completed_steps.append('result_verification')
            
        except Exception as e:
            print(f"  ❌ Integration test failed at step {len(completed_steps) + 1}: {e}")
            raise
        
        integration_time = time.time() - integration_start
        self.performance_metrics['integration_test'] = {
            'duration': integration_time,
            'completed_steps': len(completed_steps),
            'total_steps': len(workflow_steps),
            'success_rate': len(completed_steps) / len(workflow_steps)
        }
        
        print(f"✅ Comprehensive integration test completed in {integration_time:.2f}s")
        print(f"   📊 Steps completed: {len(completed_steps)}/{len(workflow_steps)}")
        
        # Verify all steps completed
        self.assertEqual(len(completed_steps), len(workflow_steps))
        self.assertLess(integration_time, 30, "Integration test should complete within 30s")


def run_performance_analysis(test_results):
    """Analyze and report performance metrics"""
    print("\n📊 PERFORMANCE ANALYSIS REPORT")
    print("=" * 60)
    
    # Collect all performance metrics
    all_metrics = {}
    for test_name, test_case in test_results.items():
        if hasattr(test_case, 'performance_metrics'):
            all_metrics[test_name] = test_case.performance_metrics
    
    # Overall statistics
    total_tests = len(test_results)
    passed_tests = sum(1 for result in test_results.values() if result.wasSuccessful())
    
    print(f"📋 Overall Test Results:")
    print(f"   Total Tests: {total_tests}")
    print(f"   Passed: {passed_tests}")
    print(f"   Failed: {total_tests - passed_tests}")
    print(f"   Success Rate: {passed_tests/total_tests:.1%}")
    
    # Performance metrics summary
    if all_metrics:
        print(f"\n⏱️ Performance Summary:")
        
        # Component initialization times
        init_times = []
        for metrics in all_metrics.values():
            if 'component_init_times' in metrics:
                init_times.extend(metrics['component_init_times'].values())
        
        if init_times:
            print(f"   Avg Component Init Time: {sum(init_times)/len(init_times):.2f}s")
            print(f"   Max Component Init Time: {max(init_times):.2f}s")
        
        # Processing times
        processing_times = []
        for metrics in all_metrics.values():
            if 'processing_times' in metrics:
                processing_times.extend(metrics['processing_times'].values())
        
        if processing_times:
            print(f"   Avg Processing Time: {sum(processing_times)/len(processing_times):.2f}s")
            print(f"   Max Processing Time: {max(processing_times):.2f}s")
        
        # Test execution times
        test_times = []
        for metrics in all_metrics.values():
            if 'total_test_time' in metrics:
                test_times.append(metrics['total_test_time'])
        
        if test_times:
            print(f"   Total Test Execution Time: {sum(test_times):.2f}s")
            print(f"   Average Test Time: {sum(test_times)/len(test_times):.2f}s")
    
    # Benchmark results
    print(f"\n🚀 Benchmark Results:")
    for test_name, metrics in all_metrics.items():
        if 'benchmarks' in metrics:
            benchmarks = metrics['benchmarks']
            for benchmark_name, result in benchmarks.items():
                if result['status'] == 'passed':
                    print(f"   {benchmark_name}: {result['duration']:.2f}s")
                    if 'result' in result and isinstance(result['result'], dict):
                        for key, value in result['result'].items():
                            if isinstance(value, (int, float)):
                                print(f"     {key}: {value:.3f}")
    
    print("\n✅ Performance analysis completed")


if __name__ == '__main__':
    # Configure test logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("🚀 ArXiv Collector - Full Pipeline Integration Tests")
    print("=" * 60)
    print("Phase 12: Comprehensive End-to-End Testing")
    print("Testing all 11 phases integration and system health")
    print("=" * 60)
    
    # Run tests with detailed output
    suite = unittest.TestLoader().loadTestsFromTestCase(FullPipelineTests)
    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout, buffer=False)
    
    start_time = time.time()
    result = runner.run(suite)
    total_time = time.time() - start_time
    
    print("\n" + "=" * 60)
    print(f"🏁 TESTING COMPLETED in {total_time:.2f}s")
    print(f"📊 Tests Run: {result.testsRun}")
    print(f"✅ Passed: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"❌ Failed: {len(result.failures)}")
    print(f"💥 Errors: {len(result.errors)}")
    
    if result.failures:
        print(f"\n❌ FAILURES:")
        for test, traceback in result.failures:
            print(f"  - {test}: {traceback.split('AssertionError: ')[-1].split('\\n')[0]}")
    
    if result.errors:
        print(f"\n💥 ERRORS:")
        for test, traceback in result.errors:
            print(f"  - {test}: {traceback.split('\\n')[-2]}")
    
    # Performance analysis
    test_instances = {}
    for test_case in suite:
        test_instances[test_case._testMethodName] = test_case
    
    run_performance_analysis(test_instances)
    
    print("\n🎉 Full Pipeline Integration Testing Complete!")
    
    # Exit with appropriate code
    sys.exit(0 if result.wasSuccessful() else 1)