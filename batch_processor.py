#!/usr/bin/env python3
"""
Batch Processor for ArXiv Collector
Manages batch processing operations with parallel execution, resource pooling,
and intelligent workload distribution for high-throughput paper processing.

Phase 10: Production-ready batch processing with advanced scheduling
"""

import logging
import time
import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Any, Optional, Union, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed, Future, TimeoutError
from dataclasses import dataclass, field
from enum import Enum
import threading
import queue
import multiprocessing
import psutil
import json

import config as app_config
from pipeline_manager import PipelineManager, ProcessingTask, TaskStatus, PipelineStatus

# Set up logging
logger = logging.getLogger(__name__)

class BatchStrategy(Enum):
    """Batch processing strategies"""
    SEQUENTIAL = "sequential"           # Process batches one after another
    PARALLEL_THREAD = "parallel_thread" # Parallel processing with threads
    PARALLEL_PROCESS = "parallel_process" # Parallel processing with processes
    ADAPTIVE = "adaptive"               # Adaptive based on system resources
    PRIORITY_QUEUE = "priority_queue"   # Priority-based processing

class ResourceMode(Enum):
    """Resource utilization modes"""
    CONSERVATIVE = "conservative"      # Use 50% of available resources
    BALANCED = "balanced"             # Use 75% of available resources  
    AGGRESSIVE = "aggressive"         # Use 90% of available resources
    CUSTOM = "custom"                 # User-defined resource limits

@dataclass
class BatchConfig:
    """Batch processing configuration"""
    batch_size: int = 20
    max_concurrent_batches: int = 3
    strategy: BatchStrategy = BatchStrategy.ADAPTIVE
    resource_mode: ResourceMode = ResourceMode.BALANCED
    timeout_per_batch: float = 300.0  # 5 minutes
    retry_failed_batches: bool = True
    max_batch_retries: int = 2
    memory_limit_mb: Optional[int] = None
    cpu_limit_percent: Optional[int] = None
    enable_progress_tracking: bool = True
    save_intermediate_results: bool = True

@dataclass
class BatchMetrics:
    """Batch processing metrics"""
    total_batches: int = 0
    completed_batches: int = 0
    failed_batches: int = 0
    papers_processed: int = 0
    papers_successful: int = 0
    papers_failed: int = 0
    total_processing_time: float = 0.0
    average_batch_time: float = 0.0
    throughput_papers_per_minute: float = 0.0
    memory_peak_mb: float = 0.0
    cpu_usage_percent: float = 0.0
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None

@dataclass
class Batch:
    """A batch of papers to process"""
    batch_id: str
    papers: List[Dict[str, Any]]
    priority: int = 0
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    status: TaskStatus = TaskStatus.PENDING
    attempts: int = 0
    max_attempts: int = 2
    processing_time: Optional[float] = None
    success_count: int = 0
    failure_count: int = 0
    error_message: Optional[str] = None

class ResourceMonitor:
    """System resource monitoring for adaptive processing"""
    
    def __init__(self):
        self.cpu_count = multiprocessing.cpu_count()
        self.total_memory_mb = psutil.virtual_memory().total / (1024 * 1024)
        self._monitoring = False
        self._monitor_thread = None
        self.current_stats = {
            'cpu_percent': 0.0,
            'memory_mb': 0.0,
            'memory_percent': 0.0,
            'available_memory_mb': 0.0
        }
    
    def start_monitoring(self, interval: float = 1.0):
        """Start resource monitoring"""
        if self._monitoring:
            return
        
        self._monitoring = True
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            args=(interval,),
            daemon=True
        )
        self._monitor_thread.start()
        logger.debug("Resource monitoring started")
    
    def stop_monitoring(self):
        """Stop resource monitoring"""
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2.0)
        logger.debug("Resource monitoring stopped")
    
    def _monitor_loop(self, interval: float):
        """Resource monitoring loop"""
        while self._monitoring:
            try:
                # CPU usage
                self.current_stats['cpu_percent'] = psutil.cpu_percent(interval=0.1)
                
                # Memory usage
                memory = psutil.virtual_memory()
                self.current_stats['memory_mb'] = memory.used / (1024 * 1024)
                self.current_stats['memory_percent'] = memory.percent
                self.current_stats['available_memory_mb'] = memory.available / (1024 * 1024)
                
                time.sleep(interval)
            except Exception as e:
                logger.warning(f"Resource monitoring error: {e}")
                time.sleep(interval * 2)
    
    def get_optimal_workers(self, resource_mode: ResourceMode) -> int:
        """Calculate optimal number of workers based on resources"""
        if resource_mode == ResourceMode.CONSERVATIVE:
            return max(1, int(self.cpu_count * 0.5))
        elif resource_mode == ResourceMode.BALANCED:
            return max(1, int(self.cpu_count * 0.75))
        elif resource_mode == ResourceMode.AGGRESSIVE:
            return max(1, int(self.cpu_count * 0.9))
        else:
            return self.cpu_count
    
    def should_throttle(self, cpu_threshold: float = 85.0, memory_threshold: float = 80.0) -> bool:
        """Check if processing should be throttled due to high resource usage"""
        return (self.current_stats['cpu_percent'] > cpu_threshold or
                self.current_stats['memory_percent'] > memory_threshold)

class BatchProcessor:
    """
    High-performance batch processor for ArXiv papers
    
    Features:
    - Multiple processing strategies (sequential, parallel threads/processes)
    - Adaptive resource management based on system load
    - Intelligent batch sizing and scheduling
    - Comprehensive error handling and retry logic
    - Resource monitoring and throttling
    - Progress tracking and intermediate checkpointing
    - Performance metrics and optimization
    """
    
    def __init__(self,
                 pipeline_manager: PipelineManager,
                 config: Optional[BatchConfig] = None):
        """
        Initialize batch processor
        
        Args:
            pipeline_manager: PipelineManager instance for orchestration
            config: Batch processing configuration
        """
        self.pipeline_manager = pipeline_manager
        self.config = config or BatchConfig()
        
        # Resource monitoring
        self.resource_monitor = ResourceMonitor()
        
        # State management
        self.batches: Dict[str, Batch] = {}
        self.active_batches: Dict[str, Batch] = {}
        self.completed_batches: Dict[str, Batch] = {}
        self.failed_batches: Dict[str, Batch] = {}
        
        # Metrics and statistics
        self.metrics = BatchMetrics()
        
        # Thread pool for batch processing
        self.executor = None
        self.batch_futures: List[Future] = []
        
        # Progress tracking
        self.progress_file = app_config.BASE_DIR / "batch_progress.json"
        self.results_file = app_config.BASE_DIR / "batch_results.json"
        
        # Synchronization
        self.processing_lock = threading.Lock()
        self.shutdown_event = threading.Event()
        
        logger.info("Batch Processor initialized")
        logger.info(f"Batch size: {self.config.batch_size}")
        logger.info(f"Max concurrent batches: {self.config.max_concurrent_batches}")
        logger.info(f"Strategy: {self.config.strategy.value}")
        logger.info(f"Resource mode: {self.config.resource_mode.value}")
    
    def create_batches_from_papers(self, 
                                  papers: List[Dict[str, Any]], 
                                  batch_size: Optional[int] = None) -> List[Batch]:
        """
        Create batches from a list of papers
        
        Args:
            papers: List of paper data dictionaries
            batch_size: Override default batch size
            
        Returns:
            List of created batches
        """
        batch_size = batch_size or self.config.batch_size
        batches = []
        
        for i in range(0, len(papers), batch_size):
            batch_papers = papers[i:i + batch_size]
            batch_id = f"batch_{int(time.time())}_{i // batch_size}"
            
            batch = Batch(
                batch_id=batch_id,
                papers=batch_papers
            )
            
            batches.append(batch)
            self.batches[batch_id] = batch
        
        logger.info(f"Created {len(batches)} batches from {len(papers)} papers")
        return batches
    
    def process_batches(self, 
                       batches: List[Batch],
                       progress_callback: Optional[Callable] = None) -> BatchMetrics:
        """
        Process batches using configured strategy
        
        Args:
            batches: List of batches to process
            progress_callback: Optional progress callback function
            
        Returns:
            Processing metrics
        """
        logger.info(f"Starting batch processing: {len(batches)} batches")
        
        # Initialize metrics
        self.metrics = BatchMetrics(
            total_batches=len(batches),
            start_time=datetime.now()
        )
        
        # Start resource monitoring
        self.resource_monitor.start_monitoring()
        
        try:
            # Process batches based on strategy
            if self.config.strategy == BatchStrategy.SEQUENTIAL:
                self._process_batches_sequential(batches, progress_callback)
            elif self.config.strategy == BatchStrategy.PARALLEL_THREAD:
                self._process_batches_parallel_thread(batches, progress_callback)
            elif self.config.strategy == BatchStrategy.PARALLEL_PROCESS:
                self._process_batches_parallel_process(batches, progress_callback)
            elif self.config.strategy == BatchStrategy.ADAPTIVE:
                self._process_batches_adaptive(batches, progress_callback)
            elif self.config.strategy == BatchStrategy.PRIORITY_QUEUE:
                self._process_batches_priority_queue(batches, progress_callback)
            else:
                raise ValueError(f"Unknown batch strategy: {self.config.strategy}")
            
            # Finalize metrics
            self.metrics.end_time = datetime.now()
            if self.metrics.start_time:
                self.metrics.total_processing_time = (
                    self.metrics.end_time - self.metrics.start_time
                ).total_seconds()
                
                if self.metrics.total_processing_time > 0:
                    self.metrics.throughput_papers_per_minute = (
                        self.metrics.papers_processed / (self.metrics.total_processing_time / 60)
                    )
            
            if self.metrics.completed_batches > 0:
                self.metrics.average_batch_time = (
                    self.metrics.total_processing_time / self.metrics.completed_batches
                )
            
            # Save results
            self._save_results()
            
            logger.info(f"Batch processing completed: {self.metrics.completed_batches} successful, "
                       f"{self.metrics.failed_batches} failed")
            
        except Exception as e:
            logger.error(f"Batch processing error: {e}")
            raise
        
        finally:
            # Stop resource monitoring
            self.resource_monitor.stop_monitoring()
            
            # Clean up executor
            if self.executor:
                self.executor.shutdown(wait=True)
        
        return self.metrics
    
    def _process_batches_sequential(self, 
                                   batches: List[Batch], 
                                   progress_callback: Optional[Callable] = None):
        """Process batches sequentially"""
        logger.info("Processing batches sequentially")
        
        for i, batch in enumerate(batches):
            if self.shutdown_event.is_set():
                logger.info("Shutdown requested, stopping batch processing")
                break
            
            # Check for resource throttling
            if self.resource_monitor.should_throttle():
                logger.warning("High resource usage, throttling...")
                time.sleep(5.0)
            
            # Process batch
            self._process_single_batch(batch)
            
            # Update progress
            if progress_callback:
                progress_callback({
                    'current_batch': i + 1,
                    'total_batches': len(batches),
                    'completed': self.metrics.completed_batches,
                    'failed': self.metrics.failed_batches,
                    'papers_processed': self.metrics.papers_processed
                })
            
            # Save intermediate progress
            if self.config.save_intermediate_results:
                self._save_progress()
    
    def _process_batches_parallel_thread(self, 
                                        batches: List[Batch], 
                                        progress_callback: Optional[Callable] = None):
        """Process batches in parallel using threads"""
        logger.info("Processing batches with parallel threads")
        
        max_workers = min(
            self.config.max_concurrent_batches,
            self.resource_monitor.get_optimal_workers(self.config.resource_mode)
        )
        
        self.executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="batch_processor"
        )
        
        # Submit all batches
        future_to_batch = {}
        for batch in batches:
            if self.shutdown_event.is_set():
                break
                
            future = self.executor.submit(self._process_single_batch, batch)
            future_to_batch[future] = batch
            self.batch_futures.append(future)
        
        # Wait for completion with timeout
        completed_count = 0
        for future in as_completed(future_to_batch, timeout=300):  # 5 min timeout
            if self.shutdown_event.is_set():
                break
                
            batch = future_to_batch[future]
            
            try:
                future.result(timeout=60)  # 60 second timeout per batch
            except TimeoutError:
                logger.error(f"Batch {batch.batch_id} timed out after 60 seconds")
                batch.status = TaskStatus.FAILED
                batch.error_message = "Processing timeout"
                self.failed_batches[batch.batch_id] = batch
                self.metrics.failed_batches += 1
                future.cancel()  # Try to cancel the future
                continue
            except Exception as e:
                logger.error(f"Batch {batch.batch_id} failed: {e}")
                batch.status = TaskStatus.FAILED
                batch.error_message = str(e)
                self.failed_batches[batch.batch_id] = batch
                self.metrics.failed_batches += 1
            
            completed_count += 1
            
            # Update progress
            if progress_callback:
                progress_callback({
                    'current_batch': completed_count,
                    'total_batches': len(batches),
                    'completed': self.metrics.completed_batches,
                    'failed': self.metrics.failed_batches,
                    'papers_processed': self.metrics.papers_processed
                })
            
            # Save intermediate progress
            if self.config.save_intermediate_results and completed_count % 5 == 0:
                self._save_progress()
    
    def _process_batches_parallel_process(self, 
                                         batches: List[Batch], 
                                         progress_callback: Optional[Callable] = None):
        """Process batches in parallel using processes"""
        logger.info("Processing batches with parallel processes")
        
        max_workers = min(
            self.config.max_concurrent_batches,
            self.resource_monitor.get_optimal_workers(self.config.resource_mode)
        )
        
        # Note: Process-based parallelism requires careful consideration of shared state
        # For now, fall back to thread-based processing with a warning
        logger.warning("Process-based parallelism not fully implemented, using threads")
        self._process_batches_parallel_thread(batches, progress_callback)
    
    def _process_batches_adaptive(self, 
                                 batches: List[Batch], 
                                 progress_callback: Optional[Callable] = None):
        """Process batches with adaptive strategy based on system resources"""
        logger.info("Processing batches with adaptive strategy")
        
        # Monitor system resources and adapt strategy
        cpu_usage = self.resource_monitor.current_stats['cpu_percent']
        memory_usage = self.resource_monitor.current_stats['memory_percent']
        
        # Decide strategy based on resources
        if cpu_usage < 50 and memory_usage < 60:
            # System has capacity, use parallel processing
            logger.info("Low resource usage, using parallel threads")
            self._process_batches_parallel_thread(batches, progress_callback)
        elif cpu_usage < 70 and memory_usage < 75:
            # Medium resource usage, use sequential with optimized batch sizes
            logger.info("Medium resource usage, using sequential processing")
            self._process_batches_sequential(batches, progress_callback)
        else:
            # High resource usage, use conservative sequential processing
            logger.info("High resource usage, using conservative processing")
            # Reduce batch sizes for memory efficiency
            smaller_batches = []
            for batch in batches:
                if len(batch.papers) > 10:
                    # Split large batches
                    for i in range(0, len(batch.papers), 10):
                        sub_batch = Batch(
                            batch_id=f"{batch.batch_id}_sub_{i // 10}",
                            papers=batch.papers[i:i + 10],
                            priority=batch.priority
                        )
                        smaller_batches.append(sub_batch)
                else:
                    smaller_batches.append(batch)
            
            self._process_batches_sequential(smaller_batches, progress_callback)
    
    def _process_batches_priority_queue(self, 
                                       batches: List[Batch], 
                                       progress_callback: Optional[Callable] = None):
        """Process batches using priority queue scheduling"""
        logger.info("Processing batches with priority queue")
        
        # Sort batches by priority (higher priority first)
        sorted_batches = sorted(batches, key=lambda b: b.priority, reverse=True)
        
        # Process with thread-based parallelism but respect priority ordering
        self._process_batches_parallel_thread(sorted_batches, progress_callback)
    
    def _process_single_batch(self, batch: Batch) -> bool:
        """
        Process a single batch of papers
        
        Args:
            batch: Batch to process
            
        Returns:
            True if successful, False otherwise
        """
        batch_start_time = time.time()
        batch.started_at = datetime.now()
        batch.status = TaskStatus.IN_PROGRESS
        batch.attempts += 1
        
        with self.processing_lock:
            self.active_batches[batch.batch_id] = batch
        
        logger.info(f"Processing batch {batch.batch_id} with {len(batch.papers)} papers")
        
        try:
            # Add all papers in batch to pipeline
            task_ids = self.pipeline_manager.add_tasks_batch(
                papers=batch.papers,
                priority=batch.priority
            )
            
            # Wait for batch completion (simplified - in production, use proper monitoring)
            # For now, we'll process papers directly through the collector
            successful_papers = 0
            failed_papers = 0
            
            for paper_data in batch.papers:
                try:
                    # Convert to ArxivPaper object
                    from arxiv_client import ArxivPaper
                    paper = ArxivPaper(
                        arxiv_id=paper_data['arxiv_id'],
                        title=paper_data.get('title', ''),
                        abstract=paper_data.get('abstract', ''),
                        authors=paper_data.get('authors', []),
                        categories=paper_data.get('categories', []),
                        pdf_url=paper_data.get('pdf_url', ''),
                        abs_url=paper_data.get('abs_url', ''),
                        published_date=paper_data.get('published_date'),
                        updated_date=paper_data.get('updated_date', paper_data.get('published_date'))
                    )
                    
                    # Process through collector
                    success = self.pipeline_manager.collector.process_paper(paper)
                    
                    if success:
                        successful_papers += 1
                    else:
                        failed_papers += 1
                        
                    # Check for resource throttling
                    if self.resource_monitor.should_throttle():
                        logger.info("Throttling due to high resource usage")
                        time.sleep(2.0)
                        
                except Exception as e:
                    logger.error(f"Error processing paper {paper_data.get('arxiv_id', 'unknown')}: {e}")
                    failed_papers += 1
            
            # Update batch results
            batch.success_count = successful_papers
            batch.failure_count = failed_papers
            batch.processing_time = time.time() - batch_start_time
            batch.completed_at = datetime.now()
            
            # Determine overall batch success
            if successful_papers > 0:
                batch.status = TaskStatus.COMPLETED
                with self.processing_lock:
                    self.completed_batches[batch.batch_id] = batch
                    self.metrics.completed_batches += 1
                    self.metrics.papers_successful += successful_papers
                    self.metrics.papers_failed += failed_papers
                    self.metrics.papers_processed += len(batch.papers)
                
                logger.info(f"✅ Batch {batch.batch_id} completed: "
                          f"{successful_papers} successful, {failed_papers} failed")
                return True
            else:
                batch.status = TaskStatus.FAILED
                batch.error_message = "All papers in batch failed"
                
                # Retry logic
                if (self.config.retry_failed_batches and 
                    batch.attempts < self.config.max_batch_retries):
                    logger.info(f"Retrying batch {batch.batch_id} "
                              f"(attempt {batch.attempts + 1}/{self.config.max_batch_retries})")
                    time.sleep(5.0)  # Brief delay before retry
                    return self._process_single_batch(batch)
                else:
                    with self.processing_lock:
                        self.failed_batches[batch.batch_id] = batch
                        self.metrics.failed_batches += 1
                        self.metrics.papers_failed += len(batch.papers)
                        self.metrics.papers_processed += len(batch.papers)
                    
                    logger.error(f"❌ Batch {batch.batch_id} permanently failed")
                    return False
        
        except Exception as e:
            batch.error_message = str(e)
            batch.status = TaskStatus.FAILED
            batch.processing_time = time.time() - batch_start_time
            batch.completed_at = datetime.now()
            
            logger.error(f"Batch {batch.batch_id} processing error: {e}")
            
            with self.processing_lock:
                self.failed_batches[batch.batch_id] = batch
                self.metrics.failed_batches += 1
            
            return False
        
        finally:
            # Remove from active batches
            with self.processing_lock:
                if batch.batch_id in self.active_batches:
                    del self.active_batches[batch.batch_id]
    
    def _save_progress(self):
        """Save current processing progress"""
        try:
            progress_data = {
                'timestamp': datetime.now().isoformat(),
                'metrics': {
                    'total_batches': self.metrics.total_batches,
                    'completed_batches': self.metrics.completed_batches,
                    'failed_batches': self.metrics.failed_batches,
                    'papers_processed': self.metrics.papers_processed,
                    'papers_successful': self.metrics.papers_successful,
                    'papers_failed': self.metrics.papers_failed
                },
                'active_batches': [batch.batch_id for batch in self.active_batches.values()],
                'resource_stats': self.resource_monitor.current_stats
            }
            
            with open(self.progress_file, 'w') as f:
                json.dump(progress_data, f, indent=2)
                
        except Exception as e:
            logger.error(f"Failed to save progress: {e}")
    
    def _save_results(self):
        """Save final processing results"""
        try:
            results_data = {
                'timestamp': datetime.now().isoformat(),
                'config': {
                    'batch_size': self.config.batch_size,
                    'max_concurrent_batches': self.config.max_concurrent_batches,
                    'strategy': self.config.strategy.value,
                    'resource_mode': self.config.resource_mode.value
                },
                'metrics': {
                    'total_batches': self.metrics.total_batches,
                    'completed_batches': self.metrics.completed_batches,
                    'failed_batches': self.metrics.failed_batches,
                    'papers_processed': self.metrics.papers_processed,
                    'papers_successful': self.metrics.papers_successful,
                    'papers_failed': self.metrics.papers_failed,
                    'total_processing_time': self.metrics.total_processing_time,
                    'average_batch_time': self.metrics.average_batch_time,
                    'throughput_papers_per_minute': self.metrics.throughput_papers_per_minute,
                    'start_time': self.metrics.start_time.isoformat() if self.metrics.start_time else None,
                    'end_time': self.metrics.end_time.isoformat() if self.metrics.end_time else None
                },
                'successful_batches': [batch.batch_id for batch in self.completed_batches.values()],
                'failed_batches': [
                    {
                        'batch_id': batch.batch_id,
                        'error': batch.error_message,
                        'attempts': batch.attempts
                    }
                    for batch in self.failed_batches.values()
                ]
            }
            
            with open(self.results_file, 'w') as f:
                json.dump(results_data, f, indent=2)
            
            logger.info(f"Processing results saved to {self.results_file}")
                
        except Exception as e:
            logger.error(f"Failed to save results: {e}")
    
    def get_status(self) -> Dict[str, Any]:
        """Get current processing status"""
        return {
            'metrics': {
                'total_batches': self.metrics.total_batches,
                'completed_batches': self.metrics.completed_batches,
                'failed_batches': self.metrics.failed_batches,
                'papers_processed': self.metrics.papers_processed,
                'papers_successful': self.metrics.papers_successful,
                'papers_failed': self.metrics.papers_failed,
                'throughput_papers_per_minute': self.metrics.throughput_papers_per_minute
            },
            'active_batches': len(self.active_batches),
            'resource_stats': self.resource_monitor.current_stats,
            'config': {
                'batch_size': self.config.batch_size,
                'strategy': self.config.strategy.value,
                'resource_mode': self.config.resource_mode.value
            }
        }
    
    def stop_processing(self):
        """Stop batch processing gracefully"""
        logger.info("Stopping batch processing...")
        self.shutdown_event.set()
        
        # Wait for active batches to complete
        if self.executor:
            self.executor.shutdown(wait=True)
        
        logger.info("Batch processing stopped")
    
    def cleanup(self):
        """Clean up resources"""
        try:
            self.stop_processing()
            self.resource_monitor.stop_monitoring()
            logger.info("Batch processor cleaned up")
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")


if __name__ == "__main__":
    # Example usage and testing
    import config as app_config
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("Batch Processor Test")
    print("This module provides batch processing capabilities for ArXiv Collector")
    print("Run from main.py to see full integration")