#!/usr/bin/env python3
"""
Pipeline Manager for ArXiv Collector
Orchestrates the complete data processing pipeline with error recovery, checkpointing,
and resource management for production-ready operation.

Phase 10: Production pipeline orchestration with advanced features
"""

import logging
import json
import time
import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Any, Optional, Union, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed, Future
from dataclasses import dataclass, asdict
from enum import Enum
import threading
import queue
import signal
import traceback

import config

# Set up logging
logger = logging.getLogger(__name__)

class PipelineStatus(Enum):
    """Pipeline execution status"""
    IDLE = "idle"
    INITIALIZING = "initializing"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"
    COMPLETED = "completed"

class TaskStatus(Enum):
    """Individual task status"""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    RETRYING = "retrying"
    SKIPPED = "skipped"

@dataclass
class ProcessingTask:
    """Individual processing task"""
    task_id: str
    arxiv_id: str
    paper_data: Dict[str, Any]
    priority: int = 0
    attempts: int = 0
    max_attempts: int = 3
    status: TaskStatus = TaskStatus.PENDING
    created_at: datetime = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None
    processing_time: Optional[float] = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now()

@dataclass
class PipelineState:
    """Current pipeline state"""
    status: PipelineStatus = PipelineStatus.IDLE
    total_tasks: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0
    in_progress_tasks: int = 0
    start_time: Optional[datetime] = None
    last_checkpoint: Optional[datetime] = None
    estimated_completion: Optional[datetime] = None
    current_throughput: float = 0.0  # tasks per minute
    error_rate: float = 0.0
    last_error: Optional[str] = None

class PipelineManager:
    """
    Production-ready pipeline orchestration system
    
    Features:
    - Concurrent task processing with thread pool
    - Automatic error recovery and retry logic
    - Progress checkpointing and state persistence
    - Resource allocation and throttling
    - Performance monitoring and metrics
    - Graceful shutdown handling
    - Priority-based task scheduling
    """
    
    def __init__(self,
                 collector,  # ArxivCollector instance
                 max_workers: int = 8,
                 checkpoint_interval: int = 50,
                 enable_recovery: bool = True,
                 retry_delay: float = 5.0,
                 max_queue_size: int = 1000):
        """
        Initialize pipeline manager
        
        Args:
            collector: ArxivCollector instance
            max_workers: Maximum number of concurrent workers
            checkpoint_interval: Save state every N completed tasks
            enable_recovery: Enable automatic error recovery
            retry_delay: Delay between retry attempts (seconds)
            max_queue_size: Maximum task queue size
        """
        self.collector = collector
        self.max_workers = max_workers
        self.checkpoint_interval = checkpoint_interval
        self.enable_recovery = enable_recovery
        self.retry_delay = retry_delay
        self.max_queue_size = max_queue_size
        
        # State management
        self.state = PipelineState()
        self.task_queue = queue.PriorityQueue(maxsize=max_queue_size)
        self.active_tasks: Dict[str, ProcessingTask] = {}
        self.completed_tasks: Dict[str, ProcessingTask] = {}
        self.failed_tasks: Dict[str, ProcessingTask] = {}
        
        # Threading and synchronization
        self.executor = None
        self.worker_futures: List[Future] = []
        self.shutdown_event = threading.Event()
        self.state_lock = threading.Lock()
        
        # Persistence
        self.state_file = config.BASE_DIR / "pipeline_state.json"
        self.checkpoint_file = config.BASE_DIR / "pipeline_checkpoint.json"
        
        # Metrics and monitoring
        self.metrics = {
            'tasks_processed': 0,
            'total_processing_time': 0.0,
            'average_processing_time': 0.0,
            'successful_rate': 0.0,
            'error_rate': 0.0,
            'throughput_per_minute': 0.0,
            'peak_memory_usage': 0.0,
            'start_time': None
        }
        
        # Progress tracking
        self.progress_callbacks: List[Callable] = []
        
        # Signal handling for graceful shutdown
        self._setup_signal_handlers()
        
        logger.info(f"Pipeline Manager initialized")
        logger.info(f"Max workers: {max_workers}")
        logger.info(f"Checkpoint interval: {checkpoint_interval}")
        logger.info(f"Recovery enabled: {enable_recovery}")
    
    def _setup_signal_handlers(self):
        """Setup signal handlers for graceful shutdown"""
        def signal_handler(signum, frame):
            logger.info(f"Received signal {signum}, initiating graceful shutdown...")
            self.stop_pipeline()
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
    
    def add_task(self, 
                 arxiv_id: str, 
                 paper_data: Dict[str, Any], 
                 priority: int = 0) -> str:
        """
        Add a processing task to the queue
        
        Args:
            arxiv_id: ArXiv paper ID
            paper_data: Paper metadata and content
            priority: Task priority (higher = more urgent)
            
        Returns:
            Task ID
        """
        task_id = f"task_{arxiv_id}_{int(time.time())}"
        
        task = ProcessingTask(
            task_id=task_id,
            arxiv_id=arxiv_id,
            paper_data=paper_data,
            priority=priority
        )
        
        try:
            # Priority queue uses negative priority for max-heap behavior
            self.task_queue.put((-priority, time.time(), task), block=False)
            
            with self.state_lock:
                self.state.total_tasks += 1
            
            logger.debug(f"Added task {task_id} with priority {priority}")
            return task_id
            
        except queue.Full:
            logger.error(f"Task queue full, cannot add task {task_id}")
            raise RuntimeError("Pipeline queue is full")
    
    def add_tasks_batch(self, 
                       papers: List[Dict[str, Any]], 
                       priority: int = 0) -> List[str]:
        """
        Add multiple tasks in batch
        
        Args:
            papers: List of paper data dictionaries
            priority: Task priority for all tasks
            
        Returns:
            List of task IDs
        """
        task_ids = []
        
        for paper_data in papers:
            arxiv_id = paper_data.get('arxiv_id')
            if not arxiv_id:
                logger.warning("Paper data missing arxiv_id, skipping")
                continue
                
            try:
                task_id = self.add_task(arxiv_id, paper_data, priority)
                task_ids.append(task_id)
            except RuntimeError as e:
                logger.error(f"Failed to add task for {arxiv_id}: {e}")
                break
        
        logger.info(f"Added {len(task_ids)} tasks to pipeline")
        return task_ids
    
    def start_pipeline(self, recover_from_checkpoint: bool = True) -> bool:
        """
        Start the pipeline processing
        
        Args:
            recover_from_checkpoint: Attempt to recover from previous checkpoint
            
        Returns:
            True if started successfully
        """
        try:
            with self.state_lock:
                if self.state.status != PipelineStatus.IDLE:
                    logger.warning(f"Pipeline already running (status: {self.state.status})")
                    return False
                
                self.state.status = PipelineStatus.INITIALIZING
                self.state.start_time = datetime.now()
                self.metrics['start_time'] = self.state.start_time.isoformat()
            
            # Recover from checkpoint if requested
            if recover_from_checkpoint and self.enable_recovery:
                self._recover_from_checkpoint()
            
            # Initialize thread pool
            self.executor = ThreadPoolExecutor(
                max_workers=self.max_workers,
                thread_name_prefix="pipeline_worker"
            )
            
            # Start worker threads
            for i in range(self.max_workers):
                future = self.executor.submit(self._worker_loop, f"worker_{i}")
                self.worker_futures.append(future)
            
            with self.state_lock:
                self.state.status = PipelineStatus.RUNNING
            
            logger.info(f"✅ Pipeline started with {self.max_workers} workers")
            return True
            
        except Exception as e:
            logger.error(f"Failed to start pipeline: {e}")
            with self.state_lock:
                self.state.status = PipelineStatus.ERROR
                self.state.last_error = str(e)
            return False
    
    def stop_pipeline(self, timeout: float = 30.0) -> bool:
        """
        Stop the pipeline gracefully
        
        Args:
            timeout: Maximum time to wait for shutdown
            
        Returns:
            True if stopped successfully
        """
        try:
            logger.info("Stopping pipeline...")
            
            with self.state_lock:
                if self.state.status in [PipelineStatus.STOPPED, PipelineStatus.STOPPING]:
                    return True
                self.state.status = PipelineStatus.STOPPING
            
            # Signal shutdown to workers
            self.shutdown_event.set()
            
            # Wait for workers to complete
            if self.executor:
                logger.info("Waiting for workers to complete...")
                self.executor.shutdown(wait=True)
            
            # Save final checkpoint
            self._save_checkpoint()
            self._save_state()
            
            with self.state_lock:
                self.state.status = PipelineStatus.STOPPED
            
            logger.info("✅ Pipeline stopped gracefully")
            return True
            
        except Exception as e:
            logger.error(f"Error stopping pipeline: {e}")
            return False
    
    def _worker_loop(self, worker_id: str):
        """Main worker loop for processing tasks"""
        logger.info(f"Worker {worker_id} started")
        
        while not self.shutdown_event.is_set():
            try:
                # Get next task from queue (with timeout)
                try:
                    _, _, task = self.task_queue.get(timeout=1.0)
                except queue.Empty:
                    continue
                
                # Process the task
                self._process_task(task, worker_id)
                
                # Mark task as done in queue
                self.task_queue.task_done()
                
                # Check if we need to save checkpoint
                with self.state_lock:
                    if (self.state.completed_tasks + self.state.failed_tasks) % self.checkpoint_interval == 0:
                        self._save_checkpoint()
                
                # Brief pause to prevent CPU overload
                time.sleep(0.1)
                
            except Exception as e:
                logger.error(f"Worker {worker_id} error: {e}")
                logger.error(traceback.format_exc())
                time.sleep(1.0)  # Longer pause on error
        
        logger.info(f"Worker {worker_id} stopped")
    
    def _process_task(self, task: ProcessingTask, worker_id: str):
        """Process a single task"""
        task_start_time = time.time()
        
        try:
            # Update task status
            task.status = TaskStatus.IN_PROGRESS
            task.started_at = datetime.now()
            task.attempts += 1
            
            with self.state_lock:
                self.active_tasks[task.task_id] = task
                self.state.in_progress_tasks += 1
            
            logger.debug(f"Worker {worker_id} processing {task.arxiv_id} (attempt {task.attempts})")
            
            # Convert paper data to ArxivPaper object (simplified)
            from arxiv_client import ArxivPaper
            paper = ArxivPaper(
                arxiv_id=task.paper_data['arxiv_id'],
                title=task.paper_data.get('title', ''),
                abstract=task.paper_data.get('abstract', ''),
                authors=task.paper_data.get('authors', []),
                categories=task.paper_data.get('categories', []),
                pdf_url=task.paper_data.get('pdf_url', ''),
                abs_url=task.paper_data.get('abs_url', ''),
                published_date=task.paper_data.get('published_date'),
                updated_date=task.paper_data.get('updated_date', task.paper_data.get('published_date'))
            )
            
            # Process the paper using the collector
            success = self.collector.process_paper(paper)
            
            # Update task completion
            task.processing_time = time.time() - task_start_time
            task.completed_at = datetime.now()
            
            if success:
                task.status = TaskStatus.COMPLETED
                with self.state_lock:
                    self.completed_tasks[task.task_id] = task
                    self.state.completed_tasks += 1
                    
                logger.debug(f"✅ Task {task.arxiv_id} completed in {task.processing_time:.1f}s")
            else:
                task.status = TaskStatus.FAILED
                task.error_message = "Paper processing failed"
                self._handle_task_failure(task)
                
        except Exception as e:
            # Handle task error
            task.error_message = str(e)
            task.processing_time = time.time() - task_start_time
            task.completed_at = datetime.now()
            
            logger.error(f"Task {task.arxiv_id} failed: {e}")
            self._handle_task_failure(task)
        
        finally:
            # Clean up task from active tasks
            with self.state_lock:
                if task.task_id in self.active_tasks:
                    del self.active_tasks[task.task_id]
                self.state.in_progress_tasks -= 1
            
            # Update metrics
            self._update_metrics()
            
            # Notify progress callbacks
            self._notify_progress()
    
    def _handle_task_failure(self, task: ProcessingTask):
        """Handle failed task with retry logic"""
        if self.enable_recovery and task.attempts < task.max_attempts:
            # Retry the task
            task.status = TaskStatus.RETRYING
            logger.info(f"Retrying task {task.arxiv_id} (attempt {task.attempts + 1}/{task.max_attempts})")
            
            # Add delay before retry
            time.sleep(self.retry_delay)
            
            # Re-queue the task with lower priority
            try:
                self.task_queue.put((-1, time.time() + self.retry_delay, task), block=False)
            except queue.Full:
                logger.warning(f"Queue full, cannot retry task {task.task_id}")
                task.status = TaskStatus.FAILED
                self._finalize_failed_task(task)
        else:
            # Max attempts reached or recovery disabled
            task.status = TaskStatus.FAILED
            self._finalize_failed_task(task)
    
    def _finalize_failed_task(self, task: ProcessingTask):
        """Finalize a permanently failed task"""
        with self.state_lock:
            self.failed_tasks[task.task_id] = task
            self.state.failed_tasks += 1
            self.state.last_error = task.error_message
        
        logger.error(f"❌ Task {task.arxiv_id} permanently failed: {task.error_message}")
    
    def _update_metrics(self):
        """Update performance metrics"""
        with self.state_lock:
            total_completed = self.state.completed_tasks + self.state.failed_tasks
            
            if total_completed > 0:
                self.state.error_rate = self.state.failed_tasks / total_completed
                
                # Calculate throughput
                if self.state.start_time:
                    elapsed_minutes = (datetime.now() - self.state.start_time).total_seconds() / 60.0
                    if elapsed_minutes > 0:
                        self.state.current_throughput = total_completed / elapsed_minutes
                
                # Update detailed metrics
                self.metrics['tasks_processed'] = total_completed
                self.metrics['successful_rate'] = self.state.completed_tasks / total_completed
                self.metrics['error_rate'] = self.state.error_rate
                self.metrics['throughput_per_minute'] = self.state.current_throughput
                
                # Estimate completion time
                if self.state.total_tasks > total_completed and self.state.current_throughput > 0:
                    remaining_tasks = self.state.total_tasks - total_completed
                    remaining_minutes = remaining_tasks / self.state.current_throughput
                    self.state.estimated_completion = datetime.now() + timedelta(minutes=remaining_minutes)
    
    def _notify_progress(self):
        """Notify registered progress callbacks"""
        try:
            progress_data = {
                'status': self.state.status.value,
                'completed': self.state.completed_tasks,
                'failed': self.state.failed_tasks,
                'total': self.state.total_tasks,
                'throughput': self.state.current_throughput,
                'error_rate': self.state.error_rate
            }
            
            for callback in self.progress_callbacks:
                try:
                    callback(progress_data)
                except Exception as e:
                    logger.warning(f"Progress callback error: {e}")
                    
        except Exception as e:
            logger.error(f"Error notifying progress: {e}")
    
    def _save_checkpoint(self):
        """Save current pipeline state to checkpoint file"""
        try:
            checkpoint_data = {
                'timestamp': datetime.now().isoformat(),
                'state': asdict(self.state),
                'completed_tasks': [asdict(task) for task in self.completed_tasks.values()],
                'failed_tasks': [asdict(task) for task in self.failed_tasks.values()],
                'metrics': self.metrics
            }
            
            with open(self.checkpoint_file, 'w') as f:
                json.dump(checkpoint_data, f, indent=2, default=str)
            
            with self.state_lock:
                self.state.last_checkpoint = datetime.now()
            
            logger.debug("Pipeline checkpoint saved")
            
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}")
    
    def _save_state(self):
        """Save current pipeline state"""
        try:
            state_data = {
                'timestamp': datetime.now().isoformat(),
                'state': asdict(self.state),
                'metrics': self.metrics
            }
            
            with open(self.state_file, 'w') as f:
                json.dump(state_data, f, indent=2, default=str)
            
            logger.debug("Pipeline state saved")
            
        except Exception as e:
            logger.error(f"Failed to save state: {e}")
    
    def _recover_from_checkpoint(self):
        """Recover pipeline state from checkpoint"""
        try:
            if not self.checkpoint_file.exists():
                logger.info("No checkpoint file found, starting fresh")
                return
            
            with open(self.checkpoint_file, 'r') as f:
                checkpoint_data = json.load(f)
            
            # Restore completed and failed tasks
            for task_data in checkpoint_data.get('completed_tasks', []):
                task = ProcessingTask(**task_data)
                self.completed_tasks[task.task_id] = task
            
            for task_data in checkpoint_data.get('failed_tasks', []):
                task = ProcessingTask(**task_data)
                self.failed_tasks[task.task_id] = task
            
            # Restore state counters
            self.state.completed_tasks = len(self.completed_tasks)
            self.state.failed_tasks = len(self.failed_tasks)
            
            # Restore metrics
            self.metrics.update(checkpoint_data.get('metrics', {}))
            
            logger.info(f"Recovered from checkpoint: {self.state.completed_tasks} completed, "
                       f"{self.state.failed_tasks} failed")
            
        except Exception as e:
            logger.error(f"Failed to recover from checkpoint: {e}")
    
    def get_status(self) -> Dict[str, Any]:
        """Get current pipeline status"""
        with self.state_lock:
            return {
                'status': self.state.status.value,
                'total_tasks': self.state.total_tasks,
                'completed_tasks': self.state.completed_tasks,
                'failed_tasks': self.state.failed_tasks,
                'in_progress_tasks': self.state.in_progress_tasks,
                'queue_size': self.task_queue.qsize(),
                'throughput_per_minute': self.state.current_throughput,
                'error_rate': self.state.error_rate,
                'estimated_completion': self.state.estimated_completion.isoformat() if self.state.estimated_completion else None,
                'last_checkpoint': self.state.last_checkpoint.isoformat() if self.state.last_checkpoint else None,
                'metrics': self.metrics.copy()
            }
    
    def register_progress_callback(self, callback: Callable[[Dict[str, Any]], None]):
        """Register a progress update callback"""
        self.progress_callbacks.append(callback)
    
    def wait_for_completion(self, timeout: Optional[float] = None) -> bool:
        """
        Wait for pipeline to complete all tasks
        
        Args:
            timeout: Maximum time to wait (seconds)
            
        Returns:
            True if completed, False if timeout
        """
        start_time = time.time()
        
        while True:
            with self.state_lock:
                if self.state.status == PipelineStatus.COMPLETED:
                    return True
                elif self.state.status in [PipelineStatus.ERROR, PipelineStatus.STOPPED]:
                    return False
                
                # Check if all tasks are done
                if (self.state.completed_tasks + self.state.failed_tasks >= self.state.total_tasks 
                    and self.task_queue.empty() and self.state.in_progress_tasks == 0):
                    self.state.status = PipelineStatus.COMPLETED
                    return True
            
            # Check timeout
            if timeout and (time.time() - start_time) > timeout:
                return False
            
            time.sleep(1.0)
    
    def cleanup(self):
        """Clean up resources"""
        try:
            self.stop_pipeline()
            
            if self.executor:
                self.executor.shutdown(wait=True)
            
            logger.info("Pipeline manager cleaned up")
            
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")


if __name__ == "__main__":
    # Example usage and testing
    import config
    
    # Set up basic logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("Pipeline Manager Test")
    print("This module provides pipeline orchestration for ArXiv Collector")
    print("Run from main.py to see full integration")