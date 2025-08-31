#!/usr/bin/env python3
"""
Scheduler for ArXiv Collector Incremental Updates
Provides cron-like scheduling capabilities with advanced features for managing
automated updates, resource scheduling, and conflict resolution.

Features:
- Cron-like scheduling with flexible time windows
- Resource-aware scheduling (memory, CPU, disk usage)
- Conflict detection and resolution
- Update frequency configuration (daily, weekly, monthly)
- Priority-based task management
- Comprehensive logging and monitoring
- Integration with system monitoring
"""

import logging
import json
import sqlite3
import threading
import time
import signal
import os
import psutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Any, Optional, Callable, Union, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
import croniter
import schedule
from concurrent.futures import ThreadPoolExecutor, Future
import uuid

import config
from incremental_updater import IncrementalUpdater, UpdateMetrics

# Set up logging
logger = logging.getLogger(__name__)

class TaskStatus(Enum):
    """Task execution status"""
    SCHEDULED = "scheduled"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"

class TaskPriority(Enum):
    """Task priority levels"""
    LOW = 1
    NORMAL = 2
    HIGH = 3
    CRITICAL = 4

@dataclass
class ScheduledTask:
    """Represents a scheduled update task"""
    id: str
    name: str
    schedule_expression: str  # Cron expression
    categories: Optional[List[str]] = None
    max_papers: Optional[int] = None
    priority: TaskPriority = TaskPriority.NORMAL
    enabled: bool = True
    next_run: Optional[datetime] = None
    last_run: Optional[datetime] = None
    last_status: Optional[TaskStatus] = None
    retry_count: int = 0
    max_retries: int = 3
    timeout_minutes: int = 120
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            'id': self.id,
            'name': self.name,
            'schedule_expression': self.schedule_expression,
            'categories': self.categories,
            'max_papers': self.max_papers,
            'priority': self.priority.name,
            'enabled': self.enabled,
            'next_run': self.next_run.isoformat() if self.next_run else None,
            'last_run': self.last_run.isoformat() if self.last_run else None,
            'last_status': self.last_status.name if self.last_status else None,
            'retry_count': self.retry_count,
            'max_retries': self.max_retries,
            'timeout_minutes': self.timeout_minutes,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }

@dataclass
class ResourceLimits:
    """System resource limits for scheduling"""
    max_cpu_percent: float = 80.0
    max_memory_percent: float = 85.0
    max_disk_usage_percent: float = 90.0
    min_free_disk_gb: float = 5.0
    max_concurrent_tasks: int = 2
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

@dataclass
class SchedulerConfig:
    """Scheduler configuration"""
    check_interval_seconds: int = 60
    resource_limits: ResourceLimits = None
    cleanup_days: int = 30
    enable_resource_monitoring: bool = True
    enable_conflict_resolution: bool = True
    default_timeout_minutes: int = 120
    
    def __post_init__(self):
        if self.resource_limits is None:
            self.resource_limits = ResourceLimits()
    
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data['resource_limits'] = self.resource_limits.to_dict()
        return data

class UpdateScheduler:
    """Advanced scheduler for incremental updates with resource management"""
    
    def __init__(self, 
                 updater: IncrementalUpdater = None,
                 scheduler_db_path: str = None,
                 config: SchedulerConfig = None):
        """Initialize the update scheduler
        
        Args:
            updater: IncrementalUpdater instance
            scheduler_db_path: Path to SQLite database for scheduler data
            config: Scheduler configuration
        """
        self.updater = updater or IncrementalUpdater()
        self.config = config or SchedulerConfig()
        
        # Initialize scheduler database
        self.scheduler_db_path = Path(scheduler_db_path or (config.BASE_DIR / "data" / "scheduler.db"))
        self.scheduler_db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_scheduler_db()
        
        # Runtime state
        self.is_running = False
        self.scheduler_thread: Optional[threading.Thread] = None
        self.task_futures: Dict[str, Future] = {}
        self.executor = ThreadPoolExecutor(max_workers=self.config.resource_limits.max_concurrent_tasks)
        self.shutdown_event = threading.Event()
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        logger.info(f"UpdateScheduler initialized with database: {self.scheduler_db_path}")
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully"""
        logger.info(f"Received signal {signum}, shutting down scheduler...")
        self.stop()
    
    def _initialize_scheduler_db(self):
        """Initialize SQLite database for scheduler data"""
        with sqlite3.connect(self.scheduler_db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS scheduled_tasks (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    schedule_expression TEXT NOT NULL,
                    categories TEXT,
                    max_papers INTEGER,
                    priority TEXT DEFAULT 'NORMAL',
                    enabled INTEGER DEFAULT 1,
                    next_run TEXT,
                    last_run TEXT,
                    last_status TEXT,
                    retry_count INTEGER DEFAULT 0,
                    max_retries INTEGER DEFAULT 3,
                    timeout_minutes INTEGER DEFAULT 120,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS task_executions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    start_time TEXT NOT NULL,
                    end_time TEXT,
                    status TEXT NOT NULL,
                    metrics TEXT,
                    error_message TEXT,
                    resource_usage TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (task_id) REFERENCES scheduled_tasks (id)
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS scheduler_config (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Create indexes
            conn.execute("CREATE INDEX IF NOT EXISTS idx_scheduled_tasks_next_run ON scheduled_tasks(next_run)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_task_executions_task_id ON task_executions(task_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_task_executions_start_time ON task_executions(start_time)")
            
            conn.commit()
        
        logger.info("Scheduler database initialized")
    
    def add_task(self, 
                 name: str,
                 schedule_expression: str,
                 categories: List[str] = None,
                 max_papers: int = None,
                 priority: TaskPriority = TaskPriority.NORMAL,
                 timeout_minutes: int = None,
                 max_retries: int = 3) -> str:
        """Add a new scheduled task
        
        Args:
            name: Human-readable task name
            schedule_expression: Cron expression for scheduling
            categories: ArXiv categories to update
            max_papers: Maximum papers per update
            priority: Task priority level
            timeout_minutes: Task timeout in minutes
            max_retries: Maximum retry attempts
            
        Returns:
            Task ID
        """
        task_id = str(uuid.uuid4())
        now = datetime.now()
        
        # Validate cron expression
        try:
            cron = croniter.croniter(schedule_expression, now)
            next_run = cron.get_next(datetime)
        except Exception as e:
            raise ValueError(f"Invalid cron expression: {schedule_expression}: {e}")
        
        task = ScheduledTask(
            id=task_id,
            name=name,
            schedule_expression=schedule_expression,
            categories=categories,
            max_papers=max_papers,
            priority=priority,
            next_run=next_run,
            timeout_minutes=timeout_minutes or self.config.default_timeout_minutes,
            max_retries=max_retries,
            created_at=now,
            updated_at=now
        )
        
        # Save to database
        with sqlite3.connect(self.scheduler_db_path) as conn:
            conn.execute("""
                INSERT INTO scheduled_tasks 
                (id, name, schedule_expression, categories, max_papers, priority, next_run, 
                 timeout_minutes, max_retries, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                task.id, task.name, task.schedule_expression,
                json.dumps(task.categories) if task.categories else None,
                task.max_papers, task.priority.name, task.next_run.isoformat(),
                task.timeout_minutes, task.max_retries,
                task.created_at.isoformat(), task.updated_at.isoformat()
            ))
            conn.commit()
        
        logger.info(f"Added scheduled task '{name}' (ID: {task_id}) - next run: {next_run}")
        return task_id
    
    def remove_task(self, task_id: str) -> bool:
        """Remove a scheduled task
        
        Args:
            task_id: Task ID to remove
            
        Returns:
            True if task was removed, False if not found
        """
        try:
            with sqlite3.connect(self.scheduler_db_path) as conn:
                cursor = conn.execute("DELETE FROM scheduled_tasks WHERE id = ?", (task_id,))
                removed = cursor.rowcount > 0
                conn.commit()
                
                if removed:
                    logger.info(f"Removed scheduled task {task_id}")
                    
                    # Cancel running task if exists
                    if task_id in self.task_futures:
                        self.task_futures[task_id].cancel()
                        del self.task_futures[task_id]
                
                return removed
                
        except Exception as e:
            logger.error(f"Error removing task {task_id}: {e}")
            return False
    
    def enable_task(self, task_id: str, enabled: bool = True) -> bool:
        """Enable or disable a scheduled task
        
        Args:
            task_id: Task ID
            enabled: Whether to enable the task
            
        Returns:
            True if successful, False otherwise
        """
        try:
            with sqlite3.connect(self.scheduler_db_path) as conn:
                cursor = conn.execute("""
                    UPDATE scheduled_tasks 
                    SET enabled = ?, updated_at = ?
                    WHERE id = ?
                """, (1 if enabled else 0, datetime.now().isoformat(), task_id))
                
                updated = cursor.rowcount > 0
                conn.commit()
                
                if updated:
                    logger.info(f"Task {task_id} {'enabled' if enabled else 'disabled'}")
                
                return updated
                
        except Exception as e:
            logger.error(f"Error updating task {task_id}: {e}")
            return False
    
    def list_tasks(self, enabled_only: bool = False) -> List[ScheduledTask]:
        """List all scheduled tasks
        
        Args:
            enabled_only: If True, only return enabled tasks
            
        Returns:
            List of ScheduledTask objects
        """
        tasks = []
        
        try:
            with sqlite3.connect(self.scheduler_db_path) as conn:
                conn.row_factory = sqlite3.Row
                
                query = "SELECT * FROM scheduled_tasks"
                params = []
                
                if enabled_only:
                    query += " WHERE enabled = 1"
                
                query += " ORDER BY next_run ASC"
                
                cursor = conn.execute(query, params)
                
                for row in cursor.fetchall():
                    task_data = dict(row)
                    
                    # Parse JSON fields
                    if task_data['categories']:
                        task_data['categories'] = json.loads(task_data['categories'])
                    
                    # Convert datetime fields
                    for field in ['next_run', 'last_run', 'created_at', 'updated_at']:
                        if task_data[field]:
                            task_data[field] = datetime.fromisoformat(task_data[field])
                    
                    # Convert enums
                    task_data['priority'] = TaskPriority[task_data['priority']]
                    if task_data['last_status']:
                        task_data['last_status'] = TaskStatus[task_data['last_status']]
                    
                    # Convert enabled to bool
                    task_data['enabled'] = bool(task_data['enabled'])
                    
                    tasks.append(ScheduledTask(**task_data))
        
        except Exception as e:
            logger.error(f"Error listing tasks: {e}")
        
        return tasks
    
    def get_task(self, task_id: str) -> Optional[ScheduledTask]:
        """Get a specific scheduled task
        
        Args:
            task_id: Task ID
            
        Returns:
            ScheduledTask object or None if not found
        """
        tasks = [task for task in self.list_tasks() if task.id == task_id]
        return tasks[0] if tasks else None
    
    def check_resource_availability(self) -> Tuple[bool, Dict[str, Any]]:
        """Check if system resources are available for running tasks
        
        Returns:
            Tuple of (resources_available, resource_status)
        """
        try:
            # Get current resource usage
            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage(config.BASE_DIR)
            
            resource_status = {
                'cpu_percent': cpu_percent,
                'memory_percent': memory.percent,
                'memory_available_gb': memory.available / (1024**3),
                'disk_usage_percent': (disk.used / disk.total) * 100,
                'disk_free_gb': disk.free / (1024**3),
                'running_tasks': len(self.task_futures),
                'timestamp': datetime.now().isoformat()
            }
            
            # Check against limits
            limits = self.config.resource_limits
            available = (
                cpu_percent < limits.max_cpu_percent and
                memory.percent < limits.max_memory_percent and
                resource_status['disk_usage_percent'] < limits.max_disk_usage_percent and
                resource_status['disk_free_gb'] > limits.min_free_disk_gb and
                resource_status['running_tasks'] < limits.max_concurrent_tasks
            )
            
            return available, resource_status
            
        except Exception as e:
            logger.error(f"Error checking resource availability: {e}")
            return False, {'error': str(e)}
    
    def _should_run_task(self, task: ScheduledTask) -> Tuple[bool, str]:
        """Determine if a task should run now
        
        Args:
            task: Task to check
            
        Returns:
            Tuple of (should_run, reason)
        """
        now = datetime.now()
        
        # Check if task is enabled
        if not task.enabled:
            return False, "Task is disabled"
        
        # Check if it's time to run
        if task.next_run and now < task.next_run:
            return False, f"Not scheduled until {task.next_run}"
        
        # Check if task is already running
        if task.id in self.task_futures and not self.task_futures[task.id].done():
            return False, "Task is already running"
        
        # Check resource availability if enabled
        if self.config.enable_resource_monitoring:
            available, resource_status = self.check_resource_availability()
            if not available:
                return False, f"Insufficient resources: {resource_status}"
        
        return True, "Ready to run"
    
    def _execute_task(self, task: ScheduledTask) -> Dict[str, Any]:
        """Execute a single task
        
        Args:
            task: Task to execute
            
        Returns:
            Execution result dictionary
        """
        start_time = datetime.now()
        execution_id = None
        
        try:
            logger.info(f"Starting task execution: {task.name} (ID: {task.id})")
            
            # Record execution start
            with sqlite3.connect(self.scheduler_db_path) as conn:
                cursor = conn.execute("""
                    INSERT INTO task_executions (task_id, start_time, status)
                    VALUES (?, ?, ?)
                """, (task.id, start_time.isoformat(), TaskStatus.RUNNING.name))
                execution_id = cursor.lastrowid
                conn.commit()
            
            # Get resource usage before execution
            resource_before, _ = self.check_resource_availability()
            
            # Run the incremental update
            update_metrics = self.updater.run_incremental_update(
                categories=task.categories,
                max_papers=task.max_papers,
                dry_run=False
            )
            
            # Get resource usage after execution
            resource_after, resource_status = self.check_resource_availability()
            
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            # Update task status
            self._update_task_after_execution(task, TaskStatus.COMPLETED, update_metrics.end_time)
            
            # Record execution completion
            execution_record = {
                'task_id': task.id,
                'execution_id': execution_id,
                'start_time': start_time,
                'end_time': end_time,
                'duration_seconds': duration,
                'status': TaskStatus.COMPLETED.name,
                'metrics': update_metrics.to_dict(),
                'resource_usage': {
                    'before': resource_before,
                    'after': resource_status
                }
            }
            
            self._save_execution_result(execution_id, execution_record)
            
            logger.info(f"Task completed successfully: {task.name} ({duration:.1f}s)")
            return execution_record
            
        except Exception as e:
            end_time = datetime.now()
            error_msg = str(e)
            
            logger.error(f"Task execution failed: {task.name} - {error_msg}")
            
            # Update task with failure
            self._update_task_after_execution(task, TaskStatus.FAILED, end_time, error_msg)
            
            # Record execution failure
            execution_record = {
                'task_id': task.id,
                'execution_id': execution_id,
                'start_time': start_time,
                'end_time': end_time,
                'status': TaskStatus.FAILED.name,
                'error_message': error_msg
            }
            
            if execution_id:
                self._save_execution_result(execution_id, execution_record)
            
            return execution_record
    
    def _update_task_after_execution(self, 
                                   task: ScheduledTask, 
                                   status: TaskStatus, 
                                   execution_time: datetime,
                                   error_message: str = None):
        """Update task state after execution
        
        Args:
            task: Task that was executed
            status: Execution status
            execution_time: When execution completed
            error_message: Error message if failed
        """
        try:
            # Calculate next run time
            cron = croniter.croniter(task.schedule_expression, execution_time)
            next_run = cron.get_next(datetime)
            
            # Update retry count
            if status == TaskStatus.FAILED:
                task.retry_count += 1
            else:
                task.retry_count = 0
            
            # Update task in database
            with sqlite3.connect(self.scheduler_db_path) as conn:
                conn.execute("""
                    UPDATE scheduled_tasks 
                    SET last_run = ?, last_status = ?, retry_count = ?, next_run = ?, updated_at = ?
                    WHERE id = ?
                """, (
                    execution_time.isoformat(),
                    status.name,
                    task.retry_count,
                    next_run.isoformat(),
                    datetime.now().isoformat(),
                    task.id
                ))
                conn.commit()
            
            # Update task object
            task.last_run = execution_time
            task.last_status = status
            task.next_run = next_run
            task.updated_at = datetime.now()
            
        except Exception as e:
            logger.error(f"Error updating task after execution: {e}")
    
    def _save_execution_result(self, execution_id: int, result: Dict[str, Any]):
        """Save execution result to database
        
        Args:
            execution_id: Execution record ID
            result: Execution result data
        """
        try:
            with sqlite3.connect(self.scheduler_db_path) as conn:
                conn.execute("""
                    UPDATE task_executions 
                    SET end_time = ?, status = ?, metrics = ?, error_message = ?, resource_usage = ?
                    WHERE id = ?
                """, (
                    result.get('end_time', '').isoformat() if result.get('end_time') else None,
                    result.get('status'),
                    json.dumps(result.get('metrics')) if result.get('metrics') else None,
                    result.get('error_message'),
                    json.dumps(result.get('resource_usage')) if result.get('resource_usage') else None,
                    execution_id
                ))
                conn.commit()
                
        except Exception as e:
            logger.error(f"Error saving execution result: {e}")
    
    def start(self):
        """Start the scheduler daemon"""
        if self.is_running:
            logger.warning("Scheduler is already running")
            return
        
        logger.info("Starting update scheduler...")
        self.is_running = True
        self.shutdown_event.clear()
        
        self.scheduler_thread = threading.Thread(target=self._scheduler_loop, daemon=True)
        self.scheduler_thread.start()
        
        logger.info("✅ Update scheduler started")
    
    def stop(self):
        """Stop the scheduler daemon gracefully"""
        if not self.is_running:
            return
        
        logger.info("Stopping update scheduler...")
        self.is_running = False
        self.shutdown_event.set()
        
        # Cancel all running tasks
        for task_id, future in self.task_futures.items():
            logger.info(f"Cancelling task {task_id}")
            future.cancel()
        
        # Wait for scheduler thread
        if self.scheduler_thread and self.scheduler_thread.is_alive():
            self.scheduler_thread.join(timeout=10)
        
        # Shutdown executor
        self.executor.shutdown(wait=True)
        
        logger.info("✅ Update scheduler stopped")
    
    def _scheduler_loop(self):
        """Main scheduler loop"""
        logger.info("Scheduler loop started")
        
        while self.is_running and not self.shutdown_event.is_set():
            try:
                # Get tasks that should run
                tasks = self.list_tasks(enabled_only=True)
                
                for task in tasks:
                    should_run, reason = self._should_run_task(task)
                    
                    if should_run:
                        logger.info(f"Submitting task for execution: {task.name}")
                        
                        # Submit task to executor
                        future = self.executor.submit(self._execute_task, task)
                        self.task_futures[task.id] = future
                        
                    elif "Not scheduled until" not in reason:
                        # Log non-timing issues
                        logger.debug(f"Task {task.name} not running: {reason}")
                
                # Clean up completed futures
                completed_tasks = [
                    task_id for task_id, future in self.task_futures.items()
                    if future.done()
                ]
                
                for task_id in completed_tasks:
                    del self.task_futures[task_id]
                
                # Wait before next check
                if not self.shutdown_event.wait(self.config.check_interval_seconds):
                    continue  # Normal timeout, continue loop
                else:
                    break  # Shutdown event was set
                
            except Exception as e:
                logger.error(f"Error in scheduler loop: {e}")
                time.sleep(self.config.check_interval_seconds)
        
        logger.info("Scheduler loop stopped")
    
    def get_execution_history(self, 
                            task_id: str = None, 
                            limit: int = 50,
                            status: TaskStatus = None) -> List[Dict[str, Any]]:
        """Get task execution history
        
        Args:
            task_id: Optional task ID to filter by
            limit: Maximum number of records
            status: Optional status to filter by
            
        Returns:
            List of execution records
        """
        try:
            with sqlite3.connect(self.scheduler_db_path) as conn:
                conn.row_factory = sqlite3.Row
                
                query = """
                    SELECT te.*, st.name as task_name
                    FROM task_executions te
                    JOIN scheduled_tasks st ON te.task_id = st.id
                """
                params = []
                
                conditions = []
                if task_id:
                    conditions.append("te.task_id = ?")
                    params.append(task_id)
                
                if status:
                    conditions.append("te.status = ?")
                    params.append(status.name)
                
                if conditions:
                    query += " WHERE " + " AND ".join(conditions)
                
                query += " ORDER BY te.start_time DESC LIMIT ?"
                params.append(limit)
                
                cursor = conn.execute(query, params)
                
                executions = []
                for row in cursor.fetchall():
                    execution = dict(row)
                    
                    # Parse JSON fields
                    if execution['metrics']:
                        execution['metrics'] = json.loads(execution['metrics'])
                    if execution['resource_usage']:
                        execution['resource_usage'] = json.loads(execution['resource_usage'])
                    
                    executions.append(execution)
                
                return executions
                
        except Exception as e:
            logger.error(f"Error getting execution history: {e}")
            return []
    
    def cleanup_old_executions(self, days_to_keep: int = None):
        """Clean up old execution records
        
        Args:
            days_to_keep: Number of days to keep (default from config)
        """
        days_to_keep = days_to_keep or self.config.cleanup_days
        cutoff_date = datetime.now() - timedelta(days=days_to_keep)
        
        try:
            with sqlite3.connect(self.scheduler_db_path) as conn:
                cursor = conn.execute("""
                    DELETE FROM task_executions 
                    WHERE start_time < ?
                """, (cutoff_date.isoformat(),))
                
                deleted_count = cursor.rowcount
                conn.commit()
                
                logger.info(f"Cleaned up {deleted_count} old execution records")
                
        except Exception as e:
            logger.error(f"Error cleaning up executions: {e}")


def create_default_schedules(scheduler: UpdateScheduler) -> List[str]:
    """Create default scheduled tasks for common update patterns
    
    Args:
        scheduler: UpdateScheduler instance
        
    Returns:
        List of created task IDs
    """
    task_ids = []
    
    # Weekly full update (Sundays at 2 AM)
    task_id = scheduler.add_task(
        name="Weekly Full Update",
        schedule_expression="0 2 * * 0",  # Sunday 2 AM
        categories=None,  # All categories
        max_papers=None,  # No limit
        priority=TaskPriority.NORMAL,
        timeout_minutes=180,  # 3 hours
        max_retries=2
    )
    task_ids.append(task_id)
    logger.info(f"Created weekly full update task: {task_id}")
    
    # Daily quick update (weekdays at 6 AM)
    task_id = scheduler.add_task(
        name="Daily Quick Update",
        schedule_expression="0 6 * * 1-5",  # Weekdays 6 AM
        categories=config.ARXIV_CATEGORIES[:3],  # Limited categories
        max_papers=100,  # Limit papers
        priority=TaskPriority.HIGH,
        timeout_minutes=60,
        max_retries=3
    )
    task_ids.append(task_id)
    logger.info(f"Created daily quick update task: {task_id}")
    
    # Monthly comprehensive update (1st of month at 1 AM)
    task_id = scheduler.add_task(
        name="Monthly Comprehensive Update",
        schedule_expression="0 1 1 * *",  # 1st of month 1 AM
        categories=None,
        max_papers=None,
        priority=TaskPriority.LOW,
        timeout_minutes=360,  # 6 hours
        max_retries=1
    )
    task_ids.append(task_id)
    logger.info(f"Created monthly comprehensive update task: {task_id}")
    
    return task_ids


def main():
    """CLI interface for the scheduler"""
    import argparse
    
    parser = argparse.ArgumentParser(description="ArXiv Update Scheduler")
    parser.add_argument("--start", action="store_true", help="Start scheduler daemon")
    parser.add_argument("--stop", action="store_true", help="Stop scheduler daemon")
    parser.add_argument("--status", action="store_true", help="Show scheduler status")
    parser.add_argument("--list-tasks", action="store_true", help="List scheduled tasks")
    parser.add_argument("--add-task", action="store_true", help="Add a new task interactively")
    parser.add_argument("--remove-task", help="Remove task by ID")
    parser.add_argument("--enable-task", help="Enable task by ID")
    parser.add_argument("--disable-task", help="Disable task by ID")
    parser.add_argument("--history", help="Show execution history for task ID")
    parser.add_argument("--create-defaults", action="store_true", help="Create default scheduled tasks")
    parser.add_argument("--cleanup", action="store_true", help="Clean up old execution records")
    
    args = parser.parse_args()
    
    scheduler = UpdateScheduler()
    
    if args.start:
        try:
            scheduler.start()
            print("Scheduler started. Press Ctrl+C to stop.")
            
            # Keep the main thread alive
            while scheduler.is_running:
                time.sleep(1)
                
        except KeyboardInterrupt:
            print("\nShutting down...")
            scheduler.stop()
    
    elif args.stop:
        scheduler.stop()
        print("Scheduler stopped.")
    
    elif args.status:
        available, resource_status = scheduler.check_resource_availability()
        print(f"\n=== Scheduler Status ===")
        print(f"Running: {scheduler.is_running}")
        print(f"Active tasks: {len(scheduler.task_futures)}")
        print(f"Resources available: {available}")
        print(f"CPU: {resource_status.get('cpu_percent', 0):.1f}%")
        print(f"Memory: {resource_status.get('memory_percent', 0):.1f}%")
        print(f"Disk: {resource_status.get('disk_usage_percent', 0):.1f}%")
    
    elif args.list_tasks:
        tasks = scheduler.list_tasks()
        print(f"\n=== Scheduled Tasks ({len(tasks)}) ===")
        for task in tasks:
            print(f"ID: {task.id}")
            print(f"  Name: {task.name}")
            print(f"  Schedule: {task.schedule_expression}")
            print(f"  Next run: {task.next_run}")
            print(f"  Enabled: {task.enabled}")
            print(f"  Last status: {task.last_status}")
            print()
    
    elif args.create_defaults:
        task_ids = create_default_schedules(scheduler)
        print(f"Created {len(task_ids)} default scheduled tasks")
        for task_id in task_ids:
            task = scheduler.get_task(task_id)
            print(f"- {task.name} ({task_id})")
    
    elif args.cleanup:
        scheduler.cleanup_old_executions()
        print("Old execution records cleaned up")
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()