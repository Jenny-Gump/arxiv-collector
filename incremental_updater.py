#!/usr/bin/env python3
"""
Incremental Updater for ArXiv Collector
Handles incremental fetching of new papers and version updates from ArXiv API.
Designed to efficiently update the collection with minimal resource usage.

Features:
- Date-based filtering for new papers
- Version detection and tracking
- Smart deduplication against existing database
- Batch processing with progress tracking
- Comprehensive change tracking and history
- Resource-aware scheduling
"""

import logging
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Dict, Any, Optional, Set, Tuple
from dataclasses import dataclass, asdict
import time
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed

import config
from arxiv_client import ArxivClient, ArxivPaper
from qdrant_manager import QdrantManager

# Set up logging
logger = logging.getLogger(__name__)

@dataclass
class UpdateMetrics:
    """Metrics for an incremental update session"""
    start_time: datetime
    end_time: Optional[datetime] = None
    new_papers: int = 0
    updated_papers: int = 0
    skipped_papers: int = 0
    failed_papers: int = 0
    total_processed: int = 0
    categories_processed: List[str] = None
    date_range: Dict[str, str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary for JSON serialization"""
        return {
            'start_time': self.start_time.isoformat(),
            'end_time': self.end_time.isoformat() if self.end_time else None,
            'new_papers': self.new_papers,
            'updated_papers': self.updated_papers,
            'skipped_papers': self.skipped_papers,
            'failed_papers': self.failed_papers,
            'total_processed': self.total_processed,
            'categories_processed': self.categories_processed or [],
            'date_range': self.date_range or {},
            'duration_seconds': (self.end_time - self.start_time).total_seconds() if self.end_time else None
        }

@dataclass
class PaperVersion:
    """Represents a paper version for tracking"""
    arxiv_id: str
    version: str  # e.g., "v1", "v2"
    updated_date: datetime
    title_hash: str
    abstract_hash: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'arxiv_id': self.arxiv_id,
            'version': self.version,
            'updated_date': self.updated_date.isoformat(),
            'title_hash': self.title_hash,
            'abstract_hash': self.abstract_hash
        }

class IncrementalUpdater:
    """Manages incremental updates to the ArXiv collection"""
    
    # Default update configuration
    DEFAULT_UPDATE_INTERVAL_DAYS = 7  # Update weekly by default
    DEFAULT_BATCH_SIZE = 100
    MAX_CONCURRENT_DOWNLOADS = 4
    
    def __init__(self, 
                 qdrant_manager: QdrantManager = None,
                 arxiv_client: ArxivClient = None,
                 update_db_path: str = None):
        """Initialize the incremental updater
        
        Args:
            qdrant_manager: Optional Qdrant manager instance
            arxiv_client: Optional ArXiv client instance
            update_db_path: Path to SQLite database for tracking updates
        """
        self.qdrant_manager = qdrant_manager or QdrantManager()
        self.arxiv_client = arxiv_client or ArxivClient()
        
        # Initialize update tracking database
        self.update_db_path = Path(update_db_path or (config.BASE_DIR / "data" / "incremental_updates.db"))
        self.update_db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_update_db()
        
        # Track current update session
        self.current_metrics: Optional[UpdateMetrics] = None
        
        logger.info(f"IncrementalUpdater initialized with database: {self.update_db_path}")
    
    def _initialize_update_db(self):
        """Initialize SQLite database for tracking updates"""
        with sqlite3.connect(self.update_db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS update_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    start_time TEXT NOT NULL,
                    end_time TEXT,
                    metrics TEXT,
                    status TEXT DEFAULT 'running',
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS paper_versions (
                    arxiv_id TEXT PRIMARY KEY,
                    current_version TEXT NOT NULL,
                    last_updated TEXT NOT NULL,
                    title_hash TEXT NOT NULL,
                    abstract_hash TEXT NOT NULL,
                    first_seen TEXT NOT NULL,
                    update_count INTEGER DEFAULT 1,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS version_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    arxiv_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    update_date TEXT NOT NULL,
                    title_hash TEXT NOT NULL,
                    abstract_hash TEXT NOT NULL,
                    changes_detected TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS last_update_checkpoints (
                    category TEXT PRIMARY KEY,
                    last_update_date TEXT NOT NULL,
                    papers_processed INTEGER DEFAULT 0,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Create indexes for better performance
            conn.execute("CREATE INDEX IF NOT EXISTS idx_paper_versions_updated ON paper_versions(last_updated)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_version_history_arxiv_id ON version_history(arxiv_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_update_sessions_start_time ON update_sessions(start_time)")
            
            conn.commit()
        
        logger.info("Update tracking database initialized")
    
    def get_last_update_date(self, category: str = None) -> Optional[datetime]:
        """Get the last update date for a category or overall
        
        Args:
            category: ArXiv category to check, None for overall
            
        Returns:
            Last update datetime or None if never updated
        """
        try:
            with sqlite3.connect(self.update_db_path) as conn:
                if category:
                    cursor = conn.execute(
                        "SELECT last_update_date FROM last_update_checkpoints WHERE category = ?",
                        (category,)
                    )
                else:
                    cursor = conn.execute(
                        "SELECT MAX(last_update_date) FROM last_update_checkpoints"
                    )
                
                result = cursor.fetchone()
                if result and result[0]:
                    return datetime.fromisoformat(result[0])
                return None
                
        except Exception as e:
            logger.error(f"Error getting last update date: {e}")
            return None
    
    def update_checkpoint(self, category: str, update_date: datetime, papers_processed: int = 0):
        """Update the last update checkpoint for a category
        
        Args:
            category: ArXiv category
            update_date: Date of the update
            papers_processed: Number of papers processed
        """
        try:
            with sqlite3.connect(self.update_db_path) as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO last_update_checkpoints 
                    (category, last_update_date, papers_processed, updated_at)
                    VALUES (?, ?, ?, ?)
                """, (
                    category,
                    update_date.isoformat(),
                    papers_processed,
                    datetime.now().isoformat()
                ))
                conn.commit()
                
        except Exception as e:
            logger.error(f"Error updating checkpoint for {category}: {e}")
    
    def detect_new_papers(self, 
                         categories: List[str] = None,
                         days_back: int = None,
                         start_date: datetime = None,
                         end_date: datetime = None) -> List[ArxivPaper]:
        """Detect new papers since last update or specified date range
        
        Args:
            categories: List of categories to check (default: config categories)
            days_back: Number of days to look back (overrides start_date)
            start_date: Specific start date
            end_date: Specific end date (default: now)
            
        Returns:
            List of new or updated ArxivPaper objects
        """
        if categories is None:
            categories = config.ARXIV_CATEGORIES
        
        if end_date is None:
            end_date = datetime.now(timezone.utc)
        
        # Determine start date
        if days_back is not None:
            start_date = end_date - timedelta(days=days_back)
        elif start_date is None:
            # Try to get last update date, fallback to DEFAULT_UPDATE_INTERVAL_DAYS
            last_update = self.get_last_update_date()
            if last_update:
                start_date = last_update
                logger.info(f"Using last update date: {start_date}")
            else:
                start_date = end_date - timedelta(days=self.DEFAULT_UPDATE_INTERVAL_DAYS)
                logger.info(f"No previous update found, looking back {self.DEFAULT_UPDATE_INTERVAL_DAYS} days")
        
        logger.info(f"Searching for papers between {start_date.date()} and {end_date.date()}")
        
        # Fetch papers from ArXiv
        all_new_papers = []
        for category in categories:
            try:
                logger.info(f"Checking category: {category}")
                papers = self.arxiv_client.fetch_by_date_range(
                    start_date=start_date,
                    end_date=end_date,
                    categories=[category],
                    max_results=None  # Get all available
                )
                
                logger.info(f"Found {len(papers)} papers in {category}")
                all_new_papers.extend(papers)
                
                # Update checkpoint for this category
                self.update_checkpoint(category, end_date, len(papers))
                
            except Exception as e:
                logger.error(f"Error fetching papers for category {category}: {e}")
                continue
        
        logger.info(f"Total papers found across all categories: {len(all_new_papers)}")
        
        # Remove duplicates based on ArXiv ID
        seen_ids = set()
        unique_papers = []
        for paper in all_new_papers:
            if paper.arxiv_id not in seen_ids:
                unique_papers.append(paper)
                seen_ids.add(paper.arxiv_id)
        
        if len(unique_papers) != len(all_new_papers):
            logger.info(f"Removed {len(all_new_papers) - len(unique_papers)} duplicate papers")
        
        return unique_papers
    
    def check_version_updates(self, papers: List[ArxivPaper]) -> List[Tuple[ArxivPaper, bool, Dict[str, Any]]]:
        """Check for version updates in a list of papers
        
        Args:
            papers: List of papers to check
            
        Returns:
            List of tuples: (paper, is_new_version, changes_detected)
        """
        results = []
        
        with sqlite3.connect(self.update_db_path) as conn:
            for paper in papers:
                try:
                    # Get current version info from database
                    cursor = conn.execute(
                        "SELECT current_version, title_hash, abstract_hash FROM paper_versions WHERE arxiv_id = ?",
                        (paper.arxiv_id,)
                    )
                    existing = cursor.fetchone()
                    
                    # Calculate content hashes
                    title_hash = hashlib.md5(paper.title.encode()).hexdigest()
                    abstract_hash = hashlib.md5(paper.abstract.encode()).hexdigest()
                    
                    # Extract version from ArXiv ID or URL
                    current_version = self._extract_version(paper)
                    
                    if existing:
                        # Check if this is a version update
                        stored_version, stored_title_hash, stored_abstract_hash = existing
                        
                        changes_detected = {}
                        is_new_version = False
                        
                        if current_version != stored_version:
                            changes_detected['version'] = {'old': stored_version, 'new': current_version}
                            is_new_version = True
                        
                        if title_hash != stored_title_hash:
                            changes_detected['title'] = True
                            is_new_version = True
                        
                        if abstract_hash != stored_abstract_hash:
                            changes_detected['abstract'] = True
                            is_new_version = True
                        
                        results.append((paper, is_new_version, changes_detected))
                        
                    else:
                        # New paper
                        results.append((paper, True, {'new_paper': True}))
                    
                except Exception as e:
                    logger.error(f"Error checking version for paper {paper.arxiv_id}: {e}")
                    results.append((paper, True, {'error': str(e)}))
        
        return results
    
    def _extract_version(self, paper: ArxivPaper) -> str:
        """Extract version string from paper (e.g., 'v1', 'v2')
        
        Args:
            paper: ArxivPaper object
            
        Returns:
            Version string or 'v1' as default
        """
        import re
        
        # Try to extract from PDF URL first
        if paper.pdf_url:
            version_match = re.search(r'(v\d+)', paper.pdf_url)
            if version_match:
                return version_match.group(1)
        
        # Try to extract from updated_date vs published_date difference
        if paper.updated_date != paper.published_date:
            # If updated date is different, likely v2 or higher
            # This is a heuristic - ArXiv API doesn't always provide version explicitly
            return 'v2'  # Conservative estimate
        
        return 'v1'  # Default version
    
    def filter_existing_papers(self, papers: List[ArxivPaper]) -> Tuple[List[ArxivPaper], List[ArxivPaper]]:
        """Filter out papers that already exist in Qdrant collection
        
        Args:
            papers: List of papers to check
            
        Returns:
            Tuple of (new_papers, existing_papers)
        """
        new_papers = []
        existing_papers = []
        
        logger.info(f"Checking {len(papers)} papers against existing collection...")
        
        try:
            for paper in papers:
                if self.qdrant_manager.paper_exists(paper.arxiv_id):
                    existing_papers.append(paper)
                else:
                    new_papers.append(paper)
            
            logger.info(f"Found {len(new_papers)} new papers, {len(existing_papers)} already exist")
            
        except Exception as e:
            logger.error(f"Error checking existing papers: {e}")
            # On error, assume all are new to be safe
            new_papers = papers
            existing_papers = []
        
        return new_papers, existing_papers
    
    def update_paper_version_tracking(self, paper: ArxivPaper, changes_detected: Dict[str, Any] = None):
        """Update version tracking for a paper
        
        Args:
            paper: ArxivPaper object
            changes_detected: Dictionary of detected changes
        """
        try:
            title_hash = hashlib.md5(paper.title.encode()).hexdigest()
            abstract_hash = hashlib.md5(paper.abstract.encode()).hexdigest()
            current_version = self._extract_version(paper)
            now = datetime.now().isoformat()
            
            with sqlite3.connect(self.update_db_path) as conn:
                # Check if paper exists in tracking
                cursor = conn.execute(
                    "SELECT update_count FROM paper_versions WHERE arxiv_id = ?",
                    (paper.arxiv_id,)
                )
                existing = cursor.fetchone()
                
                if existing:
                    # Update existing paper
                    update_count = existing[0] + 1
                    conn.execute("""
                        UPDATE paper_versions 
                        SET current_version = ?, last_updated = ?, title_hash = ?, abstract_hash = ?, 
                            update_count = ?, updated_at = ?
                        WHERE arxiv_id = ?
                    """, (
                        current_version, paper.updated_date.isoformat(), title_hash, abstract_hash,
                        update_count, now, paper.arxiv_id
                    ))
                    
                else:
                    # Insert new paper
                    conn.execute("""
                        INSERT INTO paper_versions 
                        (arxiv_id, current_version, last_updated, title_hash, abstract_hash, 
                         first_seen, update_count, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                    """, (
                        paper.arxiv_id, current_version, paper.updated_date.isoformat(),
                        title_hash, abstract_hash, now, now, now
                    ))
                
                # Add to version history
                if changes_detected:
                    conn.execute("""
                        INSERT INTO version_history 
                        (arxiv_id, version, update_date, title_hash, abstract_hash, changes_detected)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, (
                        paper.arxiv_id, current_version, paper.updated_date.isoformat(),
                        title_hash, abstract_hash, json.dumps(changes_detected)
                    ))
                
                conn.commit()
                
        except Exception as e:
            logger.error(f"Error updating version tracking for {paper.arxiv_id}: {e}")
    
    def run_incremental_update(self, 
                              categories: List[str] = None,
                              days_back: int = None,
                              max_papers: int = None,
                              batch_size: int = None,
                              dry_run: bool = False) -> UpdateMetrics:
        """Run a complete incremental update
        
        Args:
            categories: Categories to update
            days_back: Days to look back for new papers
            max_papers: Maximum number of papers to process
            batch_size: Batch size for processing
            dry_run: If True, don't actually update the database
            
        Returns:
            UpdateMetrics with summary of the update
        """
        start_time = datetime.now()
        self.current_metrics = UpdateMetrics(
            start_time=start_time,
            categories_processed=categories or config.ARXIV_CATEGORIES
        )
        
        logger.info(f"Starting incremental update (dry_run={dry_run})")
        
        try:
            # Step 1: Detect new papers
            logger.info("Step 1: Detecting new papers...")
            new_papers = self.detect_new_papers(
                categories=categories,
                days_back=days_back
            )
            
            if max_papers and len(new_papers) > max_papers:
                logger.info(f"Limiting to {max_papers} papers (found {len(new_papers)})")
                new_papers = new_papers[:max_papers]
            
            self.current_metrics.total_processed = len(new_papers)
            
            if not new_papers:
                logger.info("No new papers found")
                self.current_metrics.end_time = datetime.now()
                return self.current_metrics
            
            # Step 2: Check for version updates
            logger.info("Step 2: Checking for version updates...")
            version_results = self.check_version_updates(new_papers)
            
            # Step 3: Filter existing papers
            logger.info("Step 3: Filtering existing papers...")
            papers_to_check = [result[0] for result in version_results if result[1]]  # Only new/updated
            new_papers_filtered, existing_papers = self.filter_existing_papers(papers_to_check)
            
            # Step 4: Process papers
            logger.info(f"Step 4: Processing {len(new_papers_filtered)} new papers...")
            
            if not dry_run:
                success_count, fail_count = self._process_papers_batch(
                    new_papers_filtered,
                    batch_size or self.DEFAULT_BATCH_SIZE
                )
                
                self.current_metrics.new_papers = success_count
                self.current_metrics.failed_papers = fail_count
                
                # Update version tracking for all processed papers
                for paper, is_new_version, changes in version_results:
                    if is_new_version:
                        self.update_paper_version_tracking(paper, changes)
            
            else:
                logger.info(f"DRY RUN: Would process {len(new_papers_filtered)} papers")
                self.current_metrics.new_papers = len(new_papers_filtered)
            
            self.current_metrics.skipped_papers = len(existing_papers)
            self.current_metrics.end_time = datetime.now()
            
            # Save metrics
            self._save_update_session(self.current_metrics, 'completed')
            
            logger.info(f"Incremental update completed in {(self.current_metrics.end_time - start_time).total_seconds():.1f}s")
            logger.info(f"Processed: {self.current_metrics.new_papers}, Skipped: {self.current_metrics.skipped_papers}, Failed: {self.current_metrics.failed_papers}")
            
            return self.current_metrics
            
        except Exception as e:
            logger.error(f"Error during incremental update: {e}")
            self.current_metrics.end_time = datetime.now()
            self._save_update_session(self.current_metrics, 'error')
            raise
    
    def _process_papers_batch(self, papers: List[ArxivPaper], batch_size: int) -> Tuple[int, int]:
        """Process papers in batches with progress tracking
        
        Args:
            papers: List of papers to process
            batch_size: Size of each batch
            
        Returns:
            Tuple of (success_count, failure_count)
        """
        success_count = 0
        failure_count = 0
        
        # This is a simplified version - in a full implementation, you would:
        # 1. Download PDFs
        # 2. Extract text and images
        # 3. Generate embeddings
        # 4. Store in Qdrant
        # 5. Update tracking databases
        
        for i in range(0, len(papers), batch_size):
            batch = papers[i:i + batch_size]
            logger.info(f"Processing batch {i//batch_size + 1} ({len(batch)} papers)")
            
            for paper in batch:
                try:
                    # Placeholder for actual processing
                    # In real implementation, this would call the full pipeline
                    success = self._process_single_paper(paper)
                    
                    if success:
                        success_count += 1
                    else:
                        failure_count += 1
                        
                except Exception as e:
                    logger.error(f"Error processing paper {paper.arxiv_id}: {e}")
                    failure_count += 1
        
        return success_count, failure_count
    
    def _process_single_paper(self, paper: ArxivPaper) -> bool:
        """Process a single paper (placeholder for full pipeline)
        
        Args:
            paper: Paper to process
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # This is a placeholder - in the full implementation, this would:
            # 1. Download PDF using pdf_processor
            # 2. Generate embeddings using bge_embedder
            # 3. Store in Qdrant using qdrant_manager
            # 4. Extract and store images using image_manager
            
            # For now, just store basic metadata in Qdrant
            success = self.qdrant_manager.upsert_paper(
                arxiv_id=paper.arxiv_id,
                title=paper.title,
                abstract=paper.abstract,
                authors=paper.authors,
                categories=paper.categories,
                pdf_url=paper.pdf_url,
                abs_url=paper.abs_url,
                published_date=paper.published_date.isoformat(),
                vector=[0.0] * 1024  # Placeholder vector - would use real embeddings
            )
            
            return success
            
        except Exception as e:
            logger.error(f"Error in _process_single_paper for {paper.arxiv_id}: {e}")
            return False
    
    def _save_update_session(self, metrics: UpdateMetrics, status: str):
        """Save update session to database
        
        Args:
            metrics: Update metrics
            status: Session status
        """
        try:
            with sqlite3.connect(self.update_db_path) as conn:
                conn.execute("""
                    INSERT INTO update_sessions (start_time, end_time, metrics, status)
                    VALUES (?, ?, ?, ?)
                """, (
                    metrics.start_time.isoformat(),
                    metrics.end_time.isoformat() if metrics.end_time else None,
                    json.dumps(metrics.to_dict()),
                    status
                ))
                conn.commit()
                
        except Exception as e:
            logger.error(f"Error saving update session: {e}")
    
    def get_update_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get history of update sessions
        
        Args:
            limit: Maximum number of sessions to return
            
        Returns:
            List of update session records
        """
        try:
            with sqlite3.connect(self.update_db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute("""
                    SELECT * FROM update_sessions 
                    ORDER BY start_time DESC 
                    LIMIT ?
                """, (limit,))
                
                sessions = []
                for row in cursor.fetchall():
                    session = dict(row)
                    if session['metrics']:
                        session['metrics'] = json.loads(session['metrics'])
                    sessions.append(session)
                
                return sessions
                
        except Exception as e:
            logger.error(f"Error getting update history: {e}")
            return []
    
    def get_version_history(self, arxiv_id: str) -> List[Dict[str, Any]]:
        """Get version history for a specific paper
        
        Args:
            arxiv_id: ArXiv ID of the paper
            
        Returns:
            List of version history records
        """
        try:
            with sqlite3.connect(self.update_db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute("""
                    SELECT * FROM version_history 
                    WHERE arxiv_id = ? 
                    ORDER BY update_date DESC
                """, (arxiv_id,))
                
                history = []
                for row in cursor.fetchall():
                    record = dict(row)
                    if record['changes_detected']:
                        record['changes_detected'] = json.loads(record['changes_detected'])
                    history.append(record)
                
                return history
                
        except Exception as e:
            logger.error(f"Error getting version history for {arxiv_id}: {e}")
            return []
    
    def cleanup_old_sessions(self, days_to_keep: int = 90):
        """Clean up old update sessions from database
        
        Args:
            days_to_keep: Number of days of history to keep
        """
        try:
            cutoff_date = datetime.now() - timedelta(days=days_to_keep)
            
            with sqlite3.connect(self.update_db_path) as conn:
                cursor = conn.execute("""
                    DELETE FROM update_sessions 
                    WHERE start_time < ?
                """, (cutoff_date.isoformat(),))
                
                deleted_count = cursor.rowcount
                conn.commit()
                
                logger.info(f"Cleaned up {deleted_count} old update sessions")
                
        except Exception as e:
            logger.error(f"Error cleaning up old sessions: {e}")


def main():
    """Test incremental updater functionality"""
    import argparse
    
    parser = argparse.ArgumentParser(description="ArXiv Incremental Updater")
    parser.add_argument("--days-back", type=int, default=7, help="Days to look back for updates")
    parser.add_argument("--categories", nargs="+", help="Categories to update")
    parser.add_argument("--max-papers", type=int, help="Maximum papers to process")
    parser.add_argument("--dry-run", action="store_true", help="Dry run mode")
    parser.add_argument("--history", action="store_true", help="Show update history")
    parser.add_argument("--cleanup", action="store_true", help="Clean up old sessions")
    
    args = parser.parse_args()
    
    updater = IncrementalUpdater()
    
    if args.history:
        history = updater.get_update_history()
        print("\n=== Update History ===")
        for session in history:
            print(f"Session: {session['start_time']} - {session['status']}")
            if session.get('metrics'):
                metrics = session['metrics']
                print(f"  Papers: {metrics.get('new_papers', 0)} new, {metrics.get('failed_papers', 0)} failed")
        return
    
    if args.cleanup:
        updater.cleanup_old_sessions()
        return
    
    # Run incremental update
    try:
        metrics = updater.run_incremental_update(
            categories=args.categories,
            days_back=args.days_back,
            max_papers=args.max_papers,
            dry_run=args.dry_run
        )
        
        print("\n=== Update Summary ===")
        print(f"Duration: {(metrics.end_time - metrics.start_time).total_seconds():.1f}s")
        print(f"New papers: {metrics.new_papers}")
        print(f"Skipped papers: {metrics.skipped_papers}")
        print(f"Failed papers: {metrics.failed_papers}")
        print(f"Total processed: {metrics.total_processed}")
        
    except Exception as e:
        logger.error(f"Update failed: {e}")
        raise


if __name__ == "__main__":
    main()