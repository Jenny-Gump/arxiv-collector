#!/usr/bin/env python3
"""
Version Manager for ArXiv Collector
Handles paper version tracking, diff generation, metadata updates,
and version history storage with comprehensive change detection.

Features:
- Paper version tracking with detailed change detection
- Diff generation between versions (title, abstract, content)
- Metadata update management with conflict resolution
- Embedding update coordination for version changes
- Comprehensive version history storage
- Automated change categorization and significance scoring
- Integration with incremental updater and Qdrant manager
"""

import logging
import json
import difflib
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict
from enum import Enum
import re
import asyncio
from concurrent.futures import ThreadPoolExecutor

import config
from arxiv_client import ArxivPaper
from qdrant_manager import QdrantManager

# Set up logging
logger = logging.getLogger(__name__)

class ChangeType(Enum):
    """Types of changes detected in paper versions"""
    NEW_VERSION = "new_version"
    TITLE_CHANGE = "title_change"
    ABSTRACT_CHANGE = "abstract_change"
    AUTHOR_CHANGE = "author_change"
    CATEGORY_CHANGE = "category_change"
    CONTENT_CHANGE = "content_change"
    METADATA_UPDATE = "metadata_update"

class ChangeSeverity(Enum):
    """Severity levels for changes"""
    MINOR = 1    # Typo fixes, formatting
    MODERATE = 2 # Content additions, clarifications
    MAJOR = 3    # Significant content changes
    CRITICAL = 4 # Complete rewrites, methodology changes

@dataclass
class VersionDiff:
    """Represents differences between paper versions"""
    arxiv_id: str
    old_version: str
    new_version: str
    change_types: List[ChangeType]
    severity: ChangeSeverity
    title_diff: Optional[List[str]] = None
    abstract_diff: Optional[List[str]] = None
    author_changes: Optional[Dict[str, Any]] = None
    category_changes: Optional[Dict[str, Any]] = None
    content_diff: Optional[List[str]] = None
    similarity_score: float = 1.0
    change_summary: str = ""
    detected_at: Optional[datetime] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            'arxiv_id': self.arxiv_id,
            'old_version': self.old_version,
            'new_version': self.new_version,
            'change_types': [ct.value for ct in self.change_types],
            'severity': self.severity.value,
            'title_diff': self.title_diff,
            'abstract_diff': self.abstract_diff,
            'author_changes': self.author_changes,
            'category_changes': self.category_changes,
            'content_diff': self.content_diff,
            'similarity_score': self.similarity_score,
            'change_summary': self.change_summary,
            'detected_at': self.detected_at.isoformat() if self.detected_at else None
        }

@dataclass
class PaperVersionRecord:
    """Complete version record for a paper"""
    arxiv_id: str
    version: str
    title: str
    abstract: str
    authors: List[str]
    categories: List[str]
    published_date: datetime
    updated_date: datetime
    pdf_url: str
    abs_url: str
    content_hash: str
    metadata_hash: str
    full_text: Optional[str] = None
    embedding_updated: bool = False
    created_at: Optional[datetime] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            'arxiv_id': self.arxiv_id,
            'version': self.version,
            'title': self.title,
            'abstract': self.abstract,
            'authors': self.authors,
            'categories': self.categories,
            'published_date': self.published_date.isoformat(),
            'updated_date': self.updated_date.isoformat(),
            'pdf_url': self.pdf_url,
            'abs_url': self.abs_url,
            'content_hash': self.content_hash,
            'metadata_hash': self.metadata_hash,
            'full_text': self.full_text,
            'embedding_updated': self.embedding_updated,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }

class VersionManager:
    """Manages paper version tracking and change detection"""
    
    # Configuration
    SIMILARITY_THRESHOLD = 0.95  # Below this, consider significant change
    MAX_DIFF_LINES = 100        # Maximum lines in diff output
    
    def __init__(self, 
                 qdrant_manager: QdrantManager = None,
                 version_db_path: str = None):
        """Initialize the version manager
        
        Args:
            qdrant_manager: Optional Qdrant manager instance
            version_db_path: Path to SQLite database for version data
        """
        self.qdrant_manager = qdrant_manager or QdrantManager()
        
        # Initialize version tracking database
        self.version_db_path = Path(version_db_path or (config.BASE_DIR / "data" / "versions.db"))
        self.version_db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_version_db()
        
        logger.info(f"VersionManager initialized with database: {self.version_db_path}")
    
    def _initialize_version_db(self):
        """Initialize SQLite database for version tracking"""
        with sqlite3.connect(self.version_db_path) as conn:
            # Paper versions table - stores complete version records
            conn.execute("""
                CREATE TABLE IF NOT EXISTS paper_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    arxiv_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    title TEXT NOT NULL,
                    abstract TEXT NOT NULL,
                    authors TEXT NOT NULL,
                    categories TEXT NOT NULL,
                    published_date TEXT NOT NULL,
                    updated_date TEXT NOT NULL,
                    pdf_url TEXT,
                    abs_url TEXT,
                    content_hash TEXT NOT NULL,
                    metadata_hash TEXT NOT NULL,
                    full_text TEXT,
                    embedding_updated INTEGER DEFAULT 0,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(arxiv_id, version)
                )
            """)
            
            # Version diffs table - stores computed differences
            conn.execute("""
                CREATE TABLE IF NOT EXISTS version_diffs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    arxiv_id TEXT NOT NULL,
                    old_version TEXT NOT NULL,
                    new_version TEXT NOT NULL,
                    change_types TEXT NOT NULL,
                    severity INTEGER NOT NULL,
                    title_diff TEXT,
                    abstract_diff TEXT,
                    author_changes TEXT,
                    category_changes TEXT,
                    content_diff TEXT,
                    similarity_score REAL DEFAULT 1.0,
                    change_summary TEXT,
                    detected_at TEXT NOT NULL,
                    processed INTEGER DEFAULT 0,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Current versions table - tracks the latest version for each paper
            conn.execute("""
                CREATE TABLE IF NOT EXISTS current_versions (
                    arxiv_id TEXT PRIMARY KEY,
                    current_version TEXT NOT NULL,
                    previous_version TEXT,
                    last_update_date TEXT NOT NULL,
                    total_versions INTEGER DEFAULT 1,
                    has_pending_updates INTEGER DEFAULT 0,
                    embedding_needs_update INTEGER DEFAULT 0,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Change statistics table - for analysis and reporting
            conn.execute("""
                CREATE TABLE IF NOT EXISTS change_statistics (
                    date TEXT NOT NULL,
                    change_type TEXT NOT NULL,
                    count INTEGER DEFAULT 1,
                    PRIMARY KEY (date, change_type)
                )
            """)
            
            # Create indexes for better performance
            indexes = [
                "CREATE INDEX IF NOT EXISTS idx_paper_versions_arxiv_id ON paper_versions(arxiv_id)",
                "CREATE INDEX IF NOT EXISTS idx_paper_versions_version ON paper_versions(version)",
                "CREATE INDEX IF NOT EXISTS idx_paper_versions_updated_date ON paper_versions(updated_date)",
                "CREATE INDEX IF NOT EXISTS idx_version_diffs_arxiv_id ON version_diffs(arxiv_id)",
                "CREATE INDEX IF NOT EXISTS idx_version_diffs_detected_at ON version_diffs(detected_at)",
                "CREATE INDEX IF NOT EXISTS idx_current_versions_last_update ON current_versions(last_update_date)",
                "CREATE INDEX IF NOT EXISTS idx_current_versions_pending ON current_versions(has_pending_updates)"
            ]
            
            for index_sql in indexes:
                conn.execute(index_sql)
            
            conn.commit()
        
        logger.info("Version tracking database initialized")
    
    def add_paper_version(self, paper: ArxivPaper, full_text: str = None) -> bool:
        """Add a new paper version to tracking
        
        Args:
            paper: ArxivPaper object
            full_text: Optional full text content
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Extract version from paper
            version = self._extract_version_from_paper(paper)
            
            # Calculate content hashes
            content_hash = self._calculate_content_hash(paper, full_text)
            metadata_hash = self._calculate_metadata_hash(paper)
            
            # Create version record
            version_record = PaperVersionRecord(
                arxiv_id=paper.arxiv_id,
                version=version,
                title=paper.title,
                abstract=paper.abstract,
                authors=paper.authors,
                categories=paper.categories,
                published_date=paper.published_date,
                updated_date=paper.updated_date,
                pdf_url=paper.pdf_url,
                abs_url=paper.abs_url,
                content_hash=content_hash,
                metadata_hash=metadata_hash,
                full_text=full_text,
                created_at=datetime.now()
            )
            
            # Store in database
            with sqlite3.connect(self.version_db_path) as conn:
                # Insert version record
                conn.execute("""
                    INSERT OR REPLACE INTO paper_versions 
                    (arxiv_id, version, title, abstract, authors, categories, 
                     published_date, updated_date, pdf_url, abs_url, 
                     content_hash, metadata_hash, full_text, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    version_record.arxiv_id, version_record.version,
                    version_record.title, version_record.abstract,
                    json.dumps(version_record.authors), json.dumps(version_record.categories),
                    version_record.published_date.isoformat(), version_record.updated_date.isoformat(),
                    version_record.pdf_url, version_record.abs_url,
                    version_record.content_hash, version_record.metadata_hash,
                    version_record.full_text, version_record.created_at.isoformat()
                ))
                
                # Update current version tracking
                self._update_current_version(conn, paper.arxiv_id, version)
                
                conn.commit()
            
            logger.info(f"Added version {version} for paper {paper.arxiv_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error adding paper version {paper.arxiv_id}: {e}")
            return False
    
    def detect_version_changes(self, paper: ArxivPaper, full_text: str = None) -> Optional[VersionDiff]:
        """Detect changes between current and stored version
        
        Args:
            paper: New version of the paper
            full_text: Optional full text content
            
        Returns:
            VersionDiff object if changes detected, None otherwise
        """
        try:
            current_version = self._extract_version_from_paper(paper)
            
            # Get previous version from database
            previous_record = self.get_latest_version(paper.arxiv_id)
            
            if not previous_record:
                # First version - no changes to detect
                return None
            
            # Skip if same version
            if previous_record.version == current_version:
                return None
            
            logger.info(f"Detecting changes: {paper.arxiv_id} {previous_record.version} -> {current_version}")
            
            # Create version diff
            diff = VersionDiff(
                arxiv_id=paper.arxiv_id,
                old_version=previous_record.version,
                new_version=current_version,
                change_types=[],
                severity=ChangeSeverity.MINOR,
                detected_at=datetime.now()
            )
            
            # Detect title changes
            if paper.title != previous_record.title:
                diff.change_types.append(ChangeType.TITLE_CHANGE)
                diff.title_diff = self._generate_text_diff(previous_record.title, paper.title)
                diff.severity = max(diff.severity, ChangeSeverity.MODERATE)
            
            # Detect abstract changes
            if paper.abstract != previous_record.abstract:
                diff.change_types.append(ChangeType.ABSTRACT_CHANGE)
                diff.abstract_diff = self._generate_text_diff(previous_record.abstract, paper.abstract)
                diff.severity = max(diff.severity, ChangeSeverity.MODERATE)
            
            # Detect author changes
            if set(paper.authors) != set(previous_record.authors):
                diff.change_types.append(ChangeType.AUTHOR_CHANGE)
                diff.author_changes = self._detect_author_changes(previous_record.authors, paper.authors)
                diff.severity = max(diff.severity, ChangeSeverity.MODERATE)
            
            # Detect category changes
            if set(paper.categories) != set(previous_record.categories):
                diff.change_types.append(ChangeType.CATEGORY_CHANGE)
                diff.category_changes = self._detect_category_changes(previous_record.categories, paper.categories)
            
            # Detect content changes
            if full_text and previous_record.full_text:
                similarity = self._calculate_text_similarity(previous_record.full_text, full_text)
                diff.similarity_score = similarity
                
                if similarity < self.SIMILARITY_THRESHOLD:
                    diff.change_types.append(ChangeType.CONTENT_CHANGE)
                    diff.content_diff = self._generate_text_diff(
                        previous_record.full_text, full_text, max_lines=self.MAX_DIFF_LINES
                    )
                    
                    # Determine severity based on similarity
                    if similarity < 0.5:
                        diff.severity = ChangeSeverity.CRITICAL
                    elif similarity < 0.75:
                        diff.severity = ChangeSeverity.MAJOR
                    else:
                        diff.severity = max(diff.severity, ChangeSeverity.MODERATE)
            
            # Mark as new version
            diff.change_types.append(ChangeType.NEW_VERSION)
            
            # Generate change summary
            diff.change_summary = self._generate_change_summary(diff)
            
            # Store the diff
            self._store_version_diff(diff)
            
            return diff if diff.change_types else None
            
        except Exception as e:
            logger.error(f"Error detecting version changes for {paper.arxiv_id}: {e}")
            return None
    
    def _extract_version_from_paper(self, paper: ArxivPaper) -> str:
        """Extract version string from paper"""
        # Try to extract from PDF URL
        import re
        if paper.pdf_url:
            version_match = re.search(r'(v\d+)', paper.pdf_url)
            if version_match:
                return version_match.group(1)
        
        # Fallback: use dates to estimate version
        if paper.updated_date != paper.published_date:
            return 'v2'  # Conservative estimate
        
        return 'v1'
    
    def _calculate_content_hash(self, paper: ArxivPaper, full_text: str = None) -> str:
        """Calculate content hash for change detection"""
        content_parts = [
            paper.title,
            paper.abstract,
            full_text or ""
        ]
        content = "\n".join(content_parts)
        return hashlib.sha256(content.encode('utf-8')).hexdigest()
    
    def _calculate_metadata_hash(self, paper: ArxivPaper) -> str:
        """Calculate metadata hash for change detection"""
        metadata_parts = [
            json.dumps(sorted(paper.authors)),
            json.dumps(sorted(paper.categories)),
            paper.published_date.isoformat(),
            paper.updated_date.isoformat()
        ]
        metadata = "\n".join(metadata_parts)
        return hashlib.sha256(metadata.encode('utf-8')).hexdigest()
    
    def _generate_text_diff(self, old_text: str, new_text: str, max_lines: int = 50) -> List[str]:
        """Generate unified diff between two texts
        
        Args:
            old_text: Original text
            new_text: New text
            max_lines: Maximum lines in diff
            
        Returns:
            List of diff lines
        """
        old_lines = old_text.splitlines()
        new_lines = new_text.splitlines()
        
        diff = list(difflib.unified_diff(
            old_lines, new_lines,
            fromfile='old', tofile='new',
            lineterm=''
        ))
        
        # Limit diff size
        if len(diff) > max_lines:
            diff = diff[:max_lines] + [f"... ({len(diff) - max_lines} more lines)"]
        
        return diff
    
    def _detect_author_changes(self, old_authors: List[str], new_authors: List[str]) -> Dict[str, Any]:
        """Detect changes in author list"""
        old_set = set(old_authors)
        new_set = set(new_authors)
        
        added = list(new_set - old_set)
        removed = list(old_set - new_set)
        
        return {
            'added': added,
            'removed': removed,
            'order_changed': old_authors != new_authors and old_set == new_set
        }
    
    def _detect_category_changes(self, old_categories: List[str], new_categories: List[str]) -> Dict[str, Any]:
        """Detect changes in category list"""
        old_set = set(old_categories)
        new_set = set(new_categories)
        
        added = list(new_set - old_set)
        removed = list(old_set - new_set)
        
        return {
            'added': added,
            'removed': removed
        }
    
    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two texts using difflib"""
        try:
            return difflib.SequenceMatcher(None, text1, text2).ratio()
        except Exception:
            return 0.0
    
    def _generate_change_summary(self, diff: VersionDiff) -> str:
        """Generate human-readable summary of changes"""
        summary_parts = []
        
        if ChangeType.TITLE_CHANGE in diff.change_types:
            summary_parts.append("title modified")
        
        if ChangeType.ABSTRACT_CHANGE in diff.change_types:
            summary_parts.append("abstract updated")
        
        if ChangeType.AUTHOR_CHANGE in diff.change_types:
            if diff.author_changes:
                added = len(diff.author_changes.get('added', []))
                removed = len(diff.author_changes.get('removed', []))
                if added > 0:
                    summary_parts.append(f"{added} authors added")
                if removed > 0:
                    summary_parts.append(f"{removed} authors removed")
        
        if ChangeType.CATEGORY_CHANGE in diff.change_types:
            summary_parts.append("categories updated")
        
        if ChangeType.CONTENT_CHANGE in diff.change_types:
            similarity_pct = int(diff.similarity_score * 100)
            summary_parts.append(f"content changes ({similarity_pct}% similarity)")
        
        if not summary_parts:
            summary_parts.append("new version")
        
        return "; ".join(summary_parts)
    
    def _store_version_diff(self, diff: VersionDiff):
        """Store version diff in database"""
        try:
            with sqlite3.connect(self.version_db_path) as conn:
                conn.execute("""
                    INSERT INTO version_diffs 
                    (arxiv_id, old_version, new_version, change_types, severity, 
                     title_diff, abstract_diff, author_changes, category_changes, 
                     content_diff, similarity_score, change_summary, detected_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    diff.arxiv_id, diff.old_version, diff.new_version,
                    json.dumps([ct.value for ct in diff.change_types]), diff.severity.value,
                    json.dumps(diff.title_diff) if diff.title_diff else None,
                    json.dumps(diff.abstract_diff) if diff.abstract_diff else None,
                    json.dumps(diff.author_changes) if diff.author_changes else None,
                    json.dumps(diff.category_changes) if diff.category_changes else None,
                    json.dumps(diff.content_diff) if diff.content_diff else None,
                    diff.similarity_score, diff.change_summary, diff.detected_at.isoformat()
                ))
                
                # Update change statistics
                date_str = diff.detected_at.date().isoformat()
                for change_type in diff.change_types:
                    conn.execute("""
                        INSERT OR REPLACE INTO change_statistics (date, change_type, count)
                        VALUES (?, ?, COALESCE((SELECT count FROM change_statistics 
                                              WHERE date = ? AND change_type = ?), 0) + 1)
                    """, (date_str, change_type.value, date_str, change_type.value))
                
                conn.commit()
                
        except Exception as e:
            logger.error(f"Error storing version diff: {e}")
    
    def _update_current_version(self, conn, arxiv_id: str, new_version: str):
        """Update current version tracking"""
        # Get current version info
        cursor = conn.execute(
            "SELECT current_version, total_versions FROM current_versions WHERE arxiv_id = ?",
            (arxiv_id,)
        )
        result = cursor.fetchone()
        
        if result:
            previous_version, total_versions = result
            conn.execute("""
                UPDATE current_versions 
                SET previous_version = ?, current_version = ?, total_versions = ?, 
                    last_update_date = ?, has_pending_updates = 1, 
                    embedding_needs_update = 1, updated_at = ?
                WHERE arxiv_id = ?
            """, (
                previous_version, new_version, total_versions + 1,
                datetime.now().isoformat(), datetime.now().isoformat(), arxiv_id
            ))
        else:
            conn.execute("""
                INSERT INTO current_versions 
                (arxiv_id, current_version, last_update_date, total_versions, 
                 has_pending_updates, embedding_needs_update)
                VALUES (?, ?, ?, 1, 1, 1)
            """, (arxiv_id, new_version, datetime.now().isoformat()))
    
    def get_latest_version(self, arxiv_id: str) -> Optional[PaperVersionRecord]:
        """Get the latest version record for a paper
        
        Args:
            arxiv_id: ArXiv paper ID
            
        Returns:
            PaperVersionRecord or None if not found
        """
        try:
            with sqlite3.connect(self.version_db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute("""
                    SELECT * FROM paper_versions 
                    WHERE arxiv_id = ? 
                    ORDER BY updated_date DESC, version DESC 
                    LIMIT 1
                """, (arxiv_id,))
                
                row = cursor.fetchone()
                if not row:
                    return None
                
                # Convert row to PaperVersionRecord
                data = dict(row)
                data['authors'] = json.loads(data['authors'])
                data['categories'] = json.loads(data['categories'])
                data['published_date'] = datetime.fromisoformat(data['published_date'])
                data['updated_date'] = datetime.fromisoformat(data['updated_date'])
                data['embedding_updated'] = bool(data['embedding_updated'])
                if data['created_at']:
                    data['created_at'] = datetime.fromisoformat(data['created_at'])
                
                # Remove database-specific fields
                data.pop('id', None)
                
                return PaperVersionRecord(**data)
                
        except Exception as e:
            logger.error(f"Error getting latest version for {arxiv_id}: {e}")
            return None
    
    def get_version_history(self, arxiv_id: str) -> List[PaperVersionRecord]:
        """Get all version records for a paper
        
        Args:
            arxiv_id: ArXiv paper ID
            
        Returns:
            List of PaperVersionRecord objects, newest first
        """
        versions = []
        
        try:
            with sqlite3.connect(self.version_db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute("""
                    SELECT * FROM paper_versions 
                    WHERE arxiv_id = ? 
                    ORDER BY updated_date DESC, version DESC
                """, (arxiv_id,))
                
                for row in cursor.fetchall():
                    data = dict(row)
                    data['authors'] = json.loads(data['authors'])
                    data['categories'] = json.loads(data['categories'])
                    data['published_date'] = datetime.fromisoformat(data['published_date'])
                    data['updated_date'] = datetime.fromisoformat(data['updated_date'])
                    data['embedding_updated'] = bool(data['embedding_updated'])
                    if data['created_at']:
                        data['created_at'] = datetime.fromisoformat(data['created_at'])
                    
                    data.pop('id', None)
                    versions.append(PaperVersionRecord(**data))
                
        except Exception as e:
            logger.error(f"Error getting version history for {arxiv_id}: {e}")
        
        return versions
    
    def get_version_diffs(self, arxiv_id: str) -> List[VersionDiff]:
        """Get all version diffs for a paper
        
        Args:
            arxiv_id: ArXiv paper ID
            
        Returns:
            List of VersionDiff objects
        """
        diffs = []
        
        try:
            with sqlite3.connect(self.version_db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute("""
                    SELECT * FROM version_diffs 
                    WHERE arxiv_id = ? 
                    ORDER BY detected_at DESC
                """, (arxiv_id,))
                
                for row in cursor.fetchall():
                    data = dict(row)
                    
                    # Parse JSON fields
                    data['change_types'] = [ChangeType(ct) for ct in json.loads(data['change_types'])]
                    data['severity'] = ChangeSeverity(data['severity'])
                    data['detected_at'] = datetime.fromisoformat(data['detected_at'])
                    
                    if data['title_diff']:
                        data['title_diff'] = json.loads(data['title_diff'])
                    if data['abstract_diff']:
                        data['abstract_diff'] = json.loads(data['abstract_diff'])
                    if data['author_changes']:
                        data['author_changes'] = json.loads(data['author_changes'])
                    if data['category_changes']:
                        data['category_changes'] = json.loads(data['category_changes'])
                    if data['content_diff']:
                        data['content_diff'] = json.loads(data['content_diff'])
                    
                    # Remove database fields
                    for field in ['id', 'processed', 'created_at']:
                        data.pop(field, None)
                    
                    diffs.append(VersionDiff(**data))
                    
        except Exception as e:
            logger.error(f"Error getting version diffs for {arxiv_id}: {e}")
        
        return diffs
    
    def get_papers_needing_update(self, limit: int = 100) -> List[str]:
        """Get list of papers that need embedding updates
        
        Args:
            limit: Maximum number of papers to return
            
        Returns:
            List of arxiv_ids that need updates
        """
        try:
            with sqlite3.connect(self.version_db_path) as conn:
                cursor = conn.execute("""
                    SELECT arxiv_id FROM current_versions 
                    WHERE embedding_needs_update = 1 
                    ORDER BY last_update_date DESC 
                    LIMIT ?
                """, (limit,))
                
                return [row[0] for row in cursor.fetchall()]
                
        except Exception as e:
            logger.error(f"Error getting papers needing update: {e}")
            return []
    
    def mark_embedding_updated(self, arxiv_id: str, version: str = None):
        """Mark that embeddings have been updated for a paper version
        
        Args:
            arxiv_id: ArXiv paper ID
            version: Specific version (optional)
        """
        try:
            with sqlite3.connect(self.version_db_path) as conn:
                # Update paper versions table
                if version:
                    conn.execute("""
                        UPDATE paper_versions 
                        SET embedding_updated = 1 
                        WHERE arxiv_id = ? AND version = ?
                    """, (arxiv_id, version))
                else:
                    conn.execute("""
                        UPDATE paper_versions 
                        SET embedding_updated = 1 
                        WHERE arxiv_id = ?
                    """, (arxiv_id,))
                
                # Update current versions table
                conn.execute("""
                    UPDATE current_versions 
                    SET embedding_needs_update = 0, has_pending_updates = 0, updated_at = ?
                    WHERE arxiv_id = ?
                """, (datetime.now().isoformat(), arxiv_id))
                
                conn.commit()
                logger.info(f"Marked embeddings updated for {arxiv_id}")
                
        except Exception as e:
            logger.error(f"Error marking embedding updated for {arxiv_id}: {e}")
    
    def get_change_statistics(self, 
                            start_date: datetime = None, 
                            end_date: datetime = None) -> Dict[str, Any]:
        """Get statistics about detected changes
        
        Args:
            start_date: Start date for statistics
            end_date: End date for statistics
            
        Returns:
            Dictionary with change statistics
        """
        try:
            with sqlite3.connect(self.version_db_path) as conn:
                # Base query
                where_clause = ""
                params = []
                
                if start_date:
                    where_clause += " WHERE date >= ?"
                    params.append(start_date.date().isoformat())
                
                if end_date:
                    if where_clause:
                        where_clause += " AND date <= ?"
                    else:
                        where_clause += " WHERE date <= ?"
                    params.append(end_date.date().isoformat())
                
                # Get change type statistics
                cursor = conn.execute(f"""
                    SELECT change_type, SUM(count) as total_count
                    FROM change_statistics
                    {where_clause}
                    GROUP BY change_type
                    ORDER BY total_count DESC
                """, params)
                
                change_types = {row[0]: row[1] for row in cursor.fetchall()}
                
                # Get daily statistics
                cursor = conn.execute(f"""
                    SELECT date, SUM(count) as daily_total
                    FROM change_statistics
                    {where_clause}
                    GROUP BY date
                    ORDER BY date DESC
                    LIMIT 30
                """, params)
                
                daily_stats = {row[0]: row[1] for row in cursor.fetchall()}
                
                # Get severity distribution
                severity_where = where_clause.replace("date", "DATE(detected_at)")
                cursor = conn.execute(f"""
                    SELECT severity, COUNT(*) as count
                    FROM version_diffs
                    {severity_where}
                    GROUP BY severity
                """, params)
                
                severity_dist = {row[0]: row[1] for row in cursor.fetchall()}
                
                return {
                    'change_types': change_types,
                    'daily_statistics': daily_stats,
                    'severity_distribution': severity_dist,
                    'total_changes': sum(change_types.values()),
                    'date_range': {
                        'start': start_date.isoformat() if start_date else None,
                        'end': end_date.isoformat() if end_date else None
                    }
                }
                
        except Exception as e:
            logger.error(f"Error getting change statistics: {e}")
            return {}
    
    def cleanup_old_versions(self, 
                           keep_versions: int = 5, 
                           keep_days: int = 365) -> Tuple[int, int]:
        """Clean up old version records
        
        Args:
            keep_versions: Number of recent versions to keep per paper
            keep_days: Number of days of history to keep
            
        Returns:
            Tuple of (versions_deleted, diffs_deleted)
        """
        try:
            cutoff_date = datetime.now() - timedelta(days=keep_days)
            
            with sqlite3.connect(self.version_db_path) as conn:
                # Delete old version diffs
                cursor = conn.execute("""
                    DELETE FROM version_diffs 
                    WHERE detected_at < ?
                """, (cutoff_date.isoformat(),))
                diffs_deleted = cursor.rowcount
                
                # For each paper, keep only the most recent versions
                cursor = conn.execute("SELECT DISTINCT arxiv_id FROM paper_versions")
                arxiv_ids = [row[0] for row in cursor.fetchall()]
                
                versions_deleted = 0
                for arxiv_id in arxiv_ids:
                    # Get versions to delete (older than keep_versions)
                    cursor = conn.execute("""
                        SELECT id FROM paper_versions 
                        WHERE arxiv_id = ? 
                        ORDER BY updated_date DESC, version DESC 
                        LIMIT -1 OFFSET ?
                    """, (arxiv_id, keep_versions))
                    
                    old_version_ids = [row[0] for row in cursor.fetchall()]
                    
                    if old_version_ids:
                        placeholders = ','.join(['?'] * len(old_version_ids))
                        cursor = conn.execute(f"""
                            DELETE FROM paper_versions 
                            WHERE id IN ({placeholders})
                        """, old_version_ids)
                        versions_deleted += cursor.rowcount
                
                # Clean up change statistics
                conn.execute("""
                    DELETE FROM change_statistics 
                    WHERE date < ?
                """, (cutoff_date.date().isoformat(),))
                
                conn.commit()
                
                logger.info(f"Cleanup completed: {versions_deleted} versions, {diffs_deleted} diffs deleted")
                return versions_deleted, diffs_deleted
                
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")
            return 0, 0


def main():
    """CLI interface for version manager"""
    import argparse
    
    parser = argparse.ArgumentParser(description="ArXiv Version Manager")
    parser.add_argument("--paper-id", help="ArXiv paper ID to analyze")
    parser.add_argument("--history", action="store_true", help="Show version history")
    parser.add_argument("--diffs", action="store_true", help="Show version diffs")
    parser.add_argument("--stats", action="store_true", help="Show change statistics")
    parser.add_argument("--needs-update", action="store_true", help="List papers needing updates")
    parser.add_argument("--cleanup", action="store_true", help="Clean up old versions")
    parser.add_argument("--days", type=int, default=30, help="Days for statistics or cleanup")
    
    args = parser.parse_args()
    
    manager = VersionManager()
    
    if args.stats:
        end_date = datetime.now()
        start_date = end_date - timedelta(days=args.days)
        stats = manager.get_change_statistics(start_date, end_date)
        
        print(f"\n=== Change Statistics (Last {args.days} days) ===")
        print(f"Total changes: {stats.get('total_changes', 0)}")
        
        print("\nChange types:")
        for change_type, count in stats.get('change_types', {}).items():
            print(f"  {change_type}: {count}")
        
        print("\nSeverity distribution:")
        for severity, count in stats.get('severity_distribution', {}).items():
            print(f"  {ChangeSeverity(severity).name}: {count}")
    
    elif args.needs_update:
        papers = manager.get_papers_needing_update(50)
        print(f"\n=== Papers Needing Updates ({len(papers)}) ===")
        for paper_id in papers:
            print(f"- {paper_id}")
    
    elif args.cleanup:
        versions_deleted, diffs_deleted = manager.cleanup_old_versions(keep_days=args.days)
        print(f"Cleaned up {versions_deleted} versions and {diffs_deleted} diffs")
    
    elif args.paper_id:
        if args.history:
            versions = manager.get_version_history(args.paper_id)
            print(f"\n=== Version History for {args.paper_id} ===")
            for version in versions:
                print(f"Version {version.version}: {version.title[:60]}...")
                print(f"  Updated: {version.updated_date}")
                print(f"  Authors: {len(version.authors)} authors")
                print()
        
        if args.diffs:
            diffs = manager.get_version_diffs(args.paper_id)
            print(f"\n=== Version Diffs for {args.paper_id} ===")
            for diff in diffs:
                print(f"{diff.old_version} -> {diff.new_version}: {diff.change_summary}")
                print(f"  Severity: {diff.severity.name}")
                print(f"  Changes: {[ct.value for ct in diff.change_types]}")
                if diff.similarity_score < 1.0:
                    print(f"  Similarity: {diff.similarity_score:.2f}")
                print()
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()