"""
Configuration module for ArXiv Collector
Loads settings from .env file and provides configuration constants
"""
import os
from pathlib import Path
from dotenv import load_dotenv
import importlib

# Load environment variables from .env file
load_dotenv()

# Base directories
BASE_DIR = Path(__file__).parent.absolute()
LOGS_DIR = BASE_DIR / "logs"
DOWNLOADS_DIR = BASE_DIR / "downloads"

# Qdrant Configuration
QDRANT_URL = os.getenv("QDRANT_URL", "https://71f4f8c4-5f0e-4582-b44d-0cfb9cb0bb49.europe-west3-0.gcp.cloud.qdrant.io:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "arxiv_bge_m3")

# ArXiv API Configuration
ARXIV_BASE_URL = os.getenv("ARXIV_BASE_URL", "http://export.arxiv.org/api/query")
ARXIV_MAX_RESULTS = int(os.getenv("ARXIV_MAX_RESULTS", "100"))
ARXIV_DELAY = float(os.getenv("ARXIV_DELAY", "3.5"))  # Delay between API calls (ArXiv ToU requires ≥3 seconds)

# Logging Configuration
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = BASE_DIR / os.getenv("LOG_FILE", "logs/arxiv_collector.log")

# PDF Processing Configuration
PDF_DOWNLOAD_DIR = BASE_DIR / os.getenv("PDF_DOWNLOAD_DIR", "downloads/")
PDF_MAX_SIZE_MB = int(os.getenv("PDF_MAX_SIZE_MB", "50"))

# LLM APIs removed - using rule-based topic extraction
# GEMINI_API_KEY = Removed, using rule-based extraction
# DEEPSEEK_API_KEY = Removed, not needed

# Firecrawl Configuration for PDF to Markdown conversion
FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY", "")
FIRECRAWL_BASE_URL = os.getenv("FIRECRAWL_BASE_URL", "https://api.firecrawl.dev/v2")
FIRECRAWL_MAX_PAGES = int(os.getenv("FIRECRAWL_MAX_PAGES", "100"))  # Max pages per PDF (cost control)
FIRECRAWL_RETRY_ATTEMPTS = int(os.getenv("FIRECRAWL_RETRY_ATTEMPTS", "3"))
FIRECRAWL_TIMEOUT = int(os.getenv("FIRECRAWL_TIMEOUT", "300"))  # seconds
USE_FIRECRAWL = os.getenv("USE_FIRECRAWL", "false").lower() == "true"  # Feature flag

# Date Range Configuration
DEFAULT_DAYS_RANGE = 365  # Default: fetch papers from last year
MAX_DAYS_RANGE = 365      # Maximum: limit to 1 year to keep data fresh

# Search Categories (as per requirements)
ARXIV_CATEGORIES = [
    "cs.LG",   # Machine Learning
    "stat.ML", # Statistics - Machine Learning  
    "cs.AI",   # Artificial Intelligence
    "cs.CL",   # Computation and Language (NLP)
    "cs.CV",   # Computer Vision and Pattern Recognition
    "cs.DB",   # Databases
    "cs.DC",   # Distributed, Parallel, and Cluster Computing
    "cs.DS",   # Data Structures and Algorithms
    "cs.IR"    # Information Retrieval
]

# Additional categories for broader search
ARXIV_EXTENDED_CATEGORIES = [
    "cs.CL",   # Computation and Language
    "cs.CV",   # Computer Vision and Pattern Recognition
    "cs.NE",   # Neural and Evolutionary Computing
    "cs.RO",   # Robotics
    "cs.SE",   # Software Engineering
]

# Category to folder mapping for organized PDF storage
CATEGORY_FOLDER_MAPPING = {
    "cs.LG": "machine_learning",          # Machine Learning
    "stat.ML": "machine_learning",        # Statistics - Machine Learning
    "cs.AI": "ai_core",                   # Artificial Intelligence
    "cs.CL": "nlp",                       # Computation and Language (NLP)
    "cs.CV": "computer_vision",           # Computer Vision and Pattern Recognition
    "cs.DB": "databases",                 # Databases
    "cs.DC": "distributed_systems",       # Distributed, Parallel, and Cluster Computing
    "cs.DS": "algorithms",                # Data Structures and Algorithms
    "cs.IR": "information_retrieval",     # Information Retrieval
    "cs.NE": "neural_computing",          # Neural and Evolutionary Computing
    "cs.RO": "robotics",                  # Robotics
    "cs.SE": "software_engineering",      # Software Engineering
}

# PostgreSQL Configuration
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_DATABASE = os.getenv("POSTGRES_DATABASE", "arxiv_raw_data")
POSTGRES_USER = os.getenv("POSTGRES_USER", "skynet")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "")

# Yandex.Disk Configuration for Cloud Image Storage
YANDEX_DISK_TOKEN = os.getenv("YANDEX_DISK_TOKEN", "")
YANDEX_DISK_FOLDER = os.getenv("YANDEX_DISK_FOLDER", "/Приложения/arxiv")
YANDEX_DISK_PUBLIC = os.getenv("YANDEX_DISK_PUBLIC", "true").lower() == "true"
YANDEX_DISK_ENABLED = os.getenv("YANDEX_DISK_ENABLED", "true").lower() == "true"

def ensure_directories():
    """Ensure that necessary directories exist"""
    LOGS_DIR.mkdir(exist_ok=True)
    DOWNLOADS_DIR.mkdir(exist_ok=True)

def validate_config(force_reload=False):
    """
    Validate configuration settings
    
    Args:
        force_reload: If True, check .env file directly instead of environment
    """
    if force_reload:
        # Check .env file directly to ensure keys exist
        env_file = BASE_DIR / ".env"
        if not env_file.exists():
            raise ValueError(".env file not found!")
        
        # Read .env file directly
        env_content = env_file.read_text()
        
        required_keys = ["QDRANT_API_KEY", "QDRANT_URL", "FIRECRAWL_API_KEY"]
        missing_keys = []
        
        for key in required_keys:
            if f"{key}=" not in env_content or f"{key}=" not in env_content or env_content.count(f"{key}=") == 0:
                missing_keys.append(key)
            else:
                # Check if key has a value (not just KEY=)
                lines = env_content.split('\n')
                key_found = False
                for line in lines:
                    if line.strip().startswith(f"{key}="):
                        value = line.split('=', 1)[1].strip()
                        if not value:
                            missing_keys.append(key)
                        else:
                            key_found = True
                        break
                if not key_found and key not in missing_keys:
                    missing_keys.append(key)
        
        if missing_keys:
            if "FIRECRAWL_API_KEY" in missing_keys:
                raise ValueError("FIRECRAWL_API_KEY must be set in .env file - CRITICAL for PDF processing!")
            else:
                raise ValueError(f"Missing required keys in .env file: {missing_keys}")
                
        return True
    
    # Normal validation using environment variables
    current_qdrant_key = os.getenv("QDRANT_API_KEY", "")
    current_qdrant_url = os.getenv("QDRANT_URL", "")
    current_firecrawl_key = os.getenv("FIRECRAWL_API_KEY", "")
    
    if not current_qdrant_key:
        raise ValueError("QDRANT_API_KEY must be set in .env file")
    
    if not current_qdrant_url:
        raise ValueError("QDRANT_URL must be set in .env file")
    
    if not current_firecrawl_key:
        raise ValueError("FIRECRAWL_API_KEY must be set in .env file - CRITICAL for PDF processing!")
    
    return True

# Embedding and Reranking configuration
EMBEDDING_MODEL = "BAAI/bge-m3"  # BGE-M3 for 1024-dimensional dense vectors
RERANKING_ENABLED = True  # Enable/disable reranking step
RERANKING_TOP_K = 12      # Number of results after reranking
RERANKING_MODEL = "BAAI/bge-reranker-v2-m3"  # Reranker model
RERANKING_DEVICE = "auto"  # Device for reranker (auto, cpu, cuda)

# Hybrid Search Configuration
DENSE_WEIGHT = 0.6  # Weight for dense vector search
SPARSE_WEIGHT = 0.3  # Weight for sparse vector search
HYBRID_SEARCH_ENABLED = True  # Enable hybrid search (dense + sparse)

# PostgreSQL Configuration
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_DB = os.getenv("POSTGRES_DB", "arxiv_raw_data")
POSTGRES_USER = os.getenv("POSTGRES_USER", "skynet")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "")

if __name__ == "__main__":
    print("ArXiv Collector Configuration:")
    print(f"Base Directory: {BASE_DIR}")
    print(f"Logs Directory: {LOGS_DIR}")
    print(f"Downloads Directory: {DOWNLOADS_DIR}")
    print(f"Qdrant URL: {QDRANT_URL}")
    print(f"ArXiv Categories: {ARXIV_CATEGORIES}")
    
    ensure_directories()
    validate_config()
    print("✅ Configuration validated successfully!")