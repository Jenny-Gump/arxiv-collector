"""
Yandex.Disk Storage Integration for ArXiv Collector
Handles image upload and management on Yandex.Disk cloud storage
"""

import os
import json
import logging
import hashlib
import requests
from typing import Optional, Dict, Any, List, Tuple
from pathlib import Path
from datetime import datetime
import time

logger = logging.getLogger(__name__)


class YandexDiskStorage:
    """
    Manages image storage on Yandex.Disk cloud service
    Provides backup storage and public sharing capabilities
    """
    
    def __init__(self, access_token: str, base_folder: str = "/ArxivCollector"):
        """
        Initialize Yandex.Disk storage client
        
        Args:
            access_token: OAuth access token for Yandex.Disk API
            base_folder: Base folder path on Yandex.Disk
        """
        self.access_token = access_token
        self.base_folder = base_folder.rstrip('/')
        self.api_base_url = "https://cloud-api.yandex.net/v1/disk"
        
        # Session for API requests
        self.session = requests.Session()
        self.session.headers.update({
            'Authorization': f'OAuth {self.access_token}',
            'Accept': 'application/json',
            'Content-Type': 'application/json'
        })
        
        # Create folder structure
        self._initialize_folders()
    
    def _initialize_folders(self):
        """Create the base folder structure on Yandex.Disk"""
        try:
            # Check and create base folder
            self.create_folder(self.base_folder)
            
            # Create category subfolders
            categories = ['figures', 'tables', 'equations', 'diagrams', 'plots', 'other']
            for category in categories:
                folder_path = f"{self.base_folder}/{category}"
                self.create_folder(folder_path)
            
            logger.info(f"✅ Initialized Yandex.Disk folder structure at {self.base_folder}")
            
        except Exception as e:
            logger.error(f"Failed to initialize Yandex.Disk folders: {e}")
    
    def create_folder(self, path: str) -> bool:
        """
        Create a folder on Yandex.Disk
        
        Args:
            path: Folder path on Yandex.Disk
            
        Returns:
            True if created or already exists, False on error
        """
        try:
            # Check if folder exists
            check_url = f"{self.api_base_url}/resources"
            check_params = {'path': path}
            
            response = self.session.get(check_url, params=check_params)
            
            if response.status_code == 200:
                # Folder already exists
                return True
            elif response.status_code == 404:
                # Create the folder
                create_url = f"{self.api_base_url}/resources"
                create_params = {'path': path}
                
                response = self.session.put(create_url, params=create_params)
                
                if response.status_code == 201:
                    logger.debug(f"Created folder: {path}")
                    return True
                else:
                    logger.error(f"Failed to create folder {path}: {response.text}")
                    return False
            else:
                logger.error(f"Error checking folder {path}: {response.text}")
                return False
                
        except Exception as e:
            logger.error(f"Exception creating folder {path}: {e}")
            return False
    
    def upload_image(self, local_path: Path, remote_name: str, 
                    category: str = "other", 
                    make_public: bool = True) -> Optional[Dict[str, str]]:
        """
        Upload an image to Yandex.Disk
        
        Args:
            local_path: Path to local image file  
            remote_name: Name for the file on Yandex.Disk
            category: Category folder (figures, tables, etc.)
            make_public: Whether to create a public link
            
        Returns:
            Dict with remote_path and public_url, or None on failure
        """
        try:
            # Ensure category folder exists
            category_folder = f"{self.base_folder}/{category}"
            self.create_folder(category_folder)
            
            # Construct remote path
            remote_path = f"{self.base_folder}/{category}/{remote_name}"
            
            # Get upload URL - для загрузки НОВОГО файла
            upload_url_endpoint = f"{self.api_base_url}/resources/upload"
            params = {
                'path': remote_path,
                'overwrite': 'true'  # Перезаписать если уже существует
            }
            
            # GET запрос для получения URL загрузки
            response = self.session.get(upload_url_endpoint, params=params)
            
            if response.status_code != 200:
                logger.error(f"Failed to get upload URL: {response.text}")
                return None
            
            upload_data = response.json()
            upload_url = upload_data.get('href')
            
            if not upload_url:
                logger.error("No upload URL received")
                return None
            
            # Upload the file
            with open(local_path, 'rb') as f:
                upload_response = requests.put(upload_url, data=f)
            
            if upload_response.status_code not in [200, 201]:
                logger.error(f"Failed to upload file: {upload_response.status_code}")
                return None
            
            result = {'remote_path': remote_path}
            
            # Make public if requested
            if make_public:
                public_url = self.make_public(remote_path)
                if public_url:
                    result['public_url'] = public_url
            
            logger.info(f"✅ Uploaded {local_path.name} to Yandex.Disk: {remote_path}")
            return result
            
        except Exception as e:
            logger.error(f"Failed to upload image to Yandex.Disk: {e}")
            return None
    
    def upload_image_data(self, image_data: bytes, remote_name: str,
                         category: str = "other",
                         make_public: bool = True,
                         arxiv_id: str = None) -> Optional[Dict[str, str]]:
        """
        Upload image data directly to Yandex.Disk (without local file)
        
        Args:
            image_data: Binary image data
            remote_name: Name for the file on Yandex.Disk
            category: Category folder (figures, tables, etc.)
            make_public: Whether to create a public link
            arxiv_id: ArXiv ID for organizing by paper
            
        Returns:
            Dict with remote_path and public_url, or None on failure
        """
        try:
            # Use new structure if arxiv_id provided
            if arxiv_id:
                # Store by paper
                paper_folder = f"{self.base_folder}/by_paper/{arxiv_id}"
                self.create_folder(paper_folder)
                remote_path = f"{paper_folder}/{remote_name}"
                
                # Also create hash folder for quick access
                hash_prefix = remote_name[:2] if len(remote_name) >= 2 else "00"
                hash_folder = f"{self.base_folder}/by_hash/{hash_prefix}"
                self.create_folder(hash_folder)
            else:
                # Fallback to old structure
                category_folder = f"{self.base_folder}/{category}"
                self.create_folder(category_folder)
                remote_path = f"{self.base_folder}/{category}/{remote_name}"
            
            # Get upload URL
            upload_url_endpoint = f"{self.api_base_url}/resources/upload"
            params = {
                'path': remote_path,
                'overwrite': 'true'
            }
            
            response = self.session.get(upload_url_endpoint, params=params)
            
            if response.status_code != 200:
                logger.error(f"Failed to get upload URL for data: {response.text}")
                return None
            
            upload_data = response.json()
            upload_url = upload_data.get('href')
            
            if not upload_url:
                logger.error("No upload URL received for data")
                return None
            
            # Upload the data directly
            upload_response = requests.put(upload_url, data=image_data)
            
            if upload_response.status_code not in [200, 201]:
                logger.error(f"Failed to upload data: {upload_response.status_code}")
                return None
            
            result = {'remote_path': remote_path}
            
            # Make public if requested
            if make_public:
                public_url = self.make_public(remote_path)
                if public_url:
                    result['public_url'] = public_url
            
            logger.info(f"✅ Uploaded image data to Yandex.Disk: {remote_path}")
            return result
            
        except Exception as e:
            logger.error(f"Failed to upload image data to Yandex.Disk: {e}")
            return None
    
    def make_public(self, path: str, max_retries: int = 3) -> Optional[str]:
        """
        Make a file publicly accessible and get its public URL with retry logic
        
        Args:
            path: File path on Yandex.Disk
            max_retries: Maximum number of retry attempts
            
        Returns:
            Public URL or None on failure
        """
        import time
        
        # Exponential backoff delays (in seconds)
        retry_delays = [1, 2, 4]
        
        for attempt in range(max_retries):
            try:
                # Publish the resource
                publish_url = f"{self.api_base_url}/resources/publish"
                params = {'path': path}
                
                response = self.session.put(publish_url, params=params)
                
                # Check if already published
                if response.status_code == 208:  # Already published
                    logger.debug(f"Resource already published: {path}")
                elif response.status_code == 200:
                    logger.debug(f"Successfully published: {path}")
                elif response.status_code in [500, 502, 503, 504]:  # Server errors - retry
                    if attempt < max_retries - 1:
                        delay = retry_delays[min(attempt, len(retry_delays) - 1)]
                        logger.warning(f"Server error {response.status_code} publishing {path}, retrying in {delay}s (attempt {attempt + 1}/{max_retries})")
                        time.sleep(delay)
                        continue
                    else:
                        logger.error(f"Failed to publish after {max_retries} attempts: {response.text}")
                        return None
                elif response.status_code not in [200, 208]:
                    logger.error(f"Failed to publish resource (status {response.status_code}): {response.text}")
                    return None
                
                # Get public URL
                public_info_url = f"{self.api_base_url}/resources"
                params = {'path': path, 'fields': 'public_url'}
                
                response = self.session.get(public_info_url, params=params)
                
                if response.status_code == 200:
                    data = response.json()
                    public_url = data.get('public_url')
                    
                    if public_url:
                        logger.debug(f"Public URL created: {public_url}")
                        return public_url
                    else:
                        # Sometimes the URL isn't available immediately
                        if attempt < max_retries - 1:
                            time.sleep(1)
                            continue
                        
                return None
                
            except requests.exceptions.RequestException as e:
                if attempt < max_retries - 1:
                    delay = retry_delays[min(attempt, len(retry_delays) - 1)]
                    logger.warning(f"Network error making file public, retrying in {delay}s: {e}")
                    time.sleep(delay)
                    continue
                else:
                    logger.error(f"Failed to make file public after {max_retries} attempts: {e}")
                    return None
            except Exception as e:
                logger.error(f"Unexpected error making file public: {e}")
                return None
        
        return None
    
    def check_exists(self, path: str) -> bool:
        """
        Check if a file exists on Yandex.Disk
        
        Args:
            path: File path on Yandex.Disk
            
        Returns:
            True if exists, False otherwise
        """
        try:
            check_url = f"{self.api_base_url}/resources"
            params = {'path': path}
            
            response = self.session.get(check_url, params=params)
            return response.status_code == 200
            
        except Exception as e:
            logger.error(f"Failed to check file existence: {e}")
            return False
    
    def get_file_info(self, path: str) -> Optional[Dict[str, Any]]:
        """
        Get information about a file on Yandex.Disk
        
        Args:
            path: File path on Yandex.Disk
            
        Returns:
            File metadata dict or None
        """
        try:
            info_url = f"{self.api_base_url}/resources"
            params = {'path': path}
            
            response = self.session.get(info_url, params=params)
            
            if response.status_code == 200:
                return response.json()
            
            return None
            
        except Exception as e:
            logger.error(f"Failed to get file info: {e}")
            return None
    
    def delete_file(self, path: str, permanently: bool = False) -> bool:
        """
        Delete a file from Yandex.Disk
        
        Args:
            path: File path on Yandex.Disk
            permanently: Whether to skip trash and delete permanently
            
        Returns:
            True if deleted, False otherwise
        """
        try:
            delete_url = f"{self.api_base_url}/resources"
            params = {
                'path': path,
                'permanently': str(permanently).lower()
            }
            
            response = self.session.delete(delete_url, params=params)
            
            if response.status_code in [202, 204]:  # Accepted or No Content
                logger.info(f"Deleted file: {path}")
                return True
            
            logger.error(f"Failed to delete file: {response.text}")
            return False
            
        except Exception as e:
            logger.error(f"Failed to delete file: {e}")
            return False
    
    def get_quota_info(self) -> Optional[Dict[str, int]]:
        """
        Get disk quota information
        
        Returns:
            Dict with total_space and used_space in bytes
        """
        try:
            quota_url = f"{self.api_base_url}"
            response = self.session.get(quota_url)
            
            if response.status_code == 200:
                data = response.json()
                return {
                    'total_space': data.get('total_space', 0),
                    'used_space': data.get('used_space', 0),
                    'free_space': data.get('total_space', 0) - data.get('used_space', 0)
                }
            
            return None
            
        except Exception as e:
            logger.error(f"Failed to get quota info: {e}")
            return None
    
    def batch_upload(self, files: List[Tuple[Path, str, str]], 
                    max_workers: int = 3) -> List[Dict[str, str]]:
        """
        Upload multiple files in parallel
        
        Args:
            files: List of (local_path, remote_name, category) tuples
            max_workers: Maximum parallel uploads
            
        Returns:
            List of upload results
        """
        results = []
        
        for local_path, remote_name, category in files:
            # Small delay to avoid rate limiting
            time.sleep(0.5)
            
            result = self.upload_image(local_path, remote_name, category)
            if result:
                results.append(result)
        
        return results


# Example usage and testing
if __name__ == "__main__":
    import sys
    
    # Test with the provided access token
    test_token = os.getenv("YANDEX_DISK_TOKEN")
    
    if not test_token:
        print("❌ Please set YANDEX_DISK_TOKEN environment variable")
        sys.exit(1)
    
    # Initialize storage
    storage = YandexDiskStorage(
        access_token=test_token,
        base_folder="/ArxivCollector"
    )
    
    # Check quota
    quota = storage.get_quota_info()
    if quota:
        free_gb = quota['free_space'] / (1024**3)
        used_gb = quota['used_space'] / (1024**3)
        print(f"📊 Disk usage: {used_gb:.2f} GB used, {free_gb:.2f} GB free")
    
    # Test folder creation
    test_folder = "/ArxivCollector/test"
    if storage.create_folder(test_folder):
        print(f"✅ Test folder created: {test_folder}")
    
    print("✅ Yandex.Disk storage initialized successfully!")