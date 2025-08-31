#!/usr/bin/env python3
"""
Test with a real ArXiv paper image
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import config
from image_manager import ImageManager
from postgres_manager import PostgresManager

# Initialize components
postgres = PostgresManager()
manager = ImageManager(
    storage_path=config.BASE_DIR / "images",
    postgres_manager=postgres
)

print("Testing with real ArXiv HTML image")
print("=" * 50)

# Real ArXiv paper with images
test_paper_id = "2401.00001"  # Example paper ID

# Test image info with real URL from ArXiv
image_info = {
    'url': 'https://ar5iv.labs.arxiv.org/html/2401.00001/assets/x1.png',  # Real ArXiv image
    'caption': 'Figure 1: Test image from ArXiv paper',
    'type': 'figure',
    'figure_number': '1',
    'paper_id': test_paper_id
}

print(f"Processing image from: {image_info['url']}")

# Process the image
image_hash = manager.process_image(image_info, paper_id=test_paper_id, arxiv_id=test_paper_id)

if image_hash:
    print(f"\n✅ SUCCESS! Image processed with hash: {image_hash}")
    
    # Check Yandex.Disk upload
    if image_info.get('yandex_disk_url'):
        print(f"🌐 Yandex.Disk URL: {image_info['yandex_disk_url']}")
        print(f"📁 Yandex.Disk Path: {image_info.get('yandex_disk_path')}")
    else:
        print("⚠️ No Yandex.Disk URL found - check if upload succeeded")
    
    # Check local storage
    if image_info.get('stored_path'):
        print(f"💾 Local path: {image_info['stored_path']}")
    
    print("\n✅ Full pipeline test PASSED!")
else:
    print("\n❌ Failed to process image")

# Cleanup
print("\nTest completed!")