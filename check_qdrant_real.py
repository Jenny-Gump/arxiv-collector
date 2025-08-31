#!/usr/bin/env python3
"""
Check REAL Qdrant usage - what's actually taking space
"""

import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv()

def check_real_usage():
    """Check what's really in Qdrant"""
    
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    
    print(f"🔌 Connecting to Qdrant Cloud...")
    print(f"   Cluster: {qdrant_url.split('.')[0].split('/')[-1]}")
    
    client = QdrantClient(
        url=qdrant_url,
        api_key=qdrant_api_key
    )
    
    print("\n📊 ACTUAL COLLECTIONS:")
    print("="*60)
    
    collections = client.get_collections()
    total_points = 0
    total_vectors = 0
    
    for collection in collections.collections:
        try:
            info = client.get_collection(collection.name)
            points = info.points_count
            vectors = info.vectors_count if info.vectors_count else points
            
            total_points += points
            total_vectors += vectors
            
            print(f"\n📦 {collection.name}:")
            print(f"   Points: {points}")
            print(f"   Vectors: {vectors}")
            print(f"   Status: {info.status}")
            
            # Get more details about the collection
            if points > 0:
                # Try to get some sample points
                try:
                    sample = client.scroll(
                        collection_name=collection.name,
                        limit=1,
                        with_payload=False,
                        with_vectors=False
                    )
                    print(f"   ⚠️ Collection NOT EMPTY - has data!")
                except:
                    pass
                    
        except Exception as e:
            print(f"   ❌ Error accessing {collection.name}: {e}")
    
    print("\n" + "="*60)
    print(f"TOTAL POINTS: {total_points}")
    print(f"TOTAL VECTORS: {total_vectors}")
    
    if total_points > 0:
        print(f"\n⚠️ WARNING: Collections are NOT empty!")
        print(f"Expected storage usage: ~{total_vectors * 1.5 / 1000:.1f} MB")
    else:
        print("\n✅ All collections appear empty")
        print("❌ BUT CLUSTER STILL SHOWS 572 MB USAGE!")
        print("\nPossible reasons:")
        print("1. Deleted data not yet garbage collected")
        print("2. Other collections exist that we can't see")
        print("3. Snapshots or backups taking space")
        print("4. Index files not cleaned up")
    
    # Try to get cluster info
    try:
        print("\n📊 Trying to get cluster metrics...")
        # This might not work but let's try
        cluster_info = client.get_cluster_info()
        print(f"Cluster info: {cluster_info}")
    except:
        print("Cannot get cluster metrics via API")

if __name__ == "__main__":
    check_real_usage()