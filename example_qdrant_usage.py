#!/usr/bin/env python3
"""
Example usage of QdrantManager for ArXiv paper storage and retrieval
This demonstrates how to integrate Qdrant with the ArXiv collector
"""

import numpy as np
from datetime import datetime
from qdrant_manager import QdrantManager

def generate_embedding(text: str, dimension: int = 768) -> list:
    """
    Generate an embedding for text.
    In production, use a real embedding model like:
    - sentence-transformers/all-MiniLM-L6-v2 (384 dimensions)
    - sentence-transformers/all-mpnet-base-v2 (768 dimensions)
    - OpenAI text-embedding-ada-002 (1536 dimensions)
    """
    # This is a mock embedding for demonstration
    # In real usage, you would use a proper embedding model
    np.random.seed(hash(text) % 2**32)
    vector = np.random.randn(dimension)
    vector = vector / np.linalg.norm(vector)
    return vector.tolist()

def main():
    print("=" * 60)
    print("ArXiv Paper Vector Database Example")
    print("=" * 60)
    
    # Initialize Qdrant manager
    manager = QdrantManager(collection_name="arxiv_papers")
    
    # Check if collection exists, create if not
    stats = manager.get_statistics()
    if not stats.get('exists'):
        print("\n📦 Creating new collection...")
        manager.create_collection(vector_size=768)
        print("✅ Collection created")
    else:
        print(f"\n📊 Using existing collection with {stats.get('total_points', 0)} papers")
    
    # Example 1: Add a single paper
    print("\n1️⃣ Adding a single paper...")
    paper = {
        "arxiv_id": "2401.12345",
        "title": "Advanced Techniques in Large Language Model Training",
        "abstract": "This paper presents novel approaches to training large language models...",
        "authors": ["Alice Smith", "Bob Johnson"],
        "categories": ["cs.LG", "cs.AI"],
        "pdf_url": "https://arxiv.org/pdf/2401.12345.pdf",
        "abs_url": "https://arxiv.org/abs/2401.12345",
        "published_date": "2024-01-15"
    }
    
    # Generate embedding from title + abstract
    text_for_embedding = f"{paper['title']} {paper['abstract']}"
    embedding = generate_embedding(text_for_embedding)
    
    # Check if paper already exists
    if not manager.paper_exists(paper['arxiv_id']):
        success = manager.upsert_paper(
            arxiv_id=paper['arxiv_id'],
            title=paper['title'],
            abstract=paper['abstract'],
            authors=paper['authors'],
            categories=paper['categories'],
            pdf_url=paper['pdf_url'],
            abs_url=paper['abs_url'],
            published_date=paper['published_date'],
            vector=embedding
        )
        if success:
            print(f"✅ Added paper: {paper['title']}")
    else:
        print(f"ℹ️ Paper already exists: {paper['arxiv_id']}")
    
    # Example 2: Batch upload multiple papers
    print("\n2️⃣ Batch uploading multiple papers...")
    batch_papers = [
        {
            "arxiv_id": "2401.54321",
            "title": "Efficient Vector Databases for ML Applications",
            "abstract": "We explore optimizations for vector similarity search...",
            "authors": ["Charlie Davis"],
            "categories": ["cs.DB", "cs.IR"],
            "pdf_url": "https://arxiv.org/pdf/2401.54321.pdf",
            "abs_url": "https://arxiv.org/abs/2401.54321",
            "published_date": "2024-01-20"
        },
        {
            "arxiv_id": "2402.11111",
            "title": "Neural Network Architectures for Computer Vision",
            "abstract": "A comprehensive survey of modern CNN architectures...",
            "authors": ["Diana Evans", "Eric Foster"],
            "categories": ["cs.CV", "cs.LG"],
            "pdf_url": "https://arxiv.org/pdf/2402.11111.pdf",
            "abs_url": "https://arxiv.org/abs/2402.11111",
            "published_date": "2024-02-01"
        }
    ]
    
    # Add embeddings to papers
    papers_with_vectors = []
    for p in batch_papers:
        if not manager.paper_exists(p['arxiv_id']):
            p_copy = p.copy()
            text = f"{p['title']} {p['abstract']}"
            p_copy['vector'] = generate_embedding(text)
            papers_with_vectors.append(p_copy)
    
    if papers_with_vectors:
        successful, failed = manager.batch_upsert(papers_with_vectors)
        print(f"✅ Batch upload: {successful} successful, {failed} failed")
    else:
        print("ℹ️ All papers already exist in collection")
    
    # Example 3: Search for similar papers
    print("\n3️⃣ Searching for similar papers...")
    query_text = "transformer models for natural language processing"
    query_embedding = generate_embedding(query_text)
    
    results = manager.search_similar(
        query_vector=query_embedding,
        limit=5,
        score_threshold=0.0  # Low threshold for demo vectors
    )
    
    print(f"Query: '{query_text}'")
    print(f"Found {len(results)} similar papers:")
    for i, result in enumerate(results, 1):
        print(f"  {i}. [{result['arxiv_id']}] {result['title']}")
        print(f"     Score: {result['score']:.4f}, Categories: {', '.join(result['categories'])}")
    
    # Example 4: Filter search by category
    print("\n4️⃣ Searching with category filter...")
    filtered_results = manager.search_similar(
        query_vector=query_embedding,
        limit=3,
        score_threshold=0.0,
        filter_conditions={'categories': ['cs.LG']}
    )
    
    print(f"Papers in cs.LG category:")
    for i, result in enumerate(filtered_results, 1):
        print(f"  {i}. {result['title']}")
    
    # Example 5: Get specific paper
    print("\n5️⃣ Retrieving specific paper...")
    paper_data = manager.get_paper("2401.12345")
    if paper_data:
        print(f"Retrieved: {paper_data['title']}")
        print(f"  Authors: {', '.join(paper_data['authors'])}")
        print(f"  Abstract: {paper_data['abstract'][:100]}...")
    
    # Example 6: Collection statistics
    print("\n6️⃣ Collection statistics...")
    stats = manager.get_statistics()
    print(f"  Total papers: {stats.get('total_points', 0)}")
    print(f"  Vector size: {stats.get('vector_size')}")
    print(f"  Distance metric: {stats.get('distance_metric')}")
    
    if stats.get('category_distribution'):
        print("  Top categories:")
        for cat, count in list(stats['category_distribution'].items())[:3]:
            print(f"    {cat}: {count} papers")
    
    print("\n✅ Example completed successfully!")
    print("\nNote: This example uses mock embeddings for demonstration.")
    print("In production, use a real embedding model like:")
    print("  - sentence-transformers/all-MiniLM-L6-v2")
    print("  - OpenAI text-embedding-ada-002")
    print("  - Cohere embed-v3")

if __name__ == "__main__":
    main()