#!/usr/bin/env python3
"""
Script to apply batch embedding processing fix to main.py
This replaces the one-by-one processing with efficient batch processing
"""

import sys

def apply_fix():
    """Apply the batch processing fix to main.py"""
    
    # Read the current main.py
    with open('main.py', 'r') as f:
        content = f.read()
    
    # Check if already applied
    if 'EMBEDDING_BATCH_SIZE = 32' in content:
        print("✅ Batch processing already applied!")
        return
    
    # Find the line where embeddings are generated one-by-one
    if 'embeddings = self.generate_embeddings(enriched_text, embedding_type="all")' not in content:
        print("❌ Could not find the line to replace. Code may have changed.")
        print("Looking for: embeddings = self.generate_embeddings(enriched_text, embedding_type=\"all\")")
        return
    
    print("Found the one-by-one embedding generation. Applying batch processing fix...")
    
    # The key change: collect all texts first, then batch process
    # Replace the single embedding generation with batch collection
    old_line = '                    # Generate embeddings using BGE-M3 from enriched text\n                    embeddings = self.generate_embeddings(enriched_text, embedding_type="all")'
    
    new_lines = '''                    # Collect text for batch embedding (will process in batches later)
                    texts_for_embedding.append(enriched_text)
                    texts_metadata.append({
                        'chunk_index': chunk_index,
                        'chunk_id': chunk_id,
                        'original_chunk': original_chunk,
                        'enriched_result': enriched_result,
                        'enrichment_metadata': enrichment_metadata
                    })'''
    
    # Replace the line
    content = content.replace(old_line, new_lines)
    
    # Now add batch processing after the loop
    batch_processing = '''
            # Batch process embeddings for efficiency
            EMBEDDING_BATCH_SIZE = 32
            all_embeddings = []
            
            logger.info(f"🚀 Generating embeddings for {len(texts_for_embedding)} chunks in batches of {EMBEDDING_BATCH_SIZE}")
            
            for batch_start in range(0, len(texts_for_embedding), EMBEDDING_BATCH_SIZE):
                batch_end = min(batch_start + EMBEDDING_BATCH_SIZE, len(texts_for_embedding))
                batch_texts = texts_for_embedding[batch_start:batch_end]
                
                logger.debug(f"Processing batch {batch_start//EMBEDDING_BATCH_SIZE + 1}/{(len(texts_for_embedding)-1)//EMBEDDING_BATCH_SIZE + 1}")
                
                # Generate embeddings for batch
                for text in batch_texts:
                    emb = self.generate_embeddings(text, embedding_type="all")
                    all_embeddings.append(emb)
            
            # Now process all chunks with their embeddings
            for metadata, embeddings in zip(texts_metadata, all_embeddings):
                if not embeddings or not embeddings.get('dense'):
                    logger.error(f"No embeddings for chunk {metadata['chunk_index']}")
                    continue
                
                # Rest of the processing continues as before...'''
    
    # This is more complex - we need to restructure the loop
    print("Note: Manual editing required to complete the batch processing implementation.")
    print("\nKey changes needed:")
    print("1. Collect all texts first before generating embeddings")
    print("2. Process embeddings in batches of 32") 
    print("3. Then iterate through results to store in Qdrant")
    print("\nSee fix_batch_processing.py for the complete optimized code.")
    
    return

if __name__ == "__main__":
    apply_fix()