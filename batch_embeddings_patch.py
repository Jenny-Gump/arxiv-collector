#!/usr/bin/env python3
"""
Patch to add batch embeddings generation to ArxivProcessor
Add this method to the ArxivProcessor class in main.py
"""

def generate_embeddings_batch(self, texts: List[str], embedding_type: str = "all") -> List[Optional[Dict[str, Any]]]:
    """
    Generate embeddings for multiple texts using BGE-M3 batch processing
    
    Args:
        texts: List of text contents to embed
        embedding_type: Type of embedding ('dense', 'sparse', 'all')
        
    Returns:
        List of embedding dictionaries, one per text
    """
    if not texts:
        return []
    
    try:
        # Use batch encoding for efficiency
        if embedding_type == "all":
            batch_result = self.bge_embedder.encode_batch(
                texts,
                return_dense=True,
                return_sparse=True
            )
            
            # Convert batch result to list of individual results
            embeddings = []
            for i in range(len(texts)):
                embeddings.append({
                    'dense': batch_result['dense'][i] if 'dense' in batch_result else None,
                    'sparse': batch_result['sparse'][i] if 'sparse' in batch_result else {'indices': [], 'values': []}
                })
            
            return embeddings
            
        elif embedding_type == "dense":
            batch_result = self.bge_embedder.encode_batch(
                texts,
                return_dense=True,
                return_sparse=False
            )
            
            embeddings = []
            for i in range(len(texts)):
                embeddings.append({
                    'dense': batch_result['dense'][i] if 'dense' in batch_result else None
                })
            
            return embeddings
            
        elif embedding_type == "sparse":
            batch_result = self.bge_embedder.encode_batch(
                texts,
                return_dense=False,
                return_sparse=True
            )
            
            embeddings = []
            for i in range(len(texts)):
                embeddings.append({
                    'sparse': batch_result['sparse'][i] if 'sparse' in batch_result else {'indices': [], 'values': []}
                })
            
            return embeddings
            
    except Exception as e:
        logger.error(f"Batch embedding generation failed: {e}")
        # Fallback to individual processing
        embeddings = []
        for text in texts:
            emb = self.generate_embeddings(text, embedding_type=embedding_type)
            embeddings.append(emb)
        return embeddings


# Optimized processing section for Step 6 in process_paper()
# Replace lines 714-827 with this:
"""
            # Step 6: Optimized batch processing
            chunk_ids = []
            successful_chunks = 0
            EMBEDDING_BATCH_SIZE = 32
            
            # Phase 1: Store all chunks in PostgreSQL and collect texts
            all_chunk_data = []
            enriched_texts = []
            
            for chunk_index, (original_chunk, enriched_result) in enumerate(zip(chunks, enriched_results)):
                enriched_text = enriched_result.get('enriched_text', original_chunk) if isinstance(enriched_result, dict) else str(enriched_result)
                enrichment_metadata = {
                    'section_context_added': enriched_result.get('section_context_added', False) if isinstance(enriched_result, dict) else False,
                    'has_section_path': enriched_result.get('has_section_path', False) if isinstance(enriched_result, dict) else False,
                    'section_path': enriched_result.get('section_path', []) if isinstance(enriched_result, dict) else [],
                    'content_description': enriched_result.get('content_description', '') if isinstance(enriched_result, dict) else '',
                    'llm_analyzed': enriched_result.get('llm_analyzed', False) if isinstance(enriched_result, dict) else False
                }
                
                # Store chunk in PostgreSQL
                chunk_data = {
                    'paper_id': paper_id,
                    'chunk_index': chunk_index,
                    'chunk_text': original_chunk,
                    'enriched_text': enriched_text,
                    'enrichment_metadata': enrichment_metadata,
                    'section_title': enrichment_metadata.get('section_path', [''])[0] if enrichment_metadata.get('section_path') else '',
                    'section_path': enrichment_metadata.get('section_path', []),
                    'total_chunks': len(chunks)
                }
                
                try:
                    chunk_id = self.postgres_manager.store_chunk(chunk_data)
                    chunk_ids.append(chunk_id)
                except Exception as e:
                    logger.warning(f"Failed to store chunk {chunk_index}: {e}")
                    chunk_ids.append(None)
                
                all_chunk_data.append({
                    'original_chunk': original_chunk,
                    'enriched_text': enriched_text,
                    'enriched_result': enriched_result,
                    'chunk_index': chunk_index,
                    'chunk_id': chunk_ids[-1],
                    'enrichment_metadata': enrichment_metadata
                })
                enriched_texts.append(enriched_text)
            
            # Phase 2: Generate embeddings in batches
            all_embeddings = []
            logger.info(f"🚀 Processing {len(enriched_texts)} embeddings in batches of {EMBEDDING_BATCH_SIZE}")
            
            for batch_start in range(0, len(enriched_texts), EMBEDDING_BATCH_SIZE):
                batch_end = min(batch_start + EMBEDDING_BATCH_SIZE, len(enriched_texts))
                batch_texts = enriched_texts[batch_start:batch_end]
                
                logger.debug(f"Batch {batch_start//EMBEDDING_BATCH_SIZE + 1}/{(len(enriched_texts)-1)//EMBEDDING_BATCH_SIZE + 1}")
                
                # Use batch encoding if available
                if hasattr(self, 'generate_embeddings_batch'):
                    batch_embeddings = self.generate_embeddings_batch(batch_texts, embedding_type="all")
                    all_embeddings.extend(batch_embeddings)
                else:
                    # Fallback to individual processing
                    for text in batch_texts:
                        emb = self.generate_embeddings(text, embedding_type="all")
                        all_embeddings.append(emb)
            
            # Phase 3: Store all vectors in Qdrant
            for chunk_data, embeddings in zip(all_chunk_data, all_embeddings):
                if not embeddings or not embeddings.get('dense'):
                    logger.error(f"No embeddings for chunk {chunk_data['chunk_index']}")
                    continue
                
                # Store in Qdrant with all metadata
                success = self.qdrant_manager.upsert_paper(
                    arxiv_id=paper.arxiv_id,
                    title=paper.title,
                    abstract=paper.abstract,
                    authors=paper.authors,
                    categories=paper.categories,
                    pdf_url=paper.pdf_url,
                    abs_url=paper.abs_url,
                    published_date=paper.published_date,
                    dense_vector=embeddings['dense'],
                    sparse_vector=embeddings.get('sparse', {'indices': [], 'values': []}),
                    chunk_text=chunk_data['original_chunk'],
                    chunk_index=chunk_data['chunk_index'],
                    full_text=full_text,
                    human_categories=human_categories,
                    topics=topics,
                    total_chunks=len(chunks),
                    content_source=content_source,
                    extracted_images=len(extracted_images),
                    processing_timestamp=datetime.now().isoformat(),
                    embeddings_type='bge_m3',
                    postgres_paper_id=str(paper_id),
                    postgres_chunk_id=str(chunk_data['chunk_id']) if chunk_data['chunk_id'] else None,
                    enriched_text=chunk_data['enriched_text'],
                    has_enriched_text=True,
                    section_context_added=chunk_data['enrichment_metadata']['section_context_added'],
                    has_section_path=chunk_data['enrichment_metadata']['has_section_path'],
                    section_path=chunk_data['enrichment_metadata']['section_path'],
                    llm_analyzed=chunk_data['enrichment_metadata']['llm_analyzed'],
                    content_description=chunk_data['enrichment_metadata']['content_description'],
                    expansion_ratio=chunk_data['enriched_result'].get('expansion_ratio', 1.0) if isinstance(chunk_data['enriched_result'], dict) else 1.0,
                    sparse_uses_enriched_text=True
                )
                
                if success:
                    successful_chunks += 1
                    if chunk_data['chunk_id']:
                        self.postgres_manager.update_chunk_sync_status(
                            chunk_data['chunk_id'],
                            qdrant_point_id=f"{paper.arxiv_id}_{chunk_data['chunk_index']}"
                        )
"""

print("""
BATCH PROCESSING OPTIMIZATION READY
===================================

This patch provides:
1. A new generate_embeddings_batch() method for ArxivProcessor
2. Optimized Step 6 processing that uses batch embeddings

To apply:
1. Add the generate_embeddings_batch() method to ArxivProcessor class
2. Replace the Step 6 section (lines ~714-827) with the optimized version

Expected speedup:
- Current: 166 chunks × 0.5s = 83 seconds
- Optimized: 166 chunks ÷ 32 = 6 batches × 2s = 12 seconds
- Improvement: 7X FASTER

The optimization works by:
1. Collecting all texts first
2. Processing embeddings in batches of 32
3. Then storing all results in Qdrant
""")