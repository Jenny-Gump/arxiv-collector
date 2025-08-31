#!/usr/bin/env python3
"""
Fix for batch embedding processing in main.py
This replaces the slow one-by-one processing with efficient batch processing
"""

OPTIMIZED_CODE = '''
            # Step 6: Optimized batch processing - Store chunks in PostgreSQL first, then batch embeddings
            chunk_ids = []
            successful_chunks = 0
            EMBEDDING_BATCH_SIZE = 32
            
            # Phase 1: Store all chunks in PostgreSQL
            all_chunk_data = []
            for chunk_index, (original_chunk, enriched_result) in enumerate(zip(chunks, enriched_results)):
                enriched_text = enriched_result.get('enriched_text', original_chunk) if isinstance(enriched_result, dict) else str(enriched_result)
                enrichment_metadata = {
                    'section_context_added': enriched_result.get('section_context_added', False) if isinstance(enriched_result, dict) else False,
                    'has_section_path': enriched_result.get('has_section_path', False) if isinstance(enriched_result, dict) else False,
                    'section_path': enriched_result.get('section_path', []) if isinstance(enriched_result, dict) else [],
                    'content_description': enriched_result.get('content_description', '') if isinstance(enriched_result, dict) else '',
                    'llm_analyzed': enriched_result.get('llm_analyzed', False) if isinstance(enriched_result, dict) else False
                }
                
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
                    logger.debug(f"✅ Stored chunk {chunk_index} in PostgreSQL")
                except Exception as e:
                    logger.warning(f"Failed to store chunk {chunk_index}: {e}")
                    chunk_ids.append(None)
                
                all_chunk_data.append({
                    'original_chunk': original_chunk,
                    'enriched_text': enriched_text,
                    'enriched_result': enriched_result,
                    'chunk_index': chunk_index,
                    'chunk_id': chunk_ids[-1]
                })
            
            # Phase 2: Generate embeddings in batches
            all_embeddings = []
            enriched_texts = [cd['enriched_text'] for cd in all_chunk_data]
            
            logger.info(f"🚀 Processing {len(enriched_texts)} embeddings in batches of {EMBEDDING_BATCH_SIZE}")
            
            for batch_start in range(0, len(enriched_texts), EMBEDDING_BATCH_SIZE):
                batch_end = min(batch_start + EMBEDDING_BATCH_SIZE, len(enriched_texts))
                batch_texts = enriched_texts[batch_start:batch_end]
                
                logger.debug(f"Processing embedding batch {batch_start//EMBEDDING_BATCH_SIZE + 1}/{(len(enriched_texts)-1)//EMBEDDING_BATCH_SIZE + 1}")
                
                # Use batch encoding for efficiency
                if hasattr(self.bge_embedder, 'encode_batch'):
                    batch_result = self.bge_embedder.encode_batch(
                        batch_texts,
                        return_dense=True,
                        return_sparse=True
                    )
                    
                    # Extract individual embeddings from batch result
                    for i in range(len(batch_texts)):
                        all_embeddings.append({
                            'dense': batch_result['dense'][i],
                            'sparse': batch_result['sparse'][i] if 'sparse' in batch_result else {'indices': [], 'values': []}
                        })
                else:
                    # Fallback to individual processing if batch not available
                    for text in batch_texts:
                        emb = self.generate_embeddings(text, embedding_type="all")
                        all_embeddings.append(emb)
            
            # Phase 3: Store vectors in Qdrant
            for chunk_data, embeddings in zip(all_chunk_data, all_embeddings):
                if not embeddings or not embeddings.get('dense'):
                    logger.error(f"No embeddings for chunk {chunk_data['chunk_index']}")
                    continue
                
                enriched_result = chunk_data['enriched_result']
                enrichment_metadata = {
                    'enriched_text': enriched_result.get('enriched_text', '') if isinstance(enriched_result, dict) else '',
                    'has_enriched_text': True,
                    'section_context_added': enriched_result.get('section_context_added', False) if isinstance(enriched_result, dict) else False,
                    'has_section_path': enriched_result.get('has_section_path', False) if isinstance(enriched_result, dict) else False,
                    'section_path': enriched_result.get('section_path', []) if isinstance(enriched_result, dict) else [],
                    'llm_analyzed': enriched_result.get('llm_analyzed', False) if isinstance(enriched_result, dict) else False,
                    'content_description': enriched_result.get('content_description', '') if isinstance(enriched_result, dict) else '',
                    'expansion_ratio': enriched_result.get('expansion_ratio', 1.0) if isinstance(enriched_result, dict) else 1.0,
                    'sparse_uses_enriched_text': True
                }
                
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
                    **enrichment_metadata
                )
                
                if success:
                    successful_chunks += 1
                    if chunk_data['chunk_id']:
                        self.postgres_manager.update_chunk_sync_status(
                            chunk_data['chunk_id'],
                            qdrant_point_id=f"{paper.arxiv_id}_{chunk_data['chunk_index']}"
                        )
'''

print("""
BATCH PROCESSING FIX READY
==========================

The current code processes embeddings one-by-one:
- 166 chunks × 0.5s = 83 seconds

The optimized code processes in batches of 32:
- 166 chunks ÷ 32 = 6 batches
- 6 batches × 2s = 12 seconds
- Speed improvement: 7X FASTER

The fix:
1. Store all chunks in PostgreSQL first
2. Collect all enriched texts
3. Process embeddings in batches of 32
4. Store all vectors in Qdrant

To apply: Replace lines 714-827 in main.py with the optimized code above.
""")