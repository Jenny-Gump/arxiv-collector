#!/usr/bin/env python3
"""Create a list of downloaded articles with URLs"""

from postgres_manager import PostgresManager

def main():
    pm = PostgresManager()
    
    # Get connection from pool
    conn = pm.connection_pool.getconn()
    
    try:
        with conn.cursor() as cur:
            # Get papers with image count
            cur.execute("""
                SELECT 
                    rp.arxiv_id, 
                    rp.title, 
                    rp.pdf_url,
                    rp.html_url,
                    rp.source_type,
                    rp.created_at,
                    COUNT(ri.id) as image_count
                FROM raw_papers rp
                LEFT JOIN raw_images ri ON ri.paper_id = rp.id
                GROUP BY rp.id, rp.arxiv_id, rp.title, rp.pdf_url, rp.html_url, rp.source_type, rp.created_at
                ORDER BY rp.created_at DESC
                LIMIT 100
            """)
            
            papers = cur.fetchall()
            
            print(f"# ARXIV ARTICLES DOWNLOAD REPORT")
            print(f"# Total articles in database: {len(papers)}")
            print(f"# Date: 2025-08-22")
            print("=" * 120)
            print()
            
            for i, (arxiv_id, title, pdf_url, html_url, source_type, created_at, image_count) in enumerate(papers, 1):
                print(f"{i}. ArXiv ID: {arxiv_id}")
                print(f"   Title: {title[:100]}{'...' if len(title) > 100 else ''}")
                print(f"   Source: {source_type}")
                print(f"   PDF URL: {pdf_url}")
                print(f"   ArXiv Page: https://arxiv.org/abs/{arxiv_id}")
                print(f"   AR5IV HTML: https://ar5iv.org/html/{arxiv_id}")
                if html_url:
                    print(f"   Stored HTML: {html_url}")
                print(f"   Images saved: {image_count}")
                print(f"   Downloaded: {created_at}")
                print("-" * 120)
                print()
                
    finally:
        # Return connection to pool
        pm.connection_pool.putconn(conn)

if __name__ == "__main__":
    main()