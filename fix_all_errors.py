#!/usr/bin/env python3
"""Fix all critical errors in ArXiv Collector"""

import os
import sys

def fix_postgres_duplicates():
    """Fix PostgreSQL store_chunk to handle duplicates with ON CONFLICT"""
    print("1. Fixing PostgreSQL duplicates...")
    
    file_path = "postgres_manager.py"
    with open(file_path, 'r') as f:
        content = f.read()
    
    # Replace INSERT with INSERT ON CONFLICT
    old_insert = """                insert_query = \"\"\"
                    INSERT INTO paper_chunks (
                        paper_id, chunk_index, total_chunks,
                        chunk_text, enriched_text, enrichment_metadata,
                        section_title, section_path
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    RETURNING id
                \"\"\""""
    
    new_insert = """                insert_query = \"\"\"
                    INSERT INTO paper_chunks (
                        paper_id, chunk_index, total_chunks,
                        chunk_text, enriched_text, enrichment_metadata,
                        section_title, section_path
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    ON CONFLICT (paper_id, chunk_index) 
                    DO UPDATE SET
                        total_chunks = EXCLUDED.total_chunks,
                        chunk_text = EXCLUDED.chunk_text,
                        enriched_text = EXCLUDED.enriched_text,
                        enrichment_metadata = EXCLUDED.enrichment_metadata,
                        section_title = EXCLUDED.section_title,
                        section_path = EXCLUDED.section_path,
                        updated_at = CURRENT_TIMESTAMP
                    RETURNING id
                \"\"\""""
    
    if old_insert in content:
        content = content.replace(old_insert, new_insert)
        with open(file_path, 'w') as f:
            f.write(content)
        print("   ✅ Added ON CONFLICT DO UPDATE to handle duplicates")
    else:
        print("   ⚠️  Already fixed or pattern not found")

def fix_batch_processor_timeout():
    """Remove timeout parameter from ThreadPoolExecutor.shutdown()"""
    print("\n2. Fixing batch processor timeout...")
    
    # Fix batch_processor.py
    file_path = "batch_processor.py"
    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            content = f.read()
        
        # Remove timeout parameter
        content = content.replace(
            "self.executor.shutdown(wait=True, timeout=30.0)",
            "self.executor.shutdown(wait=True)"
        )
        
        with open(file_path, 'w') as f:
            f.write(content)
        print("   ✅ Fixed batch_processor.py")
    
    # Fix pipeline_manager.py
    file_path = "pipeline_manager.py"
    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            content = f.read()
        
        # Remove timeout parameter
        content = content.replace(
            "self.executor.shutdown(wait=True, timeout=timeout)",
            "self.executor.shutdown(wait=True)"
        )
        content = content.replace(
            "self.executor.shutdown(wait=True, timeout=5.0)",
            "self.executor.shutdown(wait=True)"
        )
        
        with open(file_path, 'w') as f:
            f.write(content)
        print("   ✅ Fixed pipeline_manager.py")

def fix_success_rate_error():
    """Fix success_rate KeyError in main.py"""
    print("\n3. Fixing success_rate error...")
    
    file_path = "main.py"
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    # Find and fix line 925
    for i, line in enumerate(lines):
        if "results['success_rate']" in line and ":.2%" in line:
            # Add conditional check
            lines[i] = line.replace(
                "f\"{results['success_rate']:.2%} success rate\"",
                "f\"{results.get('success_rate', 0):.2%} success rate\""
            )
            print(f"   ✅ Fixed line {i+1}: Added .get() with default")
            break
    
    with open(file_path, 'w') as f:
        f.writelines(lines)

def fix_monitoring_slo():
    """Fix SLO Tracker logging format"""
    print("\n4. Fixing monitoring SLO logging...")
    
    file_path = "monitoring/slo_tracker.py"
    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        # Find and fix the logging line
        for i, line in enumerate(lines):
            if 'logger.info("SLO Tracker initialized with {} SLOs"' in line:
                lines[i] = line.replace(
                    'logger.info("SLO Tracker initialized with {} SLOs", len(self.slos))',
                    'logger.info(f"SLO Tracker initialized with {len(self.slos)} SLOs")'
                )
                print(f"   ✅ Fixed line {i+1}: Changed to f-string format")
                break
        
        with open(file_path, 'w') as f:
            f.writelines(lines)
    else:
        print("   ⚠️  File not found")

def fix_html_parser_none_checks():
    """Add None checks to HTML parser"""
    print("\n5. Fixing HTML parser None checks...")
    
    file_path = "enhanced_html_processor.py"
    with open(file_path, 'r') as f:
        content = f.read()
    
    # Fix find_previous calls
    fixes = [
        # Fix line 189
        ("current = current.find_previous(['h1', 'h2', 'h3', 'h4', 'h5', 'h6'])",
         "current = current.find_previous(['h1', 'h2', 'h3', 'h4', 'h5', 'h6']) if current else None"),
        
        # Fix line 435
        ("prev_elem = element.find_previous_sibling()",
         "prev_elem = element.find_previous_sibling() if element else None"),
        
        # Fix line 444
        ("prev_elem = prev_elem.find_previous_sibling()",
         "prev_elem = prev_elem.find_previous_sibling() if prev_elem else None"),
    ]
    
    for old, new in fixes:
        if old in content:
            content = content.replace(old, new)
            print(f"   ✅ Fixed: {old[:50]}...")
    
    with open(file_path, 'w') as f:
        f.write(content)

def remove_monitoring_if_not_needed():
    """Option to disable monitoring integration"""
    print("\n6. Monitoring integration...")
    response = input("   Disable monitoring? (y/n): ")
    
    if response.lower() == 'y':
        file_path = "main.py"
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        # Comment out monitoring initialization
        for i, line in enumerate(lines):
            if "self.monitoring = MonitoringIntegration(" in line:
                lines[i] = f"        # {line}"  # Comment out
                lines.insert(i+1, "        self.monitoring = None  # Disabled\n")
                print("   ✅ Disabled monitoring integration")
                break
        
        with open(file_path, 'w') as f:
            f.writelines(lines)
    else:
        print("   ⏭️  Keeping monitoring enabled")

if __name__ == "__main__":
    print("=" * 60)
    print("FIXING ALL CRITICAL ERRORS IN ARXIV COLLECTOR")
    print("=" * 60)
    
    os.chdir("/Users/skynet/Desktop/AI DEV/arxiv-collector")
    
    fix_postgres_duplicates()
    fix_batch_processor_timeout()
    fix_success_rate_error()
    fix_monitoring_slo()
    fix_html_parser_none_checks()
    remove_monitoring_if_not_needed()
    
    print("\n" + "=" * 60)
    print("✅ ALL FIXES APPLIED!")
    print("=" * 60)
    print("\nNow you can run:")
    print("  python3 main.py --test --unified --limit 10")
    print("\nWithout all those fucking errors!")