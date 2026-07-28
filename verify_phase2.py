import asyncio
import os
import sys
import shutil
import subprocess
from dotenv import load_dotenv

load_dotenv()

from app.config import get_settings
from app.db.connection import create_pool, close_pool, get_pool
from pinecone import Pinecone
import yaml

async def run_ingestion():
    print("\nRunning ingestion pipeline...")
    result = subprocess.run([sys.executable, "-m", "ingestion.ingest"], capture_output=True, text=True)
    return result

async def verify():
    settings = get_settings()
    
    print("=== Phase 2 Verification ===")
    
    # 1. Back up original sources.yaml and create a smaller test version
    original_yaml = "ingestion/sources.yaml"
    backup_yaml = "ingestion/sources.yaml.bak"
    
    print("\nSetting up test sources (1 static, 1 dynamic)...")
    shutil.copy(original_yaml, backup_yaml)
    
    test_sources = [
        {
            "url": "https://www.gst.gov.in/help/registration",
            "title": "GST Registration Help and FAQs",
            "category": "gst",
            "scrape_method": "static"
        },
        {
            "url": "https://www.mca.gov.in/content/mca/global/en/home/opc.html",
            "title": "One Person Company (OPC) Information",
            "category": "mca",
            "scrape_method": "js"
        }
    ]
    with open(original_yaml, "w", encoding="utf-8") as f:
        yaml.dump(test_sources, f)
        
    try:
        # 2. Run ingestion (First pass)
        res1 = await run_ingestion()
        print(f"Ingestion Pass 1 Exit Code: {res1.returncode}")
        if "unhandled_error" in res1.stderr:
            print("[WARNING] Some errors occurred during ingestion (possibly network timeouts). Check logs.")
            print(res1.stderr)
        
        # 3. Verify Neon DB Metadata
        print("\nVerifying Neon DB Metadata...")
        await create_pool()
        pool = get_pool()
        async with pool.acquire() as conn:
            sources = await conn.fetch("SELECT * FROM sources")
            print(f"Sources in DB: {len(sources)}")
            for s in sources:
                print(f" - [{s['category']}] {s['url']} (Hash: {s['content_hash'][:8] if s['content_hash'] else 'None'})")
                
            chunks = await conn.fetch("SELECT count(*) FROM chunks")
            print(f"Chunks in DB: {chunks[0]['count']}")
        await close_pool()
        
        # 4. Verify Pinecone Vectors
        print("\nVerifying Pinecone Vectors...")
        pc = Pinecone(api_key=settings.pinecone_api_key)
        index = pc.Index(settings.pinecone_index_name)
        
        stats = index.describe_index_stats()
        print(f"Pinecone Total Vectors: {stats.total_vector_count}")
        print(f"Pinecone Namespaces: {stats.namespaces}")
        
        if stats.total_vector_count > 0:
            print("[OK] Vectors successfully upserted to Pinecone.")
        else:
            print("[ERROR] No vectors found in Pinecone.")
            
        # 5. Verify Hash-Based Skip (Second pass)
        print("\nRunning ingestion pipeline again to verify hash-based skip...")
        res2 = await run_ingestion()
        
        if "source_unchanged_skipping" in res2.stderr:
            print("[OK] Hash-based skip functionality verified. Sources were skipped on second run.")
        else:
            print("[ERROR] Hash-based skip did not trigger as expected.")
            print("Second pass stderr output:")
            print(res2.stderr)
            
    finally:
        # Restore original sources.yaml
        print("\nRestoring original sources.yaml...")
        shutil.move(backup_yaml, original_yaml)
        print("=== Verification Complete ===")

if __name__ == "__main__":
    asyncio.run(verify())
