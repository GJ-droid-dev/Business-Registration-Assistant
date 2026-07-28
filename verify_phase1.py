import asyncio
import os
import sys
from dotenv import load_dotenv

load_dotenv()

from app.config import get_settings
from app.db.connection import create_pool, close_pool, get_pool
from pinecone import Pinecone
from groq import Groq

async def verify():
    settings = get_settings()
    
    print("=== Phase 1 Verification ===")
    
    print("\n1. Verifying Groq API...")
    try:
        client = Groq(api_key=settings.groq_api_key)
        completion = client.chat.completions.create(
            model=settings.groq_fallback_model,
            messages=[{"role": "user", "content": "Say 'hello'"}]
        )
        print(f"[OK] Groq OK: {completion.choices[0].message.content}")
    except Exception as e:
        print(f"[ERROR] Groq Error: {e}")
    
    print("\n2. Verifying Pinecone Index...")
    try:
        pc = Pinecone(api_key=settings.pinecone_api_key)
        indexes = pc.list_indexes().names()
        print(f"Pinecone Indexes: {indexes}")
        if settings.pinecone_index_name in indexes:
            print(f"[OK] Pinecone OK: Index '{settings.pinecone_index_name}' exists.")
        else:
            print(f"[ERROR] Pinecone Error: Index '{settings.pinecone_index_name}' not found.")
    except Exception as e:
        print(f"[ERROR] Pinecone Error: {e}")
        
    print("\n3. Verifying Neon DB & Running Migrations...")
    try:
        await create_pool()
        pool = get_pool()
        
        # Apply migration
        print("Applying migrations/001_initial_schema.sql...")
        with open("migrations/001_initial_schema.sql", encoding="utf-8") as f:
            sql = f.read()
            
        async with pool.acquire() as conn:
            await conn.execute(sql)
            print("[OK] Migration executed successfully.")
            
            # Check tables
            tables = await conn.fetch("SELECT tablename FROM pg_catalog.pg_tables WHERE schemaname != 'pg_catalog' AND schemaname != 'information_schema'")
            table_names = [t['tablename'] for t in tables]
            print(f"Neon Tables found: {table_names}")
            
            required_tables = {"sources", "chunks", "scrape_alerts", "query_logs"}
            if required_tables.issubset(set(table_names)):
                print("[OK] All required Neon tables created and queryable.")
            else:
                missing = required_tables - set(table_names)
                print(f"[ERROR] Missing tables: {missing}")
                
        await close_pool()
        print("[OK] Neon DB connection closed properly.")
    except Exception as e:
        print(f"[ERROR] Neon DB Error: {e}")

if __name__ == "__main__":
    asyncio.run(verify())
