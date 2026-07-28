"""Phase 4 Verification Script

Tests the RAG Pipeline end-to-end, including PII guards, Intent classification,
LLM generation, and query logging.
"""

import asyncio
from dotenv import load_dotenv

load_dotenv()

from app.pipeline.rag import RAGPipeline
from app.db.connection import create_pool, close_pool, get_pool


async def verify():
    print("=== Phase 4 Verification ===")
    
    print("\n1. Initializing DB Pool and RAG Pipeline...")
    await create_pool()
    pipeline = RAGPipeline()
    print("[OK] Initialized.")
    
    # --- Test 1: PII Guard ---
    print("\n--- Test 1: PII Rejection ---")
    query_pii = "My PAN is ABCDE1234F, how do I register a company?"
    print(f"Query: {query_pii}")
    res = await pipeline.answer_query(query_pii)
    print(f"Response: {res.answer}")
    assert "PAN" in res.answer or "PII" in res.answer or "sensitive" in res.answer
    print("[OK] PII correctly blocked.")
    
    # --- Test 2: Advisory Rejection ---
    print("\n--- Test 2: Advisory Rejection ---")
    query_adv = "What is the best state to start a business to save taxes?"
    print(f"Query: {query_adv}")
    res = await pipeline.answer_query(query_adv)
    print(f"Response: {res.answer}")
    assert "advice" in res.answer.lower() or "financial" in res.answer.lower()
    print("[OK] Advisory query correctly blocked.")
    
    # --- Test 3: Factual Query (Successful RAG) ---
    print("\n--- Test 3: Factual RAG ---")
    query_fact = "What is a One Person Company?"
    print(f"Query: {query_fact}")
    res = await pipeline.answer_query(query_fact)
    print(f"Response:\n{res.answer}")
    print(f"Sources: {res.sources}")
    assert len(res.sources) > 0
    assert "One Person Company" in res.answer or "OPC" in res.answer
    print("[OK] Factual query successfully answered.")
    
    # --- Test 4: Check Logs ---
    print("\n--- Test 4: Analytics Logging ---")
    pool = get_pool()
    async with pool.acquire() as conn:
        logs = await conn.fetch("SELECT classification, was_refused, latency_ms FROM query_logs ORDER BY created_at DESC LIMIT 3")
        
    print("Recent query logs in DB:")
    for row in logs:
        print(f"  Classification: {row['classification']} | Refused: {row['was_refused']} | Latency: {row['latency_ms']}ms")
        
    assert len(logs) == 3
    print("[OK] Queries correctly logged.")
    
    await close_pool()
    print("=== Verification Complete ===")


if __name__ == "__main__":
    asyncio.run(verify())
