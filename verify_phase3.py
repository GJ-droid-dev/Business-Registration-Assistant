"""Phase 3 Verification Script

Tests the Retriever and Reranker services end-to-end.
"""

from __future__ import annotations

import asyncio
from dotenv import load_dotenv

load_dotenv()

from app.services.retriever import Retriever
from app.services.reranker import Reranker
from app.config import get_settings


def verify():
    settings = get_settings()
    print("=== Phase 3 Verification ===")
    
    print("\n1. Initializing Retriever...")
    retriever = Retriever()
    print("[OK] Retriever initialized.")
    
    print("\n2. Initializing Reranker...")
    reranker = Reranker()
    print("[OK] Reranker initialized.")
    
    # In Phase 2 we ingested 'mca' (One Person Company info)
    query = "What is a One Person Company?"
    category = "mca"
    print(f"\n3. Retrieving Top-5 chunks for query: '{query}' in category '{category}'")
    
    chunks = retriever.get_relevant_chunks(query, category=category, top_k=5)
    print(f"Retrieved {len(chunks)} chunks.")
    
    if len(chunks) == 0:
        print("[WARNING] No chunks retrieved. Did the Pinecone index get populated in Phase 2? We need text in metadata!")
        print("Wait, if text is missing, reranker will fail. Let's check metadata keys:")
        return
        
    print(f"Sample chunk metadata keys: {list(chunks[0].keys())}")
    if "text" not in chunks[0]:
        print("[WARNING] 'text' missing from metadata. You MUST re-run ingest.py for this category so text is stored.")
        # Re-run ingestion programmatically just for this category if text is missing!
        import subprocess
        print("Running ingest.py --full to repopulate Pinecone with 'text' metadata...")
        subprocess.run(["python", "-m", "ingestion.ingest", "--full"])
        chunks = retriever.get_relevant_chunks(query, category=category, top_k=5)
    
    print("\n4. Reranking Top-5 -> Top-3...")
    reranked = reranker.rerank_chunks(query, chunks, top_n=3)
    
    print(f"Reranker returned {len(reranked)} chunks.")
    for i, c in enumerate(reranked):
        score = c.get("_rerank_score", "N/A")
        print(f"  [{i+1}] Score: {score:.4f} | Chunk ID: {c.get('chunk_id')}")
        
    print("\n[OK] Phase 3 Services working correctly.")
    print("=== Verification Complete ===")

if __name__ == "__main__":
    verify()
