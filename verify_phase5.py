"""Phase 5 Verification Script

Tests the FastAPI application endpoints.
"""

import asyncio
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def verify():
    print("=== Phase 5 Verification ===")
    
    # 1. Test Health Endpoint
    print("\n1. Testing GET /health...")
    # Health checks Pinecone and DB. Since TestClient runs synchronously inside
    # this script, but app has lifespan which is not triggered by TestClient directly
    # without `with TestClient(app) as client:` context.
    with TestClient(app) as live_client:
        response = live_client.get("/health")
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"
        print("[OK] Health endpoint passes.")
        
        # 2. Test Chat Endpoint (Success)
        print("\n2. Testing POST /api/chat (Factual)...")
        response = live_client.post("/api/chat", json={"query": "What is a One Person Company?"})
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
        assert response.status_code == 200
        assert response.json()["status"] == "success"
        print("[OK] Chat endpoint successful.")
        
        # 3. Test Rate Limiting
        print("\n3. Testing Rate Limiter (30/min)...")
        # Send 31 requests quickly using a PII query so it returns instantly
        # (avoiding LLM latency that stretches the test over 60 seconds)
        hits = 0
        rate_limited = False
        for i in range(32):
            res = live_client.post("/api/chat", json={"query": "My PAN is ABCDE1234F"})
            if res.status_code == 429:
                rate_limited = True
                hits = i
                break
        
        print(f"Hit 429 Too Many Requests after {hits} requests.")
        assert rate_limited
        print("[OK] Rate Limiter works.")

    print("=== Verification Complete ===")

if __name__ == "__main__":
    verify()
