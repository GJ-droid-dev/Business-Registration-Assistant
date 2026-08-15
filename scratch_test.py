import asyncio
from app.pipeline.rag import RAGPipeline
from app.db.connection import create_pool, close_pool

async def main():
    await create_pool()
    try:
        p = RAGPipeline()
        res = await p.answer_query("Explain the exemptions under Startup India Seed Fund Scheme.")
        print("Answer:", res.answer)
        print("Sources:", res.sources)
    finally:
        await close_pool()

if __name__ == "__main__":
    asyncio.run(main())
