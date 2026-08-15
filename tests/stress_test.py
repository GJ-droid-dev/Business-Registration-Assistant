import asyncio
import json
import time
from app.pipeline.rag import RAGPipeline
from app.db.connection import create_pool, close_pool

async def run_stress_test():
    await create_pool()
    try:
        with open('tests/test_queries.json', 'r') as f:
            queries = json.load(f)

        pipeline = RAGPipeline()
        results = []

        print(f'Starting stress test for {len(queries)} complex queries...\n')

        for i, q in enumerate(queries):
            category = q['category']
            query = q['query']
            expected = q['expected_behavior']
            
            print(f'[{i+1}/{len(queries)}] Category: {category}')
            print(f'Query: {query}')
            print(f'Expected: {expected}')
            
            start_time = time.monotonic()
            try:
                response = await pipeline.answer_query(query)
                latency = time.monotonic() - start_time
                print(f'Latency: {latency:.2f}s')
                print(f'Answer: {response.answer}')
                results.append({
                    'category': category,
                    'query': query,
                    'latency': latency,
                    'answer': response.answer,
                    'sources': response.sources,
                    'status': 'Success'
                })
            except Exception as e:
                latency = time.monotonic() - start_time
                print(f'Latency: {latency:.2f}s')
                print(f'Error: {e}')
                results.append({
                    'category': category,
                    'query': query,
                    'latency': latency,
                    'error': str(e),
                    'status': 'Error'
                })
            print('-'*50)

        # Summary
        success_count = sum(1 for r in results if r['status'] == 'Success')
        avg_latency = sum(r['latency'] for r in results) / len(results) if results else 0
        
        print('\n=== Stress Test Summary ===')
        print(f'Total Queries: {len(queries)}')
        print(f'Completed: {success_count}/{len(queries)}')
        print(f'Average Latency: {avg_latency:.2f}s')
        
        # Save results
        with open('tests/stress_test_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        print('Results saved to tests/stress_test_results.json')
    finally:
        await close_pool()

if __name__ == '__main__':
    asyncio.run(run_stress_test())
