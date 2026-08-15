import asyncio
from playwright.async_api import async_playwright

async def test_gst_scrape():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        # Try without the custom bot user agent
        context = await browser.new_context(
            ignore_https_errors=True,
            # user_agent=... (let playwright use the default)
        )
        page = await context.new_page()
        print("Navigating to GST returns help...")
        
        try:
            response = await page.goto("https://www.gst.gov.in/help/returns", wait_until="networkidle", timeout=30000)
            print(f"Status: {response.status if response else 'Unknown'}")
            
            html = await page.content()
            print(f"Content length: {len(html)}")
            if len(html) < 500:
                print("Content is too short, might be blocked:")
                print(html)
            else:
                print("Successfully scraped GST site!")
        except Exception as e:
            print(f"Failed: {e}")
        finally:
            await browser.close()

if __name__ == "__main__":
    asyncio.run(test_gst_scrape())
