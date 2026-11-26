import asyncio
import json
from pathlib import Path
from playwright.async_api import async_playwright

COOKIE_FILE = Path(".instiapp_cookies.json")


def load_instiapp_cookies() -> dict | None:
    if COOKIE_FILE.exists():
        return json.loads(COOKIE_FILE.read_text())
    return None


async def login_instiapp_via_browser() -> dict:
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        context = await browser.new_context()
        page = await context.new_page()

        await page.goto("https://www.insti.app/")

        saw_auth_flow = False

        # Poll for up to 2 minutes
        for _ in range(120):
            if page.is_closed():
                raise RuntimeError("Browser window was closed before login completed.")

            current_url = page.url
            if (
                "sso.iitb.ac.in" in current_url
                or "oauth/authorize" in current_url
                or "insti.app/login" in current_url
            ):
                saw_auth_flow = True

            # Only save cookies AFTER passing SSO + Authorize and landing back on /feed
            if saw_auth_flow and "insti.app/feed" in current_url:
                cookies = {c["name"]: c["value"] for c in await context.cookies()}
                if "sessionid" in cookies:
                    COOKIE_FILE.write_text(json.dumps(cookies))
                    await browser.close()
                    return cookies

            await asyncio.sleep(1)

        await browser.close()
        raise TimeoutError("Timed out waiting for IITB SSO login.")

