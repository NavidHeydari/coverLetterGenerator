import requests
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright
from langchain_core.tools import tool


@tool
def http_fetch(url: str) -> str:
    """Fetch raw HTML content from a URL using a simple HTTP GET request."""
    response = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    return response.text


@tool
def html_parse(url: str) -> str:
    """Fetch and parse HTML, stripping nav/footer/ads and returning main text."""
    response = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["nav", "footer", "header", "script", "style", "aside"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)


@tool
def headless_browser(url: str) -> str:
    """Fetch page content using headless Chromium for JS-rendered pages (Greenhouse, Lever, Workday)."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(url, wait_until="networkidle")
        content = page.inner_text("body")
        browser.close()
    return content
