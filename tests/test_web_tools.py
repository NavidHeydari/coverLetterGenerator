from unittest.mock import patch, MagicMock
from tools.web_tools import http_fetch, html_parse, headless_browser


def test_http_fetch_returns_raw_html():
    mock_response = MagicMock()
    mock_response.text = "<html><body>Senior Python Developer</body></html>"
    mock_response.raise_for_status = MagicMock()
    with patch("tools.web_tools.requests.get", return_value=mock_response) as mock_get:
        result = http_fetch.invoke({"url": "https://example.com/job"})
    mock_get.assert_called_once()
    assert "Senior Python Developer" in result


def test_html_parse_strips_nav_and_footer():
    html = """<html><body>
        <nav>Navigation Links</nav>
        <main><h1>Software Engineer</h1><p>Python required</p></main>
        <footer>Footer content</footer>
    </body></html>"""
    mock_response = MagicMock()
    mock_response.text = html
    mock_response.raise_for_status = MagicMock()
    with patch("tools.web_tools.requests.get", return_value=mock_response):
        result = html_parse.invoke({"url": "https://example.com/job"})
    assert "Software Engineer" in result
    assert "Navigation Links" not in result
    assert "Footer content" not in result


def test_headless_browser_returns_page_text():
    mock_page = MagicMock()
    mock_page.inner_text.return_value = "Senior Python Developer - 5 years experience"
    mock_browser = MagicMock()
    mock_browser.new_page.return_value = mock_page
    mock_p = MagicMock()
    mock_p.chromium.launch.return_value = mock_browser
    mock_cm = MagicMock()
    mock_cm.__enter__ = MagicMock(return_value=mock_p)
    mock_cm.__exit__ = MagicMock(return_value=False)
    with patch("tools.web_tools.sync_playwright", return_value=mock_cm):
        result = headless_browser.invoke({"url": "https://greenhouse.io/job/123"})
    assert "Senior Python Developer" in result
