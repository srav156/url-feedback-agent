"""
fetch_url tool -- the one real tool in this agent.

Claude decides WHEN to call this (not a fixed pipeline step). Given a URL,
it fetches the page and returns a cleaned-up text summary of what's on it:
title, meta description, headings, and visible body text. This is what
gets fed into classify_site and the question-generation step.

Handles the "any URL" requirement by failing gracefully -- timeouts, bad
status codes, and unreachable sites return a clear error string instead of
raising, so the graph can continue (e.g. route to a "couldn't analyze" path)
rather than crashing.

Note on JS-heavy sites: this does a plain HTTP fetch, so content that's
rendered client-side via JavaScript (common on some modern SaaS sites)
won't show up here. For a course project this is a reasonable and common
limitation -- rendering JS would require something like Playwright/Selenium,
which is a much bigger dependency for a project scoped around tool-calling
and routing, not browser automation.
"""

import requests
from bs4 import BeautifulSoup

TIMEOUT_SECONDS = 15
MAX_BODY_CHARS = 3000  # keep page content reasonably sized for the LLM context
# A realistic browser User-Agent -- some sites (NBA.com, major commercial sites)
# stall or block requests from generic/bot-looking User-Agent strings.
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
PLAYWRIGHT_TIMEOUT_SECONDS = 20  # rendering a full browser is slower than a plain HTTP fetch

# Playwright is optional. If it's not installed, the tool still works --
# it just won't have the JS-rendering fallback. This keeps the lightweight
# requests-based path as the default for the common case, and only pulls
# in a full headless browser for the sites that actually need it.
try:
    from playwright.sync_api import sync_playwright
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False


def _extract_summary(html: str, url: str) -> str:
    """Shared parsing logic: takes raw HTML and returns the cleaned
    title/meta/headings/body summary. Used by both the requests path
    and the Playwright path so they produce identical output shapes."""
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    title = soup.title.string.strip() if soup.title and soup.title.string else "(no title found)"

    meta_desc_tag = soup.find("meta", attrs={"name": "description"})
    meta_description = (
        meta_desc_tag["content"].strip()
        if meta_desc_tag and meta_desc_tag.get("content")
        else "(no meta description found)"
    )

    headings = [
        h.get_text(strip=True)
        for h in soup.find_all(["h1", "h2", "h3"])
        if h.get_text(strip=True)
    ][:15]

    body_text = soup.get_text(separator=" ", strip=True)
    body_text = " ".join(body_text.split())
    if len(body_text) > MAX_BODY_CHARS:
        body_text = body_text[:MAX_BODY_CHARS] + "... [truncated]"

    if not body_text and not headings and title == "(no title found)":
        return ""  # signal to caller that this extraction was empty

    return f"""URL: {url}
Title: {title}
Meta description: {meta_description}
Headings: {' | '.join(headings) if headings else '(none found)'}
Body text (may be truncated): {body_text}
"""


def _fetch_with_playwright(url: str) -> str:
    """Renders the page in a real headless browser so JavaScript-injected
    content shows up, then runs it through the same extraction logic.
    Slower than the requests path (seconds, not milliseconds) -- only
    used as a fallback when the fast path comes back empty."""
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(user_agent=USER_AGENT)
            # "domcontentloaded" waits for the DOM to be ready, not for
            # every background request (analytics, ads, tracking pixels)
            # to stop -- "networkidle" times out on sites like Amazon
            # that never truly go quiet.
            page.goto(url, timeout=PLAYWRIGHT_TIMEOUT_SECONDS * 1000, wait_until="domcontentloaded")
            page.wait_for_timeout(1500)  # brief pause for JS-injected content to render
            html = page.content()
            browser.close()
    except Exception as e:
        return f"Error: JavaScript rendering also failed for {url} ({e})."

    summary = _extract_summary(html, url)
    if not summary:
        return (
            f"Warning: {url} still returned little to no readable content, "
            f"even after rendering JavaScript. It may require login, "
            f"block automated browsers, or load content in a way this tool can't reach."
        )
    return summary


def fetch_url(url: str) -> str:
    """
    Fetch a URL and return a cleaned text summary of its content.
    Always returns a string -- on failure, returns a message describing
    what went wrong instead of raising an exception.
    """
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    try:
        response = requests.get(
            url,
            timeout=TIMEOUT_SECONDS,
            headers={"User-Agent": USER_AGENT},
            allow_redirects=True,
        )
    except requests.exceptions.Timeout:
        return f"Error: The request to {url} timed out after {TIMEOUT_SECONDS} seconds."
    except requests.exceptions.ConnectionError:
        return f"Error: Could not connect to {url}. The site may be down or the URL may be invalid."
    except requests.exceptions.RequestException as e:
        return f"Error: Failed to fetch {url} ({e})."

    if response.status_code >= 400:
        return f"Error: {url} returned HTTP status {response.status_code}."

    content_type = response.headers.get("Content-Type", "")
    if "text/html" not in content_type:
        return f"Error: {url} did not return HTML content (Content-Type: {content_type})."

    summary = _extract_summary(response.text, url)

    if not summary:
        # The fast path came back empty -- likely a JS-rendered page.
        # Fall back to a real headless browser if we have one available.
        if PLAYWRIGHT_AVAILABLE:
            return _fetch_with_playwright(url)
        return (
            f"Warning: {url} loaded but returned little to no readable content. "
            f"This page may rely heavily on JavaScript to render its content. "
            f"(Install the 'playwright' package for JS-rendering support.)"
        )

    return summary


if __name__ == "__main__":
    # Quick manual test
    test_url = input("Enter a URL to test fetch_url: ").strip()
    print("\n" + fetch_url(test_url))
