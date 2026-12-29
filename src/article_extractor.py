from __future__ import annotations

import ipaddress
import socket
from typing import Any
from urllib.parse import urlparse
from newspaper import Article, Config

REQUEST_TIMEOUT_SEC = 12
MIN_EXTRACTED_WORDS = 15
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


def _check_safe_url(url: str) -> tuple[bool, str]:
    """Allow only public http/https URLs and block local/private addresses."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False, "URL must start with http:// or https://."

    hostname = (parsed.hostname or "").strip()
    if not hostname or "." not in hostname:
        return False, "Please enter a valid website URL (for example, https://example.com/news-story)."

    if hostname.lower() == "localhost":
        return False, "Localhost URLs are not allowed."

    # Check DNS and block private/loopback IPs (e.g., 127.0.0.1, 192.168.x.x)
    try:
        resolved_ips = {info[4][0] for info in socket.getaddrinfo(hostname, None)}
    except socket.gaierror:
        return False, "Could not find that website. Check the URL spelling or your internet connection."

    for ip_str in resolved_ips:
        ip = ipaddress.ip_address(ip_str)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False, "Private or local network URLs are not allowed."

    return True, ""


def extract_article_from_url(url: str) -> dict[str, Any]:
    """Download and parse a news article from a public URL using newspaper3k."""
    raw_url = str(url or "").strip()
    if not raw_url:
        return {"ok": False, "error": "Please paste an article URL first."}

    is_safe, error_msg = _check_safe_url(raw_url)
    if not is_safe:
        return {"ok": False, "error": error_msg}

    config = Config()
    config.browser_user_agent = USER_AGENT
    config.request_timeout = REQUEST_TIMEOUT_SEC

    try:
        article = Article(raw_url, config=config)
        article.download()
        article.parse()  # Do NOT call .nlp() so no NLTK downloads are needed
    except Exception as exc:
        return {
            "ok": False,
            "error": (
                f"Could not fetch this page ({type(exc).__name__}). "
                "The site may block automated readers — try copying and pasting the text instead."
            ),
        }

    title = (article.title or "").strip()
    text = (article.text or "").strip()
    word_count = len(text.split())

    if word_count < MIN_EXTRACTED_WORDS:
        return {
            "ok": False,
            "error": (
                "Not enough article text could be extracted (the site may use a paywall "
                "or JavaScript loading). Copy and paste the article text manually instead."
            ),
        }

    return {"ok": True, "url": raw_url, "title": title, "text": text, "word_count": word_count}


def main() -> None:
    """Quick smoke tests for invalid URL handling."""
    bad_urls = [
        ("Empty URL", ""),
        ("Missing scheme", "not-a-valid-url"),
        ("Non-web scheme", "ftp://example.com/article"),
        ("Localhost blocked", "http://localhost:8501/"),
        ("Private IP blocked", "http://127.0.0.1/test"),
        ("Unreachable domain", "https://this-domain-does-not-exist-12345.invalid/story"),
    ]
    for label, url in bad_urls:
        result = extract_article_from_url(url)
        print(f"[{label}] ok={result['ok']} -> {result.get('error', '')}")


if __name__ == "__main__":
    main()
