"""Multi-engine news URL scraper using Trafilatura, Newspaper, and BeautifulSoup4."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

import requests
from bs4 import BeautifulSoup
from newspaper import Article

try:
    import trafilatura
except ImportError:  # pragma: no cover - optional fallback if package unavailable
    trafilatura = None


REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9,ur;q=0.8,ps;q=0.7",
}

VIDEO_HOST_PATTERNS = (
    "youtube.com",
    "youtu.be",
    "tiktok.com",
    "vm.tiktok.com",
    "facebook.com/reel",
    "facebook.com/watch",
    "fb.watch",
    "instagram.com/reel",
    "twitter.com",
    "x.com",
    "dailymotion.com",
    "vimeo.com",
)


@dataclass
class ExtractedArticle:
    """Structured article payload extracted from a news URL."""

    url: str
    title: str
    text: str
    authors: list[str]
    publish_date: str | None
    source_domain: str | None
    top_image: str | None
    extractor_used: str


def is_likely_video_url(url: str) -> bool:
    """Return True if the URL points to a social video platform or direct video file."""
    lower = url.strip().lower()
    if lower.endswith((".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v")):
        return True
    parsed = urlsplit(lower)
    host_path = f"{parsed.netloc}{parsed.path}"
    return any(pattern in host_path for pattern in VIDEO_HOST_PATTERNS)


def domain_from_url(url: str | None) -> str | None:
    """Extract normalized domain without www prefix."""
    if not url:
        return None
    return (urlsplit(url).hostname or "").lower().removeprefix("www.") or None


def _clean_text(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]{2,}", " ", text)).strip()


def _extract_with_trafilatura(html: str, url: str) -> ExtractedArticle | None:
    if trafilatura is None:
        return None
    try:
        downloaded = trafilatura.bare_extraction(
            html,
            url=url,
            include_comments=False,
            include_tables=False,
            favor_precision=True,
        )
    except Exception:
        return None
    if not downloaded:
        return None

    # trafilatura >= 1.8 returns a Document object; older versions return a dict.
    getter = downloaded.get if isinstance(downloaded, dict) else lambda k, d=None: getattr(downloaded, k, d)
    text = _clean_text(str(getter("text") or ""))
    if len(text) < 50:
        return None
    title = str(getter("title") or "").strip()
    author_raw = getter("author") or ""
    authors = [part.strip() for part in str(author_raw).split(",") if part.strip()]
    publish_date = getter("date")
    top_image = getter("image")
    return ExtractedArticle(
        url=url,
        title=title or "Extracted news article",
        text=text,
        authors=authors,
        publish_date=str(publish_date) if publish_date else None,
        source_domain=domain_from_url(url),
        top_image=str(top_image) if top_image else None,
        extractor_used="trafilatura",
    )


def _extract_with_newspaper(url: str, html: str | None = None) -> ExtractedArticle | None:
    try:
        article = Article(url)
        if html:
            article.set_html(html)
        else:
            article.download()
        article.parse()
    except Exception:
        return None
    text = _clean_text(article.text or "")
    if len(text) < 50:
        return None
    publish_date = article.publish_date.isoformat() if getattr(article, "publish_date", None) else None
    return ExtractedArticle(
        url=url,
        title=(article.title or "").strip() or "Extracted news article",
        text=text,
        authors=list(article.authors or []),
        publish_date=publish_date,
        source_domain=domain_from_url(url),
        top_image=getattr(article, "top_image", None) or None,
        extractor_used="newspaper",
    )


def _extract_with_bs4(html: str, url: str) -> ExtractedArticle | None:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside"]):
        tag.decompose()

    title = ""
    og_title = soup.find("meta", property="og:title")
    if og_title and og_title.get("content"):
        title = og_title["content"].strip()
    elif soup.title and soup.title.string:
        title = soup.title.string.strip()
    elif soup.find("h1"):
        title = soup.find("h1").get_text(" ", strip=True)

    publish_date = None
    for attr in (
        {"property": "article:published_time"},
        {"name": "publish-date"},
        {"name": "date"},
        {"itemprop": "datePublished"},
    ):
        meta = soup.find("meta", attrs=attr)
        if meta and meta.get("content"):
            publish_date = meta["content"].strip()
            break

    paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    paragraphs = [p for p in paragraphs if len(p) >= 25]
    text = _clean_text("\n\n".join(paragraphs))
    if len(text) < 50:
        return None

    return ExtractedArticle(
        url=url,
        title=title or "Extracted news article",
        text=text,
        authors=[],
        publish_date=publish_date,
        source_domain=domain_from_url(url),
        top_image=None,
        extractor_used="beautifulsoup4",
    )


def extract_article(url: str, *, timeout: int = 12) -> ExtractedArticle:
    """Fetch and parse a news article URL using Trafilatura, Newspaper, and BeautifulSoup4."""
    clean_url = url.strip()
    html: str | None = None
    try:
        response = requests.get(clean_url, headers=REQUEST_HEADERS, timeout=timeout)
        response.raise_for_status()
        if response.encoding is None or response.encoding.lower() == "iso-8859-1":
            response.encoding = response.apparent_encoding or "utf-8"
        html = response.text
    except requests.RequestException:
        html = None

    if html:
        extracted = _extract_with_trafilatura(html, clean_url)
        if extracted is not None:
            return extracted

    extracted = _extract_with_newspaper(clean_url, html=html)
    if extracted is not None:
        return extracted

    if html:
        extracted = _extract_with_bs4(html, clean_url)
        if extracted is not None:
            return extracted

    raise ValueError("Could not extract enough article text from the provided URL.")
