"""Tools for financial news retrieval and summarization."""

import re
from urllib.parse import urlparse

from src.data.news_data.news_data_service import NewsDataService

_TOPIC_KEYWORDS = (
    ("ipo", "ipo"),
    ("merger", "mergers_and_acquisitions"),
    ("acquisition", "mergers_and_acquisitions"),
    ("economy", "economy_macro"),
    ("inflation", "economy_macro"),
    ("interest rate", "financial_markets"),
    ("market", "financial_markets"),
    ("stock", "financial_markets"),
    ("technology", "technology"),
    ("earnings", "earnings"),
)

_COMMON_NON_TICKERS = {
    "ABOUT",
    "AN",
    "AT",
    "DID",
    "FOR",
    "FROM",
    "FINANCIAL",
    "HAPPENED",
    "HOW",
    "IN",
    "IPO",
    "IS",
    "EARNINGS",
    "MARKET",
    "NEWS",
    "OF",
    "S",
    "SUMMARIZE",
    "THE",
    "TODAY",
    "TO",
    "WHAT",
    "WITH",
    "TECHNOLOGY",
}


def extract_news_ticker(query: str) -> str:
    """Extract a likely ticker symbol from a news query."""
    for candidate in re.findall(
        r"\b[A-Z][A-Z0-9]{0,4}(?:\.[A-Z])?\b",
        query.upper(),
    ):
        if candidate not in _COMMON_NON_TICKERS:
            normalized = re.sub(r"[^A-Z0-9.^-]", "", candidate)
            if normalized:
                return normalized
    return ""


def extract_news_topic(query: str) -> str:
    """Map common topic words to an Alpha Vantage news topic."""
    normalized = query.lower()
    for keyword, topic in _TOPIC_KEYWORDS:
        if keyword in normalized:
            return topic
    return ""


def is_valid_article_url(url: str) -> bool:
    """Return whether an article URL uses HTTPS."""
    parsed = urlparse(url)
    return parsed.scheme == "https" and bool(parsed.hostname)


def get_financial_news(
    query: str,
    limit: int = 10,
    service: NewsDataService | None = None,
) -> dict:
    """Retrieve news for a ticker or topic extracted from a query."""
    provider = service or NewsDataService()
    topic = extract_news_topic(query)
    ticker = "" if topic else extract_news_ticker(query)
    return provider.get_news(ticker=ticker, topic=topic, limit=limit)
