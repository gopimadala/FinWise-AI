"""Tools for market analysis."""

import re

from src.data.market_data.market_data_service import MarketDataService


def normalize_market_ticker(ticker: str) -> str:
    """Normalize a ticker symbol for provider lookup."""
    return MarketDataService.normalize_ticker(ticker)


def extract_market_ticker(query: str) -> str:
    """Extract a likely ticker from a market query."""
    normalized = query.strip()
    for candidate in re.findall(
        r"\b[A-Z][A-Z0-9]{0,4}(?:\.[A-Z])?\b", normalized.upper()
    ):
        if candidate not in {
            "A",
            "AN",
            "AT",
            "DID",
            "FOR",
            "FROM",
            "HAPPENED",
            "HOW",
            "IN",
            "IS",
            "MARKET",
            "PERFORMANCE",
            "PRICE",
            "STOCK",
            "STOCKS",
            "THE",
            "TODAY",
            "TO",
            "WHAT",
        }:
            return normalize_market_ticker(candidate)
    return ""


def get_market_quote(ticker: str, service: MarketDataService | None = None) -> dict:
    """Retrieve a normalized quote for a ticker."""
    provider = service or MarketDataService()
    return provider.get_quote(ticker)


def get_market_history(
    ticker: str,
    limit: int = 30,
    service: MarketDataService | None = None,
) -> dict:
    """Retrieve normalized daily history for a ticker."""
    provider = service or MarketDataService()
    return provider.get_history(ticker, limit)


def get_market_information(
    ticker: str,
    limit: int = 30,
    service: MarketDataService | None = None,
) -> dict:
    """Retrieve quote and history together."""
    provider = service or MarketDataService()
    normalized = normalize_market_ticker(ticker)
    if not normalized:
        return {"error": "A valid ticker symbol is required."}
    return {
        "ticker": normalized,
        "quote": provider.get_quote(normalized),
        "history": provider.get_history(normalized, limit),
    }
