"""Provider orchestration and normalized financial news caching."""

import re
import time

from src.core.config import settings
from src.data.news_data.alpha_vantage_news import AlphaVantageNewsProvider
from src.data.news_data.yfinance_news import YFinanceNewsProvider


class NewsDataService:
    """Retrieve news with Alpha Vantage primary and yfinance ticker fallback."""

    def __init__(
        self,
        alpha_vantage: AlphaVantageNewsProvider | None = None,
        yfinance: YFinanceNewsProvider | None = None,
        cache_ttl_seconds: int | None = None,
    ):
        retries = settings.news_request_retries
        self.alpha_vantage = alpha_vantage or AlphaVantageNewsProvider(
            settings.alpha_vantage_api_key,
            retries=retries,
        )
        self.yfinance = yfinance or YFinanceNewsProvider(retries=retries)
        self.cache_ttl_seconds = (
            cache_ttl_seconds
            if cache_ttl_seconds is not None
            else settings.news_cache_ttl_seconds
        )
        self._cache: dict[tuple[str, str, int], tuple[float, dict]] = {}

    @staticmethod
    def normalize_topic(topic: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_-]", "", topic.strip())

    @staticmethod
    def normalize_ticker(ticker: str) -> str:
        return re.sub(r"[^A-Z0-9.^-]", "", ticker.upper().strip())

    def _from_cache(self, key: tuple[str, str, int]) -> dict | None:
        cached = self._cache.get(key)
        if cached is None:
            return None
        expires_at, value = cached
        if expires_at <= time.monotonic():
            self._cache.pop(key, None)
            return None
        return value

    def _cache_result(self, key: tuple[str, str, int], value: dict) -> dict:
        self._cache[key] = (
            time.monotonic() + self.cache_ttl_seconds,
            value,
        )
        return value

    def get_news(self, ticker: str = "", topic: str = "", limit: int = 10) -> dict:
        normalized_ticker = self.normalize_ticker(ticker)
        normalized_topic = self.normalize_topic(topic)
        limit = max(1, min(limit, 50))

        key = (
            "ticker"
            if normalized_ticker
            else "topic"
            if normalized_topic
            else "general",
            normalized_ticker or normalized_topic or "general",
            limit,
        )
        cached = self._from_cache(key)
        if cached is not None:
            return {**cached, "cached": True}

        alpha_result = self.alpha_vantage.get_news(
            ticker=normalized_ticker,
            topic=normalized_topic,
            limit=limit,
        )
        if "error" not in alpha_result:
            return self._cache_result(key, alpha_result)

        if normalized_ticker:
            fallback_result = self.yfinance.get_news(normalized_ticker, limit)
            if "error" not in fallback_result:
                return self._cache_result(key, fallback_result)
            fallback_error = fallback_result["error"]
        else:
            if normalized_topic:
                fallback_error = "No yfinance fallback is available for topic searches."
            else:
                fallback_error = "No yfinance fallback is available for general news."

        return {
            "error": (
                "Financial news is currently unavailable. "
                f"Alpha Vantage: {alpha_result['error']} "
                f"Fallback: {fallback_error}"
            )
        }
