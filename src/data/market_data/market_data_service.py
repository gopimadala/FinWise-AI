"""Provider orchestration and normalized market data caching."""

import re
import time

from src.core.config import settings
from src.data.market_data.alpha_vantage import AlphaVantageProvider
from src.data.market_data.yfinance_provider import YFinanceProvider


class MarketDataService:
    """Use Alpha Vantage first and yfinance as a development fallback."""

    def __init__(
        self,
        alpha_vantage: AlphaVantageProvider | None = None,
        yfinance: YFinanceProvider | None = None,
        cache_ttl_seconds: int | None = None,
    ):
        retries = settings.market_request_retries
        self.alpha_vantage = alpha_vantage or AlphaVantageProvider(
            settings.alpha_vantage_api_key,
            retries=retries,
        )
        self.yfinance = yfinance or YFinanceProvider(retries=retries)
        self.cache_ttl_seconds = (
            cache_ttl_seconds
            if cache_ttl_seconds is not None
            else settings.market_cache_ttl_seconds
        )
        self._cache: dict[tuple[str, str, int], tuple[float, dict]] = {}

    @staticmethod
    def normalize_ticker(ticker: str) -> str:
        normalized = re.sub(r"[^A-Z0-9.^-]", "", ticker.upper().strip())
        return normalized

    def _from_cache(
        self,
        key: tuple[str, str, int],
    ) -> dict | None:
        cached = self._cache.get(key)
        if cached is None:
            return None
        expires_at, value = cached
        if expires_at <= time.monotonic():
            self._cache.pop(key, None)
            return None
        return value

    def _cache_result(
        self,
        key: tuple[str, str, int],
        value: dict,
    ) -> dict:
        self._cache[key] = (
            time.monotonic() + self.cache_ttl_seconds,
            value,
        )
        return value

    def get_quote(self, ticker: str) -> dict:
        normalized = self.normalize_ticker(ticker)
        if not normalized:
            return {"error": "A valid ticker symbol is required."}

        key = ("quote", normalized, 0)
        cached = self._from_cache(key)
        if cached is not None:
            return {**cached, "cached": True}

        alpha_result = self.alpha_vantage.get_quote(normalized)
        if "error" not in alpha_result:
            return self._cache_result(key, alpha_result)

        fallback_result = self.yfinance.get_quote(normalized)
        if "error" not in fallback_result:
            return self._cache_result(key, fallback_result)

        return {
            "error": (
                "Market data is currently unavailable. "
                f"Alpha Vantage: {alpha_result['error']} "
                f"Fallback yfinance: {fallback_result['error']}"
            ),
            "ticker": normalized,
        }

    def get_history(self, ticker: str, limit: int = 30) -> dict:
        normalized = self.normalize_ticker(ticker)
        if not normalized:
            return {"error": "A valid ticker symbol is required."}
        limit = max(1, min(limit, 100))

        key = ("history", normalized, limit)
        cached = self._from_cache(key)
        if cached is not None:
            return {**cached, "cached": True}

        alpha_result = self.alpha_vantage.get_history(normalized, limit)
        if "error" not in alpha_result:
            return self._cache_result(key, alpha_result)

        fallback_result = self.yfinance.get_history(normalized, limit)
        if "error" not in fallback_result:
            return self._cache_result(key, fallback_result)

        return {
            "error": (
                "Historical market data is currently unavailable. "
                f"Alpha Vantage: {alpha_result['error']} "
                f"Fallback yfinance: {fallback_result['error']}"
            ),
            "ticker": normalized,
        }
