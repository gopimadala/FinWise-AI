"""yfinance fallback financial news provider."""

import time
from datetime import UTC, datetime

import requests


class _TimeoutSession(requests.Session):
    """Apply a default timeout to yfinance HTTP requests."""

    def __init__(self, timeout_seconds: float):
        super().__init__()
        self.timeout_seconds = timeout_seconds

    def request(self, *args, **kwargs):
        kwargs.setdefault("timeout", self.timeout_seconds)
        return super().request(*args, **kwargs)


class YFinanceNewsProvider:
    """Retrieve ticker news through yfinance."""

    def __init__(self, retries: int = 2, timeout_seconds: float = 8.0):
        self.retries = retries
        self.timeout_seconds = timeout_seconds

    @staticmethod
    def _normalize_timestamp(value: object) -> str:
        if value in (None, ""):
            return ""
        try:
            numeric = float(value)
            return datetime.fromtimestamp(numeric, tz=UTC).isoformat()
        except (TypeError, ValueError, OverflowError):
            raw = str(value).strip()
            try:
                parsed = datetime.fromisoformat(raw)
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=UTC)
                return parsed.isoformat()
            except ValueError:
                return raw

    def get_news(self, ticker: str, limit: int = 10) -> dict:
        last_error = ""
        for attempt in range(self.retries + 1):
            try:
                import yfinance as yf

                equity = yf.Ticker(
                    ticker, session=_TimeoutSession(self.timeout_seconds)
                )
                raw_articles = equity.news
                if not isinstance(raw_articles, list) or not raw_articles:
                    last_error = "yfinance returned no news articles."
                else:
                    articles: list[dict[str, str]] = []
                    for item in raw_articles[:limit]:
                        if not isinstance(item, dict):
                            continue
                        content = item.get("content")
                        if isinstance(content, dict):
                            title = str(
                                content.get("title", item.get("title", ""))
                            ).strip()
                            url = str(
                                content.get(
                                    "canonicalUrl",
                                    content.get("url", item.get("link", "")),
                                )
                            ).strip()
                            if isinstance(content.get("canonicalUrl"), dict):
                                url = str(
                                    content["canonicalUrl"].get("url", "")
                                ).strip()
                            provider_value = content.get(
                                "provider",
                                content.get("publisher", item.get("publisher", "")),
                            )
                            if isinstance(provider_value, dict):
                                publisher = str(
                                    provider_value.get(
                                        "displayName",
                                        provider_value.get("name", ""),
                                    )
                                ).strip()
                            else:
                                publisher = str(provider_value).strip()
                            published_at = content.get(
                                "pubDate",
                                content.get(
                                    "providerPublishTime",
                                    item.get("providerPublishTime"),
                                ),
                            )
                        else:
                            title = str(item.get("title", "")).strip()
                            url = str(item.get("link", "")).strip()
                            publisher = str(item.get("publisher", "")).strip()
                            published_at = item.get("providerPublishTime")
                        if not title or not url:
                            continue
                        articles.append(
                            {
                                "title": title,
                                "publisher": publisher or "Unknown publisher",
                                "summary": "",
                                "url": url,
                                "published_at": self._normalize_timestamp(published_at),
                                "source": "yfinance",
                            }
                        )
                    if articles:
                        return {
                            "articles": articles,
                            "timestamp": articles[0].get("published_at", ""),
                            "source": "yfinance",
                            "freshness": "provider news feed",
                        }
                    last_error = "yfinance returned no usable news articles."
            except Exception as exc:  # noqa: BLE001
                last_error = f"yfinance news request failed: {type(exc).__name__}"

            if attempt < self.retries:
                time.sleep(0.25 * (attempt + 1))

        return {"error": last_error or "yfinance news request failed."}
