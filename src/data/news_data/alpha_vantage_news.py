"""Alpha Vantage financial news provider."""

import json
import time
from datetime import UTC, datetime
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BASE_URL = "https://www.alphavantage.co/query"


class AlphaVantageNewsProvider:
    """Retrieve and normalize financial news from Alpha Vantage."""

    def __init__(self, api_key: str, retries: int = 2, timeout_seconds: float = 8.0):
        self.api_key = api_key.strip()
        self.retries = retries
        self.timeout_seconds = timeout_seconds

    def _get(self, parameters: dict[str, str]) -> dict:
        if not self.api_key:
            return {"error": "ALPHA_VANTAGE_API_KEY is not configured."}

        query = urlencode({"apikey": self.api_key, **parameters})
        request = Request(
            f"{BASE_URL}?{query}",
            headers={"User-Agent": "FinWise-AI/1.0 (educational prototype)"},
        )
        last_error = ""

        for attempt in range(self.retries + 1):
            try:
                with urlopen(request, timeout=self.timeout_seconds) as response:
                    status = getattr(response, "status", 200)
                    if status >= 400:
                        last_error = f"Alpha Vantage returned HTTP {status}."
                    else:
                        payload = json.loads(response.read().decode("utf-8"))
                        if "Error Message" in payload:
                            return {"error": "Alpha Vantage rejected the news query."}
                        if "Note" in payload or "Information" in payload:
                            return {
                                "error": "Alpha Vantage rate limit or service information was returned."
                            }
                        return payload
            except Exception as exc:  # noqa: BLE001
                last_error = f"Alpha Vantage news request failed: {type(exc).__name__}"

            if attempt < self.retries:
                time.sleep(0.25 * (attempt + 1))

        return {"error": last_error or "Alpha Vantage news request failed."}

    @staticmethod
    def _normalize_timestamp(value: object) -> str:
        raw = str(value or "").strip()
        if not raw:
            return ""
        try:
            return (
                datetime.strptime(raw, "%Y%m%dT%H%M%S").replace(tzinfo=UTC).isoformat()
            )
        except ValueError:
            try:
                parsed = datetime.fromisoformat(raw)
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=UTC)
                return parsed.isoformat()
            except ValueError:
                return raw

    def get_news(self, ticker: str = "", topic: str = "", limit: int = 10) -> dict:
        parameters = {
            "function": "NEWS_SENTIMENT",
            "limit": str(max(1, min(limit, 50))),
        }
        if ticker:
            parameters["tickers"] = ticker
        elif topic:
            parameters["topics"] = topic

        payload = self._get(parameters)
        if "error" in payload:
            return payload

        feed = payload.get("feed", [])
        if not isinstance(feed, list) or not feed:
            return {"error": "Alpha Vantage returned no usable news articles."}

        articles: list[dict[str, str]] = []
        for item in feed[:limit]:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "")).strip()
            url = str(item.get("url", "")).strip()
            if not title or not url:
                continue
            articles.append(
                {
                    "title": title,
                    "publisher": str(item.get("source", "")).strip()
                    or "Unknown publisher",
                    "summary": str(item.get("summary", "")).strip(),
                    "url": url,
                    "published_at": self._normalize_timestamp(
                        item.get("time_published")
                    ),
                    "source": "Alpha Vantage",
                }
            )

        if not articles:
            return {"error": "Alpha Vantage returned no usable news articles."}
        return {
            "articles": articles,
            "timestamp": articles[0].get("published_at", ""),
            "source": "Alpha Vantage",
            "freshness": "provider news feed",
        }
