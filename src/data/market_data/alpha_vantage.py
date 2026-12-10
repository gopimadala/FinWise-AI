"""Alpha Vantage market data provider."""

import json
import time
from http.client import HTTPException
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BASE_URL = "https://www.alphavantage.co/query"


class AlphaVantageProvider:
    """Retrieve quote and daily history data from Alpha Vantage."""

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
                            return {
                                "error": "Alpha Vantage rejected the ticker symbol."
                            }
                        if "Note" in payload or "Information" in payload:
                            return {
                                "error": (
                                    "Alpha Vantage rate limit or service information "
                                    "was returned."
                                )
                            }
                        return payload
            except (
                OSError,
                TimeoutError,
                HTTPException,
                json.JSONDecodeError,
                UnicodeDecodeError,
            ) as exc:
                last_error = f"Alpha Vantage request failed: {type(exc).__name__}"

            if attempt < self.retries:
                time.sleep(0.25 * (attempt + 1))

        return {"error": last_error or "Alpha Vantage request failed."}

    def get_quote(self, ticker: str) -> dict:
        payload = self._get({"function": "GLOBAL_QUOTE", "symbol": ticker})
        if "error" in payload:
            return payload

        quote = payload.get("Global Quote", {})
        price_text = quote.get("05. price")
        if not price_text:
            return {"error": "Alpha Vantage returned no quote for the ticker."}

        try:
            price = float(price_text)
            change = float(quote.get("09. change", 0.0))
            change_percent = str(quote.get("10. change percent", "0%")).strip()
        except (TypeError, ValueError):
            return {"error": "Alpha Vantage returned invalid quote values."}

        latest_trading_day = str(quote.get("07. latest trading day", "")).strip()
        return {
            "ticker": ticker,
            "price": price,
            "change": change,
            "change_percent": change_percent,
            "timestamp": latest_trading_day,
            "source": "Alpha Vantage",
            "freshness": "latest available end-of-day or provider quote",
        }

    def get_history(self, ticker: str, limit: int = 30) -> dict:
        payload = self._get(
            {"function": "TIME_SERIES_DAILY", "symbol": ticker, "outputsize": "compact"}
        )
        if "error" in payload:
            return payload

        series = payload.get("Time Series (Daily)", {})
        if not isinstance(series, dict) or not series:
            return {"error": "Alpha Vantage returned no historical prices."}

        dates = sorted(series.keys(), reverse=True)[:limit]
        history: list[dict[str, str | float]] = []
        for date in reversed(dates):
            try:
                close = float(series[date].get("4. close", 0.0))
            except (TypeError, ValueError):
                continue
            history.append({"date": date, "close": close})

        if not history:
            return {"error": "Alpha Vantage returned invalid historical values."}

        return {
            "ticker": ticker,
            "history": history,
            "timestamp": history[-1]["date"],
            "source": "Alpha Vantage",
            "freshness": "daily historical end-of-day data",
        }
