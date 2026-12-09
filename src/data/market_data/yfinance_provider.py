"""yfinance fallback market data provider."""

import time


class YFinanceProvider:
    """Retrieve quote and daily history data through yfinance."""

    def __init__(self, retries: int = 2, timeout_seconds: float = 8.0):
        self.retries = retries
        self.timeout_seconds = timeout_seconds

    def get_quote(self, ticker: str) -> dict:
        last_error = ""
        for attempt in range(self.retries + 1):
            try:
                import yfinance as yf

                equity = yf.Ticker(ticker)
                fast_info = equity.fast_info
                price = getattr(fast_info, "last_price", None)
                previous_close = getattr(fast_info, "previous_close", None)
                if price is None:
                    price = getattr(fast_info, "regular_market_price", None)
                if price is None:
                    last_error = "yfinance returned no current price."
                else:
                    price_value = float(price)
                    previous_value = (
                        float(previous_close) if previous_close is not None else None
                    )
                    change = (
                        price_value - previous_value
                        if previous_value is not None
                        else 0.0
                    )
                    change_percent = (
                        f"{(change / previous_value * 100.0):.2f}%"
                        if previous_value
                        else "0%"
                    )
                    return {
                        "ticker": ticker,
                        "price": price_value,
                        "change": change,
                        "change_percent": change_percent,
                        "timestamp": time.strftime(
                            "%Y-%m-%dT%H:%M:%SZ",
                            time.gmtime(),
                        ),
                        "source": "yfinance",
                        "freshness": "provider quote or delayed market data",
                    }
            except Exception as exc:  # noqa: BLE001 - yfinance exposes provider-specific exception types.
                last_error = f"yfinance request failed: {type(exc).__name__}"

            if attempt < self.retries:
                time.sleep(0.25 * (attempt + 1))

        return {"error": last_error or "yfinance request failed."}

    def get_history(self, ticker: str, limit: int = 30) -> dict:
        last_error = ""
        for attempt in range(self.retries + 1):
            try:
                import yfinance as yf

                equity = yf.Ticker(ticker)
                frame = equity.history(
                    period=f"{limit}d",
                    interval="1d",
                    auto_adjust=False,
                )
                if frame is None or frame.empty:
                    last_error = "yfinance returned no historical prices."
                else:
                    history: list[dict[str, str | float]] = []
                    for index, row in frame.tail(limit).iterrows():
                        close = getattr(row, "Close", row.get("Close"))
                        if close is not None:
                            history.append(
                                {
                                    "date": str(index.date()),
                                    "close": float(close),
                                }
                            )
                    if history:
                        return {
                            "ticker": ticker,
                            "history": history,
                            "timestamp": history[-1]["date"],
                            "source": "yfinance",
                            "freshness": "daily historical end-of-day data",
                        }
                    last_error = "yfinance returned invalid historical values."
            except Exception as exc:  # noqa: BLE001 - yfinance exposes provider-specific exception types.
                last_error = f"yfinance request failed: {type(exc).__name__}"

            if attempt < self.retries:
                time.sleep(0.25 * (attempt + 1))

        return {"error": last_error or "yfinance request failed."}
