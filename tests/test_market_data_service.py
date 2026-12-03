from unittest.mock import Mock

from src.data.market_data.alpha_vantage import AlphaVantageProvider
from src.data.market_data.market_data_service import MarketDataService
from src.agents.market_analysis.tools import extract_market_ticker


def test_normalize_ticker_and_extract_ticker():
    assert MarketDataService.normalize_ticker("  brk.b $ ") == "BRK.B"
    assert extract_market_ticker("How did AAPL perform today?") == "AAPL"
    assert extract_market_ticker("What happened to the stock market") == ""


def test_market_service_prefers_alpha_vantage_and_caches():
    alpha = Mock()
    alpha.get_quote.return_value = {
        "ticker": "AAPL",
        "price": 210.0,
        "timestamp": "2026-12-03",
        "source": "Alpha Vantage",
    }
    fallback = Mock()
    service = MarketDataService(
        alpha_vantage=alpha,
        yfinance=fallback,
        cache_ttl_seconds=1800,
    )

    first = service.get_quote("aapl")
    second = service.get_quote("AAPL")

    assert first["source"] == "Alpha Vantage"
    assert second["cached"] is True
    alpha.get_quote.assert_called_once_with("AAPL")
    fallback.get_quote.assert_not_called()


def test_market_service_falls_back_to_yfinance():
    alpha = Mock()
    alpha.get_quote.return_value = {"error": "Rate limit reached."}
    fallback = Mock()
    fallback.get_quote.return_value = {
        "ticker": "MSFT",
        "price": 480.0,
        "timestamp": "2026-12-03T15:00:00Z",
        "source": "yfinance",
    }
    service = MarketDataService(
        alpha_vantage=alpha,
        yfinance=fallback,
        cache_ttl_seconds=1800,
    )

    result = service.get_quote("MSFT")

    assert result["source"] == "yfinance"
    fallback.get_quote.assert_called_once_with("MSFT")


def test_market_service_does_not_cache_both_provider_failures():
    alpha = Mock()
    alpha.get_quote.return_value = {"error": "Alpha unavailable."}
    fallback = Mock()
    fallback.get_quote.return_value = {"error": "Fallback unavailable."}
    service = MarketDataService(
        alpha_vantage=alpha,
        yfinance=fallback,
        cache_ttl_seconds=1800,
    )

    first = service.get_quote("AAPL")
    second = service.get_quote("AAPL")

    assert "currently unavailable" in first["error"]
    assert alpha.get_quote.call_count == 2
    assert fallback.get_quote.call_count == 2
    assert "cached" not in second


def test_market_service_rejects_empty_ticker():
    service = MarketDataService(
        alpha_vantage=Mock(),
        yfinance=Mock(),
    )

    assert "valid ticker" in service.get_quote("  ")["error"]


def test_alpha_vantage_normalizes_quote_payload(monkeypatch):
    provider = AlphaVantageProvider("test-key", retries=0)
    monkeypatch.setattr(
        "src.data.market_data.alpha_vantage.urlopen",
        lambda *args, **kwargs: _Response(
            b'{"Global Quote":{"05. price":"210.25","09. change":"1.25",'
            b'"10. change percent":"0.60%","07. latest trading day":"2026-12-03"}}'
        ),
    )

    quote = provider.get_quote("AAPL")

    assert quote["price"] == 210.25
    assert quote["change"] == 1.25
    assert quote["timestamp"] == "2026-12-03"
    assert quote["source"] == "Alpha Vantage"


class _Response:
    status = 200

    def __init__(self, content: bytes):
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self):
        return self.content
