import sys
from types import SimpleNamespace
from unittest.mock import Mock

from src.agents.news_synthesizer.tools import (
    extract_news_ticker,
    extract_news_topic,
    get_financial_news,
)
from src.data.news_data.alpha_vantage_news import AlphaVantageNewsProvider
from src.data.news_data.news_data_service import NewsDataService


def test_extract_news_ticker_and_topic():
    assert extract_news_ticker("What happened to AAPL news today?") == "AAPL"
    assert extract_news_ticker("Summarize today's financial news") == ""
    assert extract_news_topic("Explain inflation and the economy") == "economy_macro"
    assert extract_news_topic("Technology sector updates") == "technology"
    assert extract_news_topic("IPO news") == "ipo"


def test_topic_query_does_not_extract_topic_word_as_ticker():
    service = Mock()
    service.get_news.return_value = {"articles": []}

    get_financial_news("Technology sector news", limit=5, service=service)

    service.get_news.assert_called_once_with(
        ticker="",
        topic="technology",
        limit=5,
    )


def test_news_service_prefers_alpha_vantage_and_caches():
    alpha = Mock()
    alpha.get_news.return_value = {
        "articles": [
            {
                "title": "AAPL update",
                "publisher": "Example News",
                "summary": "A summary.",
                "url": "https://example.com/aapl",
                "published_at": "2026-12-08T12:00:00+00:00",
                "source": "Alpha Vantage",
            }
        ],
        "source": "Alpha Vantage",
        "freshness": "provider news feed",
    }
    fallback = Mock()
    service = NewsDataService(
        alpha_vantage=alpha,
        yfinance=fallback,
        cache_ttl_seconds=900,
    )

    first = service.get_news(ticker="AAPL", limit=10)
    second = service.get_news(ticker="AAPL", limit=10)

    assert first["source"] == "Alpha Vantage"
    assert second["cached"] is True
    alpha.get_news.assert_called_once_with(
        ticker="AAPL",
        topic="",
        limit=10,
    )
    fallback.get_news.assert_not_called()


def test_news_service_falls_back_to_yfinance_for_ticker():
    alpha = Mock()
    alpha.get_news.return_value = {"error": "Rate limit reached."}
    fallback = Mock()
    fallback.get_news.return_value = {
        "articles": [
            {
                "title": "MSFT update",
                "publisher": "Example News",
                "summary": "",
                "url": "https://example.com/msft",
                "published_at": "2026-12-08T12:00:00+00:00",
                "source": "yfinance",
            }
        ],
        "source": "yfinance",
        "freshness": "provider news feed",
    }
    service = NewsDataService(
        alpha_vantage=alpha,
        yfinance=fallback,
        cache_ttl_seconds=900,
    )

    result = service.get_news(ticker="MSFT")

    assert result["source"] == "yfinance"
    fallback.get_news.assert_called_once_with("MSFT", 10)


def test_news_service_topic_search_has_no_ticker_fallback():
    alpha = Mock()
    alpha.get_news.return_value = {"error": "News unavailable."}
    fallback = Mock()
    service = NewsDataService(
        alpha_vantage=alpha,
        yfinance=fallback,
        cache_ttl_seconds=900,
    )

    result = service.get_news(topic="technology")

    assert "currently unavailable" in result["error"]
    fallback.get_news.assert_not_called()


def test_news_service_supports_general_news_feed():
    alpha = Mock()
    alpha.get_news.return_value = {
        "articles": [
            {
                "title": "Markets update",
                "publisher": "Example News",
                "summary": "Markets moved.",
                "url": "https://example.com/markets",
                "published_at": "2026-12-08T12:00:00+00:00",
                "source": "Alpha Vantage",
            }
        ],
        "source": "Alpha Vantage",
        "freshness": "provider news feed",
    }
    service = NewsDataService(
        alpha_vantage=alpha,
        yfinance=Mock(),
        cache_ttl_seconds=900,
    )

    result = service.get_news()

    assert result["source"] == "Alpha Vantage"


def test_alpha_vantage_news_normalizes_timestamp(monkeypatch):
    provider = AlphaVantageNewsProvider("test-key", retries=0)
    response = Mock()
    response.status = 200
    response.read.return_value = (
        b'{"feed":[{"title":"Markets rise","url":"https://example.com/news",'
        b'"source":"Example News","summary":"Markets moved higher.",'
        b'"time_published":"20261208T120000"}]}'
    )
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(
        "src.data.news_data.alpha_vantage_news.urlopen",
        Mock(return_value=response),
    )

    result = provider.get_news(limit=10)

    assert result["articles"][0]["title"] == "Markets rise"
    assert result["articles"][0]["published_at"].startswith("2026-12-08")


def test_yfinance_news_supports_current_content_shape(monkeypatch):
    calls = {}

    class _Ticker:
        def __init__(self, ticker, session=None):
            calls["ticker"] = ticker
            calls["timeout"] = session.timeout_seconds
            self.news = [
                {
                    "content": {
                        "title": "MSFT update",
                        "canonicalUrl": {"url": "https://example.com/msft"},
                        "provider": {"displayName": "Example News"},
                        "pubDate": "2026-12-08T12:00:00Z",
                    }
                }
            ]

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(Ticker=_Ticker))

    from src.data.news_data.yfinance_news import YFinanceNewsProvider

    result = YFinanceNewsProvider(retries=0, timeout_seconds=3.5).get_news(
        "MSFT",
        limit=10,
    )

    assert result["articles"][0]["title"] == "MSFT update"
    assert result["articles"][0]["publisher"] == "Example News"
    assert calls == {"ticker": "MSFT", "timeout": 3.5}
