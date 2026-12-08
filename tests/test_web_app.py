from unittest.mock import Mock

import pytest

from src.web_app.charts import market_history_chart, portfolio_allocation_chart
from src.web_app.components.chat import (
    format_agent_labels,
    send_chat_query,
)
from src.web_app.components.market_dashboard import normalize_ticker
from src.web_app.components.portfolio_dashboard import parse_holdings


def test_send_chat_query_passes_session_id(monkeypatch):
    run_query = Mock(return_value="A response")
    monkeypatch.setattr(
        "src.web_app.components.chat.run_query",
        run_query,
    )

    response = send_chat_query("Explain inflation", "session-123")

    assert response == "A response"
    run_query.assert_called_once_with("Explain inflation", "session-123")


def test_format_agent_labels_names_all_routed_agents():
    assert format_agent_labels(["market", "tax"]) == (
        "Market analysis, Tax education"
    )


def test_parse_holdings_normalizes_values():
    holdings = parse_holdings("AAPL,5000\nMSFT,3000\nBND,2000")

    assert holdings == [
        ("AAPL", 0.5),
        ("MSFT", 0.3),
        ("BND", 0.2),
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", []),
        ("AAPL,not-a-number", []),
        ("AAPL,-10", []),
        ("invalid line", []),
    ],
)
def test_parse_holdings_rejects_invalid_input(text, expected):
    assert parse_holdings(text) == expected


def test_parse_holdings_combines_duplicate_tickers():
    holdings = parse_holdings("AAPL,100\nAAPL,300")

    assert holdings == [("AAPL", 1.0)]


def test_parse_holdings_trims_ticker_whitespace():
    holdings = parse_holdings("  brk.b  ,100\nMSFT,300")

    assert holdings == [("BRK.B", 0.25), ("MSFT", 0.75)]


def test_normalize_ticker():
    assert normalize_ticker("  brk.b $ ") == "BRK.B"


def test_portfolio_chart_contains_normalized_values():
    figure = portfolio_allocation_chart(
        [("AAPL", 0.6), ("MSFT", 0.4)]
    )

    assert figure.data[0].labels == ("AAPL", "MSFT")
    assert figure.data[0].values == (0.6, 0.4)


def test_market_history_chart_contains_series():
    figure = market_history_chart(
        ["2026-12-01", "2026-12-02"],
        [100.0, 102.5],
        "AAPL",
    )

    assert figure.data[0].name == "AAPL"
    assert list(figure.data[0].y) == [100.0, 102.5]
