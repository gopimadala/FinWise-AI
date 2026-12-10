from unittest.mock import Mock

import pytest

from src.models.schemas import GoalInput, PortfolioInput
from src.web_app.charts import (
    goal_projection_chart,
    market_history_chart,
    portfolio_allocation_chart,
)
from src.web_app.components.chat import (
    format_agent_labels,
    send_chat_query,
)
from src.web_app.components.goal_planner import build_goal_chart
from src.web_app.components.market_dashboard import (
    extract_valid_history,
    normalize_ticker,
)
from src.web_app.components.portfolio_dashboard import (
    parse_holdings,
    parse_portfolio_input,
)


def test_send_chat_query_passes_structured_portfolio(monkeypatch):
    run_query = Mock(return_value="Portfolio analysis")
    monkeypatch.setattr(
        "src.web_app.components.chat.run_query",
        run_query,
    )
    portfolio = PortfolioInput.model_validate(
        {"holdings": [{"ticker": "AAPL", "value": 100}]}
    )

    response = send_chat_query(
        "Analyze this portfolio",
        "session-123",
        portfolio=portfolio,
    )

    assert response == "Portfolio analysis"
    run_query.assert_called_once_with(
        "Analyze this portfolio",
        "session-123",
        portfolio=portfolio,
        goal=None,
    )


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
    assert format_agent_labels(["market", "tax"]) == ("Market analysis, Tax education")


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


def test_parse_portfolio_input_returns_pydantic_schema():
    portfolio = parse_portfolio_input("AAPL,5000\nMSFT,3000\nAAPL,1000")

    assert isinstance(portfolio, PortfolioInput)
    assert {holding.ticker: holding.value for holding in portfolio.holdings} == {
        "AAPL": 6000.0,
        "MSFT": 3000.0,
    }


def test_parse_holdings_trims_ticker_whitespace():
    holdings = parse_holdings("  brk.b  ,100\nMSFT,300")

    assert holdings == [("BRK.B", 0.25), ("MSFT", 0.75)]


def test_normalize_ticker():
    assert normalize_ticker("  brk.b $ ") == "BRK.B"


def test_extract_valid_history_filters_malformed_rows():
    history = {
        "history": [
            {"date": "2026-12-01", "close": 100.0},
            {"date": "", "close": 101.0},
            {"date": "2026-12-02", "close": "not-a-price"},
            {"date": "2026-12-03", "close": float("inf")},
            "malformed",
        ]
    }

    assert extract_valid_history(history) == [
        ("2026-12-01", 100.0),
    ]


def test_portfolio_chart_contains_normalized_values():
    figure = portfolio_allocation_chart([("AAPL", 0.6), ("MSFT", 0.4)])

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


def test_goal_projection_chart_contains_projection():
    figure = goal_projection_chart(
        [1.0, 2.0],
        [110.0, 121.0],
        target_amount=150.0,
        goal_name="Example vacation",
    )

    assert list(figure.data[0].x) == [1.0, 2.0]
    assert list(figure.data[0].y) == [110.0, 121.0]
    assert figure.data[0].name == "Example vacation balance"
    assert figure.layout.yaxis.tickformat == "$,.0f"
    assert len(figure.data) == 2
    assert list(figure.data[1].y) == [150.0, 150.0]


def test_build_goal_chart_includes_current_savings_at_month_zero():
    goal = GoalInput(
        target_amount=12000,
        current_savings=3000,
        years=1,
        assumed_annual_return=0,
    )

    figure = build_goal_chart(goal, "Emergency fund")

    assert next(iter(figure.data[0].x)) == 0
    assert next(iter(figure.data[0].y)) == 3000
