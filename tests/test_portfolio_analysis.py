import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from src.agents.portfolio_analysis.agent import portfolio_analysis_agent
from src.agents.portfolio_analysis.tools import (
    analyze_concentration,
    calculate_portfolio_allocation,
    parse_portfolio_holdings,
)
from src.core.llm import LLMConfigurationError
from src.models.schemas import PortfolioInput


def test_parse_portfolio_holdings_combines_duplicates():
    portfolio = parse_portfolio_holdings("AAPL,100\nAAPL,300\nMSFT,600")

    assert [holding.ticker for holding in portfolio.holdings] == [
        "AAPL",
        "MSFT",
    ]
    assert portfolio.holdings[0].value == 400


def test_calculate_portfolio_allocation():
    analysis = calculate_portfolio_allocation(
        {
            "AAPL": 5000,
            "MSFT": 3000,
            "BND": 2000,
        }
    )

    assert analysis.total_value == 10000
    assert analysis.allocations[0].ticker == "AAPL"
    assert analysis.allocations[0].weight == pytest.approx(0.50)
    assert analysis.largest_holding == "AAPL"
    assert analysis.largest_weight == pytest.approx(0.50)
    assert analysis.top_three_weight == pytest.approx(1.0)
    assert analysis.herfindahl_hirschman_index == pytest.approx(0.38)
    assert analysis.effective_number_of_holdings == pytest.approx(2.631578947368421)


def test_parse_portfolio_percent_summary():
    portfolio = parse_portfolio_holdings("AAPL:50%; MSFT:30%; BND:20%")

    assert len(portfolio.holdings) == 3
    assert {holding.ticker: holding.value for holding in portfolio.holdings} == {
        "AAPL": 50,
        "MSFT": 30,
        "BND": 20,
    }


@pytest.mark.parametrize(
    "holdings",
    [
        "",
        "AAPL,not-a-number",
        "AAPL,-10",
        "invalid line",
    ],
)
def test_parse_portfolio_holdings_rejects_invalid_input(holdings):
    with pytest.raises((ValidationError, ValueError)):
        parse_portfolio_holdings(holdings)


def test_parse_portfolio_holdings_rejects_unsupported_type():
    with pytest.raises(TypeError, match="structured or text-based"):
        parse_portfolio_holdings(object())


def test_parse_portfolio_holdings_rejects_mixed_invalid_row():
    with pytest.raises(ValueError, match="Invalid holding value"):
        parse_portfolio_holdings("AAPL,5000\nMSFT,3O00")


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_portfolio_holding_rejects_non_finite_values(value):
    with pytest.raises(ValidationError, match="finite"):
        PortfolioInput.model_validate(
            {"holdings": [{"ticker": "AAPL", "value": value}]}
        )


def test_calculate_portfolio_rejects_overflowing_total():
    with pytest.raises(ValueError, match="finite"):
        calculate_portfolio_allocation(
            [
                ("AAPL", 1e308),
                ("MSFT", 1e308),
            ]
        )


def test_analyze_concentration_flags_high_concentration():
    concentration = analyze_concentration(
        [
            ("AAPL", 800),
            ("MSFT", 100),
            ("BND", 100),
        ]
    )

    assert concentration["largest_holding"] == "AAPL"
    assert concentration["largest_weight"] == pytest.approx(0.80)
    assert concentration["concentration_level"] == "High concentration"


def test_portfolio_agent_generates_deterministic_answer():
    update = portfolio_analysis_agent(
        {
            "query": "AAPL,5000\nMSFT,3000\nBND,2000",
            "messages": [HumanMessage(content="AAPL,5000\nMSFT,3000\nBND,2000")],
        },
        Mock(),
    )

    assert "AAPL: 50.00%" in update["responses"][0]
    assert "Top-three concentration" in update["responses"][0]
    assert (
        "not provide personalized investment recommendations"
        in (update["responses"][0])
    )


def test_portfolio_agent_passes_calculations_to_model():
    chat_model = Mock()
    chat_model.invoke.return_value = SimpleNamespace(
        content="AAPL is the largest listed holding."
    )

    update = portfolio_analysis_agent(
        {
            "query": "AAPL,5000\nMSFT,3000\nBND,2000",
        },
        chat_model,
    )

    assert update["responses"] == ["AAPL is the largest listed holding."]
    messages = chat_model.invoke.call_args.args[0]
    assert isinstance(messages[0], SystemMessage)
    assert "Calculated portfolio data" in messages[-1].content
    assert "AAPL" in messages[-1].content


def test_portfolio_agent_handles_missing_llm_configuration(monkeypatch):
    monkeypatch.setattr(
        "src.agents.portfolio_analysis.agent.get_chat_model",
        Mock(side_effect=LLMConfigurationError("missing credential")),
    )

    update = portfolio_analysis_agent(
        {
            "query": "AAPL,5000\nMSFT,3000\nBND,2000",
        }
    )

    assert "50.00%" in update["responses"][0]
    assert "Concentration level" in update["responses"][0]


def test_portfolio_agent_requires_holdings():
    update = portfolio_analysis_agent(
        {"query": "Analyze my portfolio"},
        Mock(),
    )

    assert "TICKER,VALUE" in update["responses"][0]


def test_portfolio_agent_accepts_state_portfolio_input():
    portfolio = PortfolioInput.model_validate(
        {
            "holdings": [
                {"ticker": "AAPL", "value": 100},
                {"ticker": "BND", "value": 100},
            ]
        }
    )

    update = portfolio_analysis_agent(
        {
            "query": "Analyze this portfolio",
            "portfolio": portfolio,
        },
        Mock(),
    )

    assert "AAPL: 50.00%" in update["responses"][0]
