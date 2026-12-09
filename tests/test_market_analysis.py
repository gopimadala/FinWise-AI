from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.market_analysis.agent import market_analysis_agent
from src.core.llm import LLMConfigurationError


def test_market_agent_generates_answer_with_provider_context():
    chat_model = Mock()
    chat_model.invoke.return_value = SimpleNamespace(
        content="AAPL closed at 210.25 based on Alpha Vantage end-of-day data."
    )
    market_service = Mock()
    market_service.get_quote.return_value = {
        "ticker": "AAPL",
        "price": 210.25,
        "change": 1.25,
        "change_percent": "0.60%",
        "timestamp": "2026-12-03",
        "source": "Alpha Vantage",
        "freshness": "daily historical end-of-day data",
    }
    market_service.get_history.return_value = {
        "ticker": "AAPL",
        "history": [{"date": "2026-12-03", "close": 210.25}],
        "timestamp": "2026-12-03",
        "source": "Alpha Vantage",
        "freshness": "daily historical end-of-day data",
    }

    update = market_analysis_agent(
        {
            "query": "Explain AAPL performance",
            "messages": [HumanMessage(content="Explain AAPL performance")],
        },
        chat_model,
        market_service,
    )

    assert "210.25" in update["responses"][0]
    assert update["market"]["quote"]["price"] == 210.25
    assert update["market"]["history"]["history"] == [
        {"date": "2026-12-03", "close": 210.25}
    ]
    messages = chat_model.invoke.call_args.args[0]
    assert isinstance(messages[0], SystemMessage)
    assert "Alpha Vantage" in messages[-1].content
    assert "2026-12-03" in messages[-1].content


def test_market_agent_handles_missing_query():
    update = market_analysis_agent({"query": "  "}, Mock())

    assert "ticker" in update["responses"][0].lower()


def test_market_agent_requires_ticker():
    update = market_analysis_agent(
        {"query": "What happened to the stock market?"},
        Mock(),
    )

    assert "ticker" in update["responses"][0].lower()


def test_market_agent_handles_missing_llm_configuration(monkeypatch):
    monkeypatch.setattr(
        "src.agents.market_analysis.agent.get_chat_model",
        Mock(side_effect=LLMConfigurationError("missing credential")),
    )

    update = market_analysis_agent(
        {"query": "Explain AAPL performance"},
    )

    assert "OPENAI_API_KEY" in update["responses"][0]


def test_market_agent_handles_provider_failure():
    chat_model = Mock()
    chat_model.invoke.return_value = SimpleNamespace(
        content="AAPL market data is currently unavailable."
    )
    market_service = Mock()
    market_service.get_quote.return_value = {
        "error": "Market data is currently unavailable."
    }
    market_service.get_history.return_value = {
        "error": "Historical market data is currently unavailable."
    }

    update = market_analysis_agent(
        {"query": "Explain AAPL performance"},
        chat_model,
        market_service,
    )

    prompt = chat_model.invoke.call_args.args[0][-1].content
    assert "Quote unavailable" in prompt
    assert "Historical data unavailable" in prompt
    assert "AAPL" in update["responses"][0]


def test_market_agent_handles_provider_exception():
    chat_model = Mock()
    chat_model.invoke.return_value = SimpleNamespace(
        content="I cannot explain the data because it is unavailable."
    )
    market_service = Mock()
    market_service.get_quote.side_effect = RuntimeError("network unavailable")
    market_service.get_history.side_effect = RuntimeError("network unavailable")

    update = market_analysis_agent(
        {"query": "Explain AAPL performance"},
        chat_model,
        market_service,
    )

    assert "unavailable" in update["responses"][0].lower()


@pytest.mark.parametrize("content", ["", None, []])
def test_market_agent_handles_empty_model_response(content):
    chat_model = Mock()
    chat_model.invoke.return_value = SimpleNamespace(content=content)
    market_service = Mock()
    market_service.get_quote.return_value = {"error": "No quote"}
    market_service.get_history.return_value = {"error": "No history"}

    update = market_analysis_agent(
        {"query": "What is MSFT price?"},
        chat_model,
        market_service,
    )

    assert "did not produce" in update["responses"][0].lower()
