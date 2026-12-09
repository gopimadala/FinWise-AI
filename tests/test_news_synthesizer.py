from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.news_synthesizer.agent import news_synthesizer_agent
from src.core.llm import LLMConfigurationError
from src.workflow.graph import build_graph


def _news_payload():
    return {
        "articles": [
            {
                "title": "AAPL announces an update",
                "publisher": "Example News",
                "summary": "The company reported an update.",
                "url": "https://example.com/aapl-update",
                "published_at": "2026-12-08T12:00:00+00:00",
                "source": "Alpha Vantage",
            }
        ],
        "source": "Alpha Vantage",
        "freshness": "provider news feed",
    }


def test_news_agent_generates_grounded_answer_with_citations():
    chat_model = Mock()
    chat_model.invoke.return_value = SimpleNamespace(
        content="AAPL published an update. This may attract investor attention."
    )
    news_service = Mock()
    news_service.get_news.return_value = _news_payload()

    update = news_synthesizer_agent(
        {
            "query": "Summarize AAPL news",
            "messages": [HumanMessage(content="Summarize AAPL news")],
        },
        chat_model,
        news_service,
    )

    assert "AAPL" in update["responses"][0]
    assert "Sources:" in update["responses"][0]
    assert "https://example.com/aapl-update" in update["responses"][0]
    messages = chat_model.invoke.call_args.args[0]
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)


def test_news_agent_missing_query():
    update = news_synthesizer_agent({"query": "  "}, Mock())

    assert "topic or ticker" in update["responses"][0].lower()


def test_news_agent_handles_missing_llm(monkeypatch):
    monkeypatch.setattr(
        "src.agents.news_synthesizer.agent.get_chat_model",
        Mock(side_effect=LLMConfigurationError("missing credential")),
    )
    news_service = Mock()
    news_service.get_news.return_value = _news_payload()

    update = news_synthesizer_agent(
        {"query": "AAPL news"},
        news_service=news_service,
    )

    assert "AAPL announces an update" in update["responses"][0]
    assert "Sources:" in update["responses"][0]


def test_news_agent_handles_provider_failure():
    chat_model = Mock()
    news_service = Mock()
    news_service.get_news.return_value = {
        "error": "Financial news is currently unavailable."
    }

    update = news_synthesizer_agent(
        {"query": "Technology news"},
        chat_model,
        news_service,
    )

    assert "currently unavailable" in update["responses"][0].lower()
    assert "No article facts" in update["responses"][0]


def test_news_agent_handles_provider_exception():
    news_service = Mock()
    news_service.get_news.side_effect = RuntimeError("network unavailable")

    update = news_synthesizer_agent(
        {"query": "Market news"},
        Mock(),
        news_service,
    )

    assert "unavailable" in update["responses"][0].lower()


def test_news_agent_rejects_success_with_malformed_articles():
    chat_model = Mock()
    news_service = Mock()
    news_service.get_news.return_value = {
        "articles": [
            {
                "title": "Invalid source",
                "publisher": "Unknown",
                "summary": "",
                "url": "http://example.com/article",
                "published_at": "",
                "source": "Unknown",
            }
        ],
        "source": "Unknown",
        "freshness": "provider news feed",
    }

    update = news_synthesizer_agent(
        {"query": "Market news"},
        chat_model,
        news_service,
    )

    assert "no usable articles" in update["responses"][0].lower()
    chat_model.invoke.assert_not_called()


@pytest.mark.parametrize("content", ["", None, []])
def test_news_agent_handles_empty_model_response(content):
    chat_model = Mock()
    chat_model.invoke.return_value = SimpleNamespace(content=content)
    news_service = Mock()
    news_service.get_news.return_value = _news_payload()

    update = news_synthesizer_agent(
        {"query": "AAPL news"},
        chat_model,
        news_service,
    )

    assert "AAPL announces an update" in update["responses"][0]


def test_news_agent_handles_model_failure_with_deterministic_summary():
    chat_model = Mock()
    chat_model.invoke.side_effect = RuntimeError("model unavailable")
    news_service = Mock()
    news_service.get_news.return_value = _news_payload()

    update = news_synthesizer_agent(
        {"query": "AAPL news"},
        chat_model,
        news_service,
    )

    assert "Recent financial news" in update["responses"][0]
    assert "2026-12-08" in update["responses"][0]


def test_news_agent_workflow_invokes_real_agent(monkeypatch):
    monkeypatch.setattr(
        "src.agents.news_synthesizer.agent.get_financial_news",
        Mock(return_value=_news_payload()),
    )
    chat_model = Mock()
    chat_model.invoke.return_value = SimpleNamespace(
        content="AAPL reported an update. Potential market relevance is uncertain."
    )
    workflow = build_graph(chat_model)

    result = workflow.invoke(
        {
            "messages": [HumanMessage(content="Summarize AAPL news")],
            "query": "Summarize AAPL news",
            "responses": [],
            "errors": [],
        }
    )

    assert result["intent"].value == "news"
    assert "AAPL" in result["final_response"]
