from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.finance_qa.agent import finance_qa_agent
from src.core.llm import LLMConfigurationError
from src.rag.retriever import RetrievalResult
from src.workflow.graph import build_graph


def test_finance_qa_agent_generates_answer_from_llm():
    chat_model = Mock()
    chat_model.invoke.return_value = SimpleNamespace(
        content="Inflation measures the increase in overall prices over time."
    )

    update = finance_qa_agent(
        {
            "query": "What is inflation?",
            "messages": [HumanMessage(content="What is inflation?")],
        },
        chat_model,
    )

    assert (
        "Inflation measures the increase in overall prices over time."
        in (update["responses"][0])
    )
    assert "Sources:" in update["responses"][0]
    assert update["response_metadata"][0].route.value == "finance_qa"
    assert update["response_metadata"][0].source_references
    messages = chat_model.invoke.call_args.args[0]
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)


def test_finance_qa_agent_handles_missing_query():
    update = finance_qa_agent({"query": "  "}, Mock())

    assert "provide a financial" in update["responses"][0].lower()


def test_finance_qa_agent_handles_missing_llm_configuration(monkeypatch):
    monkeypatch.setattr(
        "src.agents.finance_qa.agent.get_chat_model",
        Mock(side_effect=LLMConfigurationError("missing credential")),
    )

    update = finance_qa_agent({"query": "Explain compound interest"})

    assert "OPENAI_API_KEY" in update["responses"][0]


def test_finance_qa_agent_handles_provider_failure():
    chat_model = Mock()
    chat_model.invoke.side_effect = RuntimeError("provider unavailable")

    update = finance_qa_agent({"query": "Explain compound interest"}, chat_model)

    assert "currently unavailable" in update["responses"][0].lower()


@pytest.mark.parametrize(
    "content",
    [
        "",
        None,
        [],
    ],
)
def test_finance_qa_agent_handles_empty_model_response(content):
    chat_model = Mock()
    chat_model.invoke.return_value = SimpleNamespace(content=content)

    update = finance_qa_agent({"query": "What is diversification?"}, chat_model)

    assert "did not produce a response" in update["responses"][0].lower()


def test_finance_qa_agent_adds_retrieved_source_context():
    chat_model = Mock()
    chat_model.invoke.return_value = SimpleNamespace(
        content="Diversification spreads investments across exposures."
    )
    retriever = Mock()
    retriever.retrieve.return_value = [
        RetrievalResult(
            text="Diversification spreads investments across assets.",
            title="Diversification",
            source="diversification.txt",
            chunk_id="chunk-1",
            score=0.25,
        )
    ]

    update = finance_qa_agent(
        {"query": "What is diversification?", "messages": []},
        chat_model,
        retriever,
    )

    assert "Diversification" in update["responses"][0]
    messages = chat_model.invoke.call_args.args[0]
    prompt_text = "\n".join(str(message.content) for message in messages)
    assert "Trusted financial knowledge retrieved" in prompt_text
    assert "diversification.txt" in prompt_text


def test_finance_qa_agent_continues_when_retrieval_fails():
    chat_model = Mock()
    chat_model.invoke.return_value = SimpleNamespace(
        content="General diversification guidance."
    )
    retriever = Mock()
    retriever.retrieve.side_effect = RuntimeError("Chroma unavailable")

    update = finance_qa_agent(
        {"query": "What is diversification?", "messages": []},
        chat_model,
        retriever,
    )

    assert "General diversification guidance." in update["responses"]
    messages = chat_model.invoke.call_args.args[0]
    prompt_text = "\n".join(str(message.content) for message in messages)
    assert "Trusted financial knowledge retrieved" not in prompt_text


def test_finance_qa_workflow_invokes_real_agent(monkeypatch):
    monkeypatch.setattr(
        "src.agents.orchestrator.get_chat_model",
        Mock(side_effect=LLMConfigurationError("missing credential")),
    )
    chat_model = Mock()
    chat_model.invoke.return_value = SimpleNamespace(
        content="Compound interest means earned interest starts earning interest too."
    )
    workflow = build_graph(chat_model)

    result = workflow.invoke(
        {
            "messages": [HumanMessage(content="Explain compound interest")],
            "query": "Explain compound interest",
            "responses": [],
            "errors": [],
        }
    )

    assert "compound interest" in result["final_response"].lower()
