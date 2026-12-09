"""End-to-end workflow scenarios for the Day 14 demonstration."""

from unittest.mock import Mock

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from src.core.llm import LLMConfigurationError
from src.models.schemas import RouteIntent
from src.workflow.graph import build_graph


@pytest.mark.parametrize(
    ("query", "route", "response_text"),
    [
        ("Explain compound interest", "finance_qa", "Compound interest education"),
        (
            "Analyze my portfolio allocation",
            "portfolio",
            "Portfolio allocation education",
        ),
        ("Explain AAPL stock performance", "market", "AAPL market education"),
        ("Plan retirement savings", "goal_planning", "Savings goal education"),
        ("Summarize today's financial news", "news", "Financial news education"),
        ("Explain a tax deduction", "tax", "Tax deduction education"),
    ],
)
def test_demo_scenarios_route_to_the_expected_agent(
    monkeypatch,
    query,
    route,
    response_text,
):
    monkeypatch.setattr(
        "src.agents.orchestrator.get_chat_model",
        Mock(side_effect=LLMConfigurationError("missing credential")),
    )
    monkeypatch.setattr(
        "src.agents.synthesizer.get_chat_model",
        Mock(side_effect=LLMConfigurationError("missing credential")),
    )

    agent_names = {
        "finance_qa": "finance_qa_agent",
        "portfolio": "portfolio_analysis_agent",
        "market": "market_analysis_agent",
        "goal_planning": "goal_planning_agent",
        "news": "news_synthesizer_agent",
        "tax": "tax_education_agent",
    }
    for agent_name in agent_names.values():
        monkeypatch.setattr(
            f"src.workflow.graph.{agent_name}",
            lambda _state, *_args, response=response_text: {
                "responses": [response],
            },
        )

    result = build_graph().invoke(
        {
            "messages": [HumanMessage(content=query)],
            "query": query,
            "responses": [],
            "errors": [],
        }
    )

    assert result["intent"].value == route
    assert response_text in result["final_response"]
    assert "Educational use only" in result["final_response"]


def test_demo_scenario_routes_to_multiple_agents(monkeypatch):
    monkeypatch.setattr(
        "src.agents.orchestrator.get_chat_model",
        Mock(side_effect=LLMConfigurationError("missing credential")),
    )
    monkeypatch.setattr(
        "src.agents.synthesizer.get_chat_model",
        Mock(side_effect=LLMConfigurationError("missing credential")),
    )
    monkeypatch.setattr(
        "src.workflow.graph.market_analysis_agent",
        lambda *_args: {"responses": ["AAPL market education"]},
    )
    monkeypatch.setattr(
        "src.workflow.graph.tax_education_agent",
        lambda *_args: {"responses": ["Tax deduction education"]},
    )

    result = build_graph().invoke(
        {
            "messages": [
                HumanMessage(
                    content="Compare AAPL market performance and tax deductions"
                )
            ],
            "query": "Compare AAPL market performance and tax deductions",
            "responses": [],
            "errors": [],
        }
    )

    assert result["routes"] == [RouteIntent.TAX, RouteIntent.MARKET]
    assert "AAPL market education" in result["final_response"]
    assert "Tax deduction education" in result["final_response"]


def test_demo_scenario_rejects_unknown_request(monkeypatch):
    monkeypatch.setattr(
        "src.agents.orchestrator.get_chat_model",
        Mock(side_effect=LLMConfigurationError("missing credential")),
    )

    result = build_graph().invoke(
        {
            "messages": [HumanMessage(content="Tell me a joke")],
            "query": "Tell me a joke",
            "responses": [],
            "errors": [],
        }
    )

    assert result["intent"] == RouteIntent.UNKNOWN
    assert "cannot safely route" in result["final_response"].lower()


def test_demo_scenarios_preserve_multi_turn_session(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "src.agents.orchestrator.get_chat_model",
        Mock(side_effect=LLMConfigurationError("missing credential")),
    )
    monkeypatch.setattr(
        "src.agents.synthesizer.get_chat_model",
        Mock(side_effect=LLMConfigurationError("missing credential")),
    )
    monkeypatch.setattr(
        "src.workflow.graph.finance_qa_agent",
        lambda state, *_args: {"responses": [state["query"]]},
    )

    database_path = tmp_path / "demo-checkpoints.sqlite3"
    thread_id = "demo-session"
    with SqliteSaver.from_conn_string(str(database_path)) as checkpoint:
        workflow = build_graph(checkpointer=checkpoint)
        first = workflow.invoke(
            {
                "messages": [HumanMessage(content="Explain inflation")],
                "query": "Explain inflation",
                "responses": [],
                "errors": [],
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        second = workflow.invoke(
            {
                "messages": [HumanMessage(content="Explain inflation again")],
                "query": "Explain inflation again",
                "responses": [],
                "errors": [],
            },
            config={"configurable": {"thread_id": thread_id}},
        )

    assert first["intent"] == RouteIntent.FINANCE_QA
    assert second["intent"] == RouteIntent.FINANCE_QA
    assert "Explain inflation again" in second["final_response"]
