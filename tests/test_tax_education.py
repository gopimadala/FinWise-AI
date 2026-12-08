from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.tax_education.agent import tax_education_agent
from src.agents.tax_education.tools import (
    fetch_irs_resource,
    is_allowed_irs_url,
    select_irs_resources,
)
from src.core.llm import LLMConfigurationError
from src.workflow.graph import build_graph


def test_select_irs_resources_matches_common_tax_topics():
    resources = select_irs_resources("Explain Roth IRA contribution rules")

    assert resources
    assert (
        "ira" in resources[0]["title"].lower()
        or "retirement" in resources[0]["title"].lower()
    )


def test_select_irs_resources_defaults_to_general_publication():
    resources = select_irs_resources("Tell me about unusual tax bookkeeping")

    assert resources
    assert resources[0]["url"].startswith("https://www.irs.gov/")


def test_irs_url_allowlist_rejects_untrusted_url():
    assert is_allowed_irs_url("https://www.irs.gov/filing")
    assert not is_allowed_irs_url("https://example.com/filing")


def test_fetch_irs_resource_rejects_unallowlisted_url():
    result = fetch_irs_resource("Example", "https://example.com/tax")

    assert result["error"] == "Resource URL is not allowlisted."


def test_fetch_irs_resource_parses_visible_text(monkeypatch):
    response = Mock()
    response.status = 200
    response.headers.get_content_charset.return_value = "utf-8"
    response.geturl.return_value = "https://www.irs.gov/filing"
    response.read.return_value = (
        b"<html><style>.hidden{}</style><main>IRS filing information</main>"
        b"<footer>Footer</footer></html>"
    )
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(
        "src.agents.tax_education.tools.urlopen",
        Mock(return_value=response),
    )

    result = fetch_irs_resource(
        "IRS: Filing requirements",
        "https://www.irs.gov/filing",
    )

    assert result["text"] == "IRS filing information"


def test_tax_agent_generates_answer_with_irs_citation():
    chat_model = Mock()
    chat_model.invoke.return_value = SimpleNamespace(
        content="An IRA is a tax-advantaged individual retirement arrangement."
    )
    resource_retriever = Mock(
        return_value=[
            {
                "title": "IRS: Individual retirement arrangements",
                "url": "https://www.irs.gov/retirement-plans/individual-retirement-arrangements-iras",
                "text": "IRAs can provide tax advantages.",
            }
        ]
    )

    update = tax_education_agent(
        {
            "query": "What is an IRA?",
            "messages": [HumanMessage(content="What is an IRA?")],
        },
        chat_model,
        resource_retriever,
    )

    assert "tax-advantaged" in update["responses"][0]
    assert "Sources:" in update["responses"][0]
    assert "irs.gov" in update["responses"][0]
    messages = chat_model.invoke.call_args.args[0]
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)


def test_tax_agent_handles_missing_query():
    update = tax_education_agent({"query": "  "}, Mock())

    assert "provide a tax" in update["responses"][0].lower()


def test_tax_agent_handles_missing_llm_configuration(monkeypatch):
    monkeypatch.setattr(
        "src.agents.tax_education.agent.get_chat_model",
        Mock(side_effect=LLMConfigurationError("missing credential")),
    )

    update = tax_education_agent({"query": "Explain tax credits"})

    assert "OPENAI_API_KEY" in update["responses"][0]


def test_tax_agent_handles_provider_failure():
    chat_model = Mock()
    chat_model.invoke.side_effect = RuntimeError("provider unavailable")

    update = tax_education_agent(
        {"query": "Explain tax credits"},
        chat_model,
        lambda query: [],
    )

    assert "currently unavailable" in update["responses"][0].lower()


@pytest.mark.parametrize("content", ["", None, []])
def test_tax_agent_handles_empty_model_response(content):
    chat_model = Mock()
    chat_model.invoke.return_value = SimpleNamespace(content=content)

    update = tax_education_agent(
        {"query": "What is a tax deduction?"},
        chat_model,
        lambda query: [],
    )

    assert "did not produce a response" in update["responses"][0].lower()


def test_tax_agent_handles_resource_retrieval_failure():
    chat_model = Mock()
    chat_model.invoke.return_value = SimpleNamespace(
        content="A tax credit may reduce the amount of tax owed."
    )

    update = tax_education_agent(
        {"query": "What is a tax credit?"},
        chat_model,
        lambda query: (_ for _ in ()).throw(RuntimeError("network unavailable")),
    )

    assert "tax credit" in update["responses"][0].lower()
    prompt = chat_model.invoke.call_args.args[0][-1].content
    assert "No usable IRS context was retrieved" in prompt


def test_tax_agent_workflow_invokes_real_agent(monkeypatch):
    monkeypatch.setattr(
        "src.agents.tax_education.agent.get_irs_resources",
        lambda query: [
            {
                "title": "IRS: Credits and deductions",
                "url": "https://www.irs.gov/credits-deductions",
                "text": "Tax credits and deductions reduce taxes in different ways.",
            }
        ],
    )
    chat_model = Mock()
    chat_model.invoke.return_value = SimpleNamespace(
        content="A tax deduction reduces taxable income."
    )
    workflow = build_graph(chat_model)

    result = workflow.invoke(
        {
            "messages": [HumanMessage(content="Explain a tax deduction")],
            "query": "Explain a tax deduction",
            "responses": [],
            "errors": [],
        }
    )

    assert "tax deduction" in result["final_response"].lower()
