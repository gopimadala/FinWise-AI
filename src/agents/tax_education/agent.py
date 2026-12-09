"""Tax education agent."""

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.tax_education.tools import get_irs_resources
from src.core.llm import LLMConfigurationError, get_chat_model
from src.core.prompts import TAX_EDUCATION_SYSTEM_PROMPT
from src.models.schemas import AgentResponseMetadata, RouteIntent
from src.workflow.state import FinWiseState

logger = logging.getLogger(__name__)


def _extract_response_content(result: object) -> str:
    content = getattr(result, "content", result)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
            elif isinstance(item, str):
                text_parts.append(item)
        return "".join(text_parts).strip()
    return str(content).strip() if content is not None else ""


def _build_resource_context(resources: list[dict[str, str]]) -> tuple[str, list[str]]:
    usable_context: list[str] = []
    citations: list[str] = []

    for resource in resources:
        title = resource.get("title", "IRS resource")
        url = resource.get("url", "")
        text = resource.get("text", "").strip()
        if text and url:
            usable_context.append(f"Source: {title}\nURL: {url}\nContent: {text}")
            citations.append(f"- {title}: {url}")

    context = "\n\n".join(usable_context)
    return context, citations


def tax_education_agent(
    state: FinWiseState,
    chat_model: BaseChatModel | None = None,
    resource_retriever=get_irs_resources,
) -> dict:
    """Explain a tax topic using allowlisted IRS resources."""
    query = state.get("query", "").strip()
    if not query:
        return {
            "responses": [
                "Please provide a tax concept or question you would like explained."
            ],
            "response_metadata": [
                AgentResponseMetadata(route=RouteIntent.TAX, unavailable=True)
            ],
        }

    if chat_model is None:
        try:
            chat_model = get_chat_model()
        except LLMConfigurationError as exc:
            logger.warning("Tax Education LLM configuration unavailable: %s", exc)
            return {
                "responses": [
                    (
                        "The Tax Education agent is unavailable because an OpenAI API "
                        "configuration is not set. "
                        "Please configure OPENAI_API_KEY and try again."
                    )
                ],
                "response_metadata": [
                    AgentResponseMetadata(route=RouteIntent.TAX, unavailable=True)
                ],
            }

    try:
        resources = resource_retriever(query)
    except Exception:
        logger.exception("IRS resource retrieval failed.")
        resources = []

    resource_context, citations = _build_resource_context(resources)
    retrieval_note = (
        f"Trusted IRS context is available below:\n{resource_context}"
        if resource_context
        else (
            "No usable IRS context was retrieved. Do not claim current tax limits, "
            "rates, deadlines, or eligibility rules. Explain only safe general concepts "
            "and direct the user to IRS.gov."
        )
    )

    conversation_messages = list(state.get("messages", []))
    if not conversation_messages:
        conversation_messages = [HumanMessage(content=query)]

    prompt_messages = [
        SystemMessage(content=TAX_EDUCATION_SYSTEM_PROMPT),
        *conversation_messages,
        HumanMessage(
            content=(
                f"Tax question: {query}\n\n"
                f"{retrieval_note}\n\n"
                "Answer as general education. Cite every IRS source used."
            )
        ),
    ]

    try:
        result = chat_model.invoke(prompt_messages)
    except Exception:
        logger.exception("Tax Education model invocation failed.")
        return {
            "responses": [
                (
                    "I could not generate a Tax Education response because the language "
                    "model service is currently unavailable. Please try again."
                )
            ],
            "response_metadata": [
                AgentResponseMetadata(route=RouteIntent.TAX, unavailable=True)
            ],
        }

    answer = _extract_response_content(result)
    if not answer:
        logger.warning("Tax Education model returned an empty response.")
        return {
            "responses": [
                (
                    "The Tax Education agent did not produce a response. "
                    "Please rephrase the question and try again."
                )
            ],
            "response_metadata": [
                AgentResponseMetadata(route=RouteIntent.TAX, unavailable=True)
            ],
        }

    if citations:
        answer = f"{answer}\n\nSources:\n" + "\n".join(citations)

    return {
        "responses": [answer],
        "response_metadata": [
            AgentResponseMetadata(
                route=RouteIntent.TAX,
                unavailable=not citations,
                source_references=citations,
            )
        ],
    }
