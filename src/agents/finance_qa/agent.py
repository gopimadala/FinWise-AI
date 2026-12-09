"""Finance education question-and-answer agent."""

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.finance_qa.tools import retrieve_financial_knowledge
from src.core.llm import LLMConfigurationError, get_chat_model
from src.core.prompts import FINANCE_QA_SYSTEM_PROMPT
from src.models.schemas import AgentResponseMetadata, RouteIntent
from src.rag.retriever import RAGRetriever, RetrievalResult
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


def finance_qa_agent(
    state: FinWiseState,
    chat_model: BaseChatModel | None = None,
    retriever: RAGRetriever | None = None,
) -> dict:
    """Answer a general financial education question."""
    query = state.get("query", "").strip()
    if not query:
        return {
            "responses": [
                "Please provide a financial concept or question you would like explained."
            ],
            "response_metadata": [
                AgentResponseMetadata(
                    route=RouteIntent.FINANCE_QA,
                    unavailable=True,
                )
            ],
        }

    if chat_model is None:
        try:
            chat_model = get_chat_model()
        except LLMConfigurationError as exc:
            logger.warning("Finance Q&A LLM configuration unavailable: %s", exc)
            return {
                "responses": [
                    (
                        "The Finance Q&A agent is unavailable because an OpenAI API "
                        "configuration is not set. Please configure OPENAI_API_KEY and "
                        "try again."
                    )
                ],
                "response_metadata": [
                    AgentResponseMetadata(
                        route=RouteIntent.FINANCE_QA,
                        unavailable=True,
                    )
                ],
            }

    conversation_messages = list(state.get("messages", []))
    if not conversation_messages:
        conversation_messages = [HumanMessage(content=query)]

    retrieved_documents: list[RetrievalResult] = retrieve_financial_knowledge(
        query,
        retriever=retriever,
    )
    retrieval_context = ""
    if retrieved_documents:
        context_rows = [
            (f"[Source {index}: {document.title} | {document.source}]\n{document.text}")
            for index, document in enumerate(retrieved_documents, start=1)
        ]
        retrieval_context = (
            "\n\nTrusted financial knowledge retrieved for this answer:\n"
            + "\n\n".join(context_rows)
            + "\n\nUse only these retrieved facts when they are relevant. "
            "Cite the source title and source path for each factual claim."
        )

    prompt_messages = [
        SystemMessage(content=FINANCE_QA_SYSTEM_PROMPT),
        *conversation_messages,
    ]
    if retrieval_context:
        prompt_messages.append(HumanMessage(content=retrieval_context))

    try:
        result = chat_model.invoke(prompt_messages)
    except Exception:
        logger.exception("Finance Q&A model invocation failed.")
        return {
            "responses": [
                (
                    "I could not generate a Finance Q&A response because the language "
                    "model service is currently unavailable. Please try again."
                )
            ],
            "response_metadata": [
                AgentResponseMetadata(
                    route=RouteIntent.FINANCE_QA,
                    unavailable=True,
                )
            ],
        }

    answer = _extract_response_content(result)
    if not answer:
        logger.warning("Finance Q&A model returned an empty response.")
        return {
            "responses": [
                (
                    "The Finance Q&A agent did not produce a response. Please rephrase "
                    "the question and try again."
                )
            ],
            "response_metadata": [
                AgentResponseMetadata(
                    route=RouteIntent.FINANCE_QA,
                    unavailable=True,
                )
            ],
        }

    source_references = [
        f"{document.title} | {document.source}" for document in retrieved_documents
    ]
    if source_references:
        answer = f"{answer}\n\nSources:\n" + "\n".join(
            f"- {source}" for source in source_references
        )
    return {
        "responses": [answer],
        "response_metadata": [
            AgentResponseMetadata(
                route=RouteIntent.FINANCE_QA,
                source_references=source_references,
            )
        ],
    }
