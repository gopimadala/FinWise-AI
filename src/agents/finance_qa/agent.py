"""Finance education question-and-answer agent."""

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.core.llm import LLMConfigurationError, get_chat_model
from src.core.prompts import FINANCE_QA_SYSTEM_PROMPT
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
) -> dict:
    """Answer a general financial education question."""
    query = state.get("query", "").strip()
    if not query:
        return {
            "responses": [
                "Please provide a financial concept or question you would like explained."
            ]
        }

    if chat_model is None:
        try:
            chat_model = get_chat_model()
        except LLMConfigurationError as exc:
            logger.warning("Finance Q&A LLM configuration unavailable: %s", exc)
            return {
                "responses": [
                    "The Finance Q&A agent is unavailable because an OpenAI API "
                    "configuration is not set. Please configure OPENAI_API_KEY and try again."
                ]
            }

    conversation_messages = list(state.get("messages", []))
    if not conversation_messages:
        conversation_messages = [HumanMessage(content=query)]

    prompt_messages = [
        SystemMessage(content=FINANCE_QA_SYSTEM_PROMPT),
        *conversation_messages,
    ]

    try:
        result = chat_model.invoke(prompt_messages)
    except Exception:
        logger.exception("Finance Q&A model invocation failed.")
        return {
            "responses": [
                "I could not generate a Finance Q&A response because the language model "
                "service is currently unavailable. Please try again."
            ]
        }

    answer = _extract_response_content(result)
    if not answer:
        logger.warning("Finance Q&A model returned an empty response.")
        return {
            "responses": [
                "The Finance Q&A agent did not produce a response. Please rephrase "
                "the question and try again."
            ]
        }

    return {"responses": [answer]}
