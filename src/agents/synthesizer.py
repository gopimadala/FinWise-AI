"""Combine specialist agent results into a user-facing response."""

import logging

from langchain_core.language_models import BaseChatModel

from src.core.llm import LLMConfigurationError, get_chat_model
from src.workflow.state import FinWiseState

logger = logging.getLogger(__name__)


def synthesizer_node(
    state: FinWiseState,
    chat_model: BaseChatModel | None = None,
) -> dict:
    errors = state.get("errors", [])
    if errors:
        return {
            "final_response": (
                "I cannot safely route this request yet. Please clarify whether it concerns "
                "finance education, portfolio analysis, market analysis, goal planning, "
                "financial news, or tax education."
            )
        }

    responses = state.get("responses", [])
    if not responses:
        return {"final_response": "No agent response was produced."}

    fallback_response = "\n".join(responses)
    if len(responses) == 1:
        return {"final_response": fallback_response}

    if chat_model is None:
        try:
            chat_model = get_chat_model()
        except LLMConfigurationError:
            return {"final_response": fallback_response}

    synthesis_prompt = (
        "Synthesize these specialist agent responses into one concise, clear response for "
        "the user. Do not provide personalized financial advice or invent results.\n\n"
        f"Agent responses:\n{fallback_response}"
    )
    try:
        result = chat_model.invoke(synthesis_prompt)
    except Exception:
        logger.exception("Could not synthesize specialist responses.")
        return {"final_response": fallback_response}

    content = getattr(result, "content", result)
    if isinstance(content, list):
        content = "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        )
    if not str(content).strip():
        logger.warning(
            "Synthesis model returned an empty response; using agent results."
        )
        return {"final_response": fallback_response}
    return {"final_response": str(content).strip()}
