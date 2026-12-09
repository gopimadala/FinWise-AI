"""Combine specialist agent results into a user-facing response."""

import logging

from langchain_core.language_models import BaseChatModel

from src.agents.response_validation import validate_response, with_disclaimer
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
            "final_response": with_disclaimer(
                "I cannot safely route this request yet. Please clarify whether it concerns "
                "finance education, portfolio analysis, market analysis, goal planning, "
                "financial news, or tax education."
            )
        }

    responses = state.get("responses", [])
    if not responses:
        result = validate_response(
            "",
            routes=state.get("routes", []),
            response_metadata=state.get("response_metadata", []),
        )
        return {"final_response": result.corrected_response}

    fallback_response = "\n".join(responses)
    routes = state.get("routes", [])
    response_metadata = state.get("response_metadata", [])
    if len(responses) == 1:
        result = validate_response(
            fallback_response,
            routes=routes,
            fallback_response=fallback_response,
            response_metadata=response_metadata,
        )
        return {"final_response": result.corrected_response}

    if chat_model is None:
        try:
            chat_model = get_chat_model()
        except LLMConfigurationError:
            result = validate_response(
                fallback_response,
                routes=routes,
                fallback_response=fallback_response,
                response_metadata=response_metadata,
            )
            return {"final_response": result.corrected_response}

    synthesis_prompt = (
        "Synthesize these specialist agent responses into one concise, clear response for "
        "the user. Do not provide personalized financial advice or invent results.\n\n"
        f"Agent responses:\n{fallback_response}"
    )
    try:
        result = chat_model.invoke(synthesis_prompt)
    except Exception:
        logger.exception("Could not synthesize specialist responses.")
        result = validate_response(
            fallback_response,
            routes=routes,
            fallback_response=fallback_response,
            response_metadata=response_metadata,
        )
        return {"final_response": result.corrected_response}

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
        result = validate_response(
            fallback_response,
            routes=routes,
            fallback_response=fallback_response,
            response_metadata=response_metadata,
        )
        return {"final_response": result.corrected_response}

    result = validate_response(
        str(content).strip(),
        routes=routes,
        fallback_response=fallback_response,
        response_metadata=response_metadata,
    )
    return {"final_response": result.corrected_response}
