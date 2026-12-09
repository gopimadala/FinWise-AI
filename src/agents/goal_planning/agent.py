"""Financial goal planning agent."""

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from src.agents.goal_planning.tools import calculate_goal_scenarios
from src.core.llm import LLMConfigurationError, get_chat_model
from src.core.prompts import GOAL_PLANNING_SYSTEM_PROMPT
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
    return ""


def _format_goal_analysis(analysis) -> str:
    rows = "\n".join(
        f"- {scenario.assumed_annual_return:.1f}% return: "
        f"monthly savings {scenario.monthly_savings_required:,.2f}; "
        f"projected value {scenario.projected_value:,.2f}"
        for scenario in analysis.scenarios
    )
    return (
        "Goal planning analysis\n"
        f"Target amount: {analysis.target_amount:,.2f}\n"
        f"Current savings: {analysis.current_savings:,.2f}\n"
        f"Time horizon: {analysis.years:g} years\n"
        f"Illustrative monthly savings at base assumption: "
        f"{analysis.monthly_savings_required:,.2f}\n"
        f"{rows}\n\n"
        "These calculations assume contributions at month end and do not account "
        "for taxes, fees, inflation, or contribution limits. Returns are hypothetical "
        "and are not guaranteed. This is educational information, not a personalized "
        "investment recommendation."
    )


def goal_planning_agent(
    state: FinWiseState,
    chat_model: BaseChatModel | None = None,
) -> dict:
    """Calculate and explain an illustrative savings goal."""
    query = state.get("query", "").strip()
    goal = state.get("goal")

    if goal is None:
        goal = query

    try:
        analysis = calculate_goal_scenarios(goal)
    except (ValidationError, ValueError, TypeError) as exc:
        logger.warning("Goal input was missing or invalid: %s", exc)
        return {
            "responses": [
                (
                    "Please provide a target amount and time horizon, for example "
                    "`TARGET=100000; YEARS=10; CURRENT=5000; RETURN=5`."
                )
            ],
            "response_metadata": [
                AgentResponseMetadata(
                    route=RouteIntent.GOAL_PLANNING,
                    unavailable=True,
                )
            ],
        }

    deterministic_response = _format_goal_analysis(analysis)

    if chat_model is None:
        try:
            chat_model = get_chat_model()
        except LLMConfigurationError as exc:
            logger.info("Goal Planning LLM unavailable: %s", exc)
            return {"responses": [deterministic_response]}

    conversation_messages = list(state.get("messages", []))
    if not conversation_messages:
        conversation_messages = [HumanMessage(content=query)]

    prompt_messages = [
        SystemMessage(content=GOAL_PLANNING_SYSTEM_PROMPT),
        *conversation_messages,
        HumanMessage(
            content=(
                f"Goal request: {query}\n\n"
                f"Calculated goal data:\n{deterministic_response}\n\n"
                "Explain these illustrative scenarios clearly and do not present "
                "projected returns as guaranteed."
            )
        ),
    ]

    try:
        result = chat_model.invoke(prompt_messages)
    except Exception:
        logger.exception("Goal Planning model invocation failed.")
        return {"responses": [deterministic_response]}

    answer = _extract_response_content(result)
    if not answer:
        logger.warning("Goal Planning model returned an empty response.")
        return {"responses": [deterministic_response]}
    return {"responses": [answer]}
