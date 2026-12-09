"""Portfolio analysis agent."""

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from src.agents.portfolio_analysis.tools import calculate_portfolio_allocation
from src.core.llm import LLMConfigurationError, get_chat_model
from src.core.prompts import PORTFOLIO_ANALYSIS_SYSTEM_PROMPT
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


def _format_deterministic_analysis(analysis) -> str:
    allocations = "\n".join(
        f"- {allocation.ticker}: {allocation.weight:.2%}"
        for allocation in analysis.allocations
    )
    return (
        "Portfolio analysis\n"
        f"Total value: {analysis.total_value:,.2f}\n"
        f"{allocations}\n"
        f"Largest holding: {analysis.largest_holding} "
        f"({analysis.largest_weight:.2%})\n"
        f"Top-three concentration: {analysis.top_three_weight:.2%}\n"
        f"Concentration level: {analysis.concentration_level}\n"
        f"Herfindahl-Hirschman Index: {analysis.herfindahl_hirschman_index:.4f}\n"
        f"Effective number of holdings: {analysis.effective_number_of_holdings:.2f}\n"
        f"Diversification assessment: {analysis.diversification_assessment}\n\n"
        "This is an educational analysis based only on the listed holding weights. "
        "It does not account for sector, asset-class, geography, or currency overlap "
        "and does not provide personalized investment recommendations."
    )


def portfolio_analysis_agent(
    state: FinWiseState,
    chat_model: BaseChatModel | None = None,
) -> dict:
    """Analyze allocation, concentration, and diversification."""
    query = state.get("query", "").strip()
    portfolio = state.get("portfolio")

    if portfolio is None:
        lines = query
        if "Analyze this portfolio allocation" in query:
            lines = query.split("observations:", 1)[-1]
        if "Analyze this portfolio" in query:
            lines = query.replace(
                "Analyze this portfolio allocation and explain the concentration "
                "and diversification observations:",
                "",
            ).replace(
                "Analyze this portfolio:",
                "",
            )
        portfolio = lines

    try:
        analysis = calculate_portfolio_allocation(portfolio)
    except (ValidationError, ValueError, TypeError) as exc:
        logger.warning("Portfolio input was missing or invalid: %s", exc)
        return {
            "responses": [
                (
                    "Please provide valid portfolio holdings using `TICKER,VALUE` "
                    "on each line, for example `AAPL,5000` and `BND,2000`."
                )
            ],
            "response_metadata": [
                AgentResponseMetadata(
                    route=RouteIntent.PORTFOLIO,
                    unavailable=True,
                )
            ],
        }

    deterministic_response = _format_deterministic_analysis(analysis)

    if chat_model is None:
        try:
            chat_model = get_chat_model()
        except LLMConfigurationError as exc:
            logger.info("Portfolio explanation LLM unavailable: %s", exc)
            return {"responses": [deterministic_response]}

    metric_context = _format_deterministic_analysis(analysis)
    conversation_messages = list(state.get("messages", []))
    if not conversation_messages:
        conversation_messages = [HumanMessage(content=query)]

    prompt_messages = [
        SystemMessage(content=PORTFOLIO_ANALYSIS_SYSTEM_PROMPT),
        *conversation_messages,
        HumanMessage(
            content=(
                f"Portfolio request: {query}\n\n"
                f"Calculated portfolio data:\n{metric_context}\n\n"
                "Explain these results clearly and without personalized trade advice."
            )
        ),
    ]

    try:
        result = chat_model.invoke(prompt_messages)
    except Exception:
        logger.exception("Portfolio Analysis model invocation failed.")
        return {"responses": [deterministic_response]}

    answer = _extract_response_content(result)
    if not answer:
        logger.warning("Portfolio Analysis model returned an empty response.")
        return {"responses": [deterministic_response]}

    return {"responses": [answer]}
