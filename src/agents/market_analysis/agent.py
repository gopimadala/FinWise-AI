"""Market analysis agent."""

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.market_analysis.tools import (
    extract_market_ticker,
    get_market_information,
)
from src.core.llm import LLMConfigurationError, get_chat_model
from src.core.prompts import MARKET_ANALYSIS_SYSTEM_PROMPT
from src.data.market_data.market_data_service import MarketDataService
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


def market_analysis_agent(
    state: FinWiseState,
    chat_model: BaseChatModel | None = None,
    market_service: MarketDataService | None = None,
) -> dict:
    """Retrieve and explain educational stock market information."""
    query = state.get("query", "").strip()
    if not query:
        return {
            "responses": [
                "Please provide a ticker symbol or market question you want analyzed."
            ],
            "response_metadata": [
                AgentResponseMetadata(route=RouteIntent.MARKET, unavailable=True)
            ],
        }

    ticker = extract_market_ticker(query)
    if not ticker:
        return {
            "responses": [
                "Please include a valid ticker symbol, such as AAPL or MSFT."
            ],
            "response_metadata": [
                AgentResponseMetadata(route=RouteIntent.MARKET, unavailable=True)
            ],
        }

    if chat_model is None:
        try:
            chat_model = get_chat_model()
        except LLMConfigurationError as exc:
            logger.warning("Market Analysis LLM configuration unavailable: %s", exc)
            return {
                "responses": [
                    (
                        "The Market Analysis agent is unavailable because an OpenAI API "
                        "configuration is not set. "
                        "Please configure OPENAI_API_KEY and try again."
                    )
                ],
                "response_metadata": [
                    AgentResponseMetadata(route=RouteIntent.MARKET, unavailable=True)
                ],
                "market": {
                    "ticker": ticker,
                    "quote": {"error": "OpenAI API configuration is unavailable."},
                    "history": {
                        "error": "Market data is unavailable without provider processing."
                    },
                },
            }

    try:
        market_data = get_market_information(ticker, service=market_service)
    except Exception:
        logger.exception("Market data retrieval failed.")
        market_data = {
            "ticker": ticker,
            "quote": {"error": "The quote provider is unavailable."},
            "history": {"error": "The historical provider is unavailable."},
        }

    quote = market_data.get("quote", {})
    history = market_data.get("history", {})
    usable_quote = "error" not in quote
    usable_history = "error" not in history

    if usable_quote:
        quote_context = (
            f"Ticker: {quote.get('ticker', ticker)}\n"
            f"Price: {quote.get('price')}\n"
            f"Change: {quote.get('change')}\n"
            f"Change percent: {quote.get('change_percent')}\n"
            f"Timestamp: {quote.get('timestamp')}\n"
            f"Source: {quote.get('source')}\n"
            f"Freshness: {quote.get('freshness')}"
        )
    else:
        quote_context = (
            f"Quote unavailable: {quote.get('error', 'Unknown quote error.')}"
        )

    if usable_history:
        history_rows = history.get("history", [])
        compact_history = "; ".join(
            f"{row['date']}={row['close']}" for row in history_rows[-10:]
        )
        history_context = (
            f"Recent daily history: {compact_history}\n"
            f"Timestamp: {history.get('timestamp')}\n"
            f"Source: {history.get('source')}\n"
            f"Freshness: {history.get('freshness')}"
        )
    else:
        history_context = (
            f"Historical data unavailable: "
            f"{history.get('error', 'Unknown historical data error.')}"
        )

    conversation_messages = list(state.get("messages", []))
    if not conversation_messages:
        conversation_messages = [HumanMessage(content=query)]

    prompt_messages = [
        SystemMessage(content=MARKET_ANALYSIS_SYSTEM_PROMPT),
        *conversation_messages,
        HumanMessage(
            content=(
                f"Market question: {query}\n\n"
                f"{quote_context}\n\n"
                f"{history_context}\n\n"
                "Explain the available data accurately. "
                "Do not invent missing values or claim real-time freshness."
            )
        ),
    ]

    try:
        result = chat_model.invoke(prompt_messages)
    except Exception:
        logger.exception("Market Analysis model invocation failed.")
        return {
            "responses": [
                (
                    "I could not generate a Market Analysis response because the language "
                    "model service is currently unavailable. Please try again."
                )
            ],
            "response_metadata": [
                AgentResponseMetadata(route=RouteIntent.MARKET, unavailable=True)
            ],
            "market": market_data,
        }

    answer = _extract_response_content(result)
    if not answer:
        logger.warning("Market Analysis model returned an empty response.")
        return {
            "responses": [
                (
                    "The Market Analysis agent did not produce a response. "
                    "Please rephrase the question and try again."
                )
            ],
            "response_metadata": [
                AgentResponseMetadata(route=RouteIntent.MARKET, unavailable=True)
            ],
            "market": market_data,
        }

    source_references: list[str] = []
    if usable_quote:
        for field in ("source", "timestamp"):
            value = str(quote.get(field, "")).strip()
            if value:
                source_references.append(value)
    if usable_history:
        for field in ("source", "timestamp"):
            value = str(history.get(field, "")).strip()
            if value:
                source_references.append(value)

    unavailable = not usable_quote and not usable_history
    if source_references:
        answer = f"{answer}\n\nSources:\n" + "\n".join(
            f"- {source_reference}" for source_reference in source_references
        )
    return {
        "responses": [answer],
        "response_metadata": [
            AgentResponseMetadata(
                route=RouteIntent.MARKET,
                unavailable=unavailable,
                source_references=source_references if not unavailable else [],
            )
        ],
        "market": market_data,
    }
