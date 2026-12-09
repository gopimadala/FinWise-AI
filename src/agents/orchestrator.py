"""Classify user requests and dispatch them to the relevant agents."""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.types import Send

from src.core.llm import LLMConfigurationError, get_chat_model
from src.models.schemas import RouteIntent, RoutingDecision
from src.workflow.state import FinWiseState

AGENT_NODES = {
    RouteIntent.FINANCE_QA: "finance_qa_agent",
    RouteIntent.PORTFOLIO: "portfolio_analysis_agent",
    RouteIntent.MARKET: "market_analysis_agent",
    RouteIntent.GOAL_PLANNING: "goal_planning_agent",
    RouteIntent.NEWS: "news_synthesizer_agent",
    RouteIntent.TAX: "tax_education_agent",
}


def _heuristic_routes(query: str) -> list[RouteIntent]:
    normalized = query.lower()

    goal_indicator = "$" in normalized and (
        "year" in normalized or "horizon" in normalized or "month" in normalized
    )

    keyword_routes = (
        (
            RouteIntent.PORTFOLIO,
            ("portfolio", "allocation", "diversification", "holding"),
        ),
        (RouteIntent.MARKET, ("stock", "market", "ticker", "price", "performance")),
        (
            RouteIntent.GOAL_PLANNING,
            (
                "goal",
                "save",
                "savings",
                "retirement",
                "future value",
                "contribute",
                "target amount",
                "horizon",
            ),
        ),
        (RouteIntent.NEWS, ("news", "headline", "article", "announcement")),
        (RouteIntent.TAX, ("tax", "irs", "deduction", "401k", "ira")),
        (
            RouteIntent.FINANCE_QA,
            ("finance", "financial", "interest", "inflation", "invest"),
        ),
    )
    matches = [
        intent
        for intent, keywords in keyword_routes
        if any(keyword in normalized for keyword in keywords)
    ]
    if goal_indicator:
        matches.append(RouteIntent.GOAL_PLANNING)
    matches = set(matches)
    if matches - {RouteIntent.FINANCE_QA}:
        matches.discard(RouteIntent.FINANCE_QA)
    if not matches:
        return [RouteIntent.UNKNOWN]

    priority = (
        RouteIntent.NEWS,
        RouteIntent.TAX,
        RouteIntent.PORTFOLIO,
        RouteIntent.MARKET,
        RouteIntent.GOAL_PLANNING,
        RouteIntent.FINANCE_QA,
    )
    return [intent for intent in priority if intent in matches]


def classify_intent(
    query: str,
    chat_model: BaseChatModel | Any | None = None,
) -> RoutingDecision:
    if not query.strip():
        return RoutingDecision(routes=[RouteIntent.UNKNOWN], ambiguous=True)

    if chat_model is None:
        try:
            chat_model = get_chat_model()
        except LLMConfigurationError:
            routes = _heuristic_routes(query)
            return RoutingDecision(
                routes=routes,
                ambiguous=RouteIntent.UNKNOWN in routes,
                reason="Deterministic fallback used because LLM configuration is unavailable.",
            )

    try:
        structured_model = chat_model.with_structured_output(RoutingDecision)
        decision = structured_model.invoke(
            "Classify this FinWise-AI request into one or more supported routes. "
            "Use unknown for ambiguous or unsupported requests.\n\n"
            f"Request: {query}"
        )
        if isinstance(decision, RoutingDecision):
            return decision
        return RoutingDecision.model_validate(decision)
    except Exception:  # noqa: BLE001
        routes = _heuristic_routes(query)
        return RoutingDecision(
            routes=routes,
            ambiguous=RouteIntent.UNKNOWN in routes,
            reason="Structured LLM classification failed; deterministic fallback was used.",
        )


def orchestrator_node(
    state: FinWiseState,
    chat_model: BaseChatModel | None = None,
) -> dict:
    query = state.get("query", "").strip()
    decision = classify_intent(query, chat_model)
    routes = list(dict.fromkeys(decision.routes))
    errors = list(state.get("errors", []))
    if decision.ambiguous or RouteIntent.UNKNOWN in routes:
        errors.append(
            "The request is ambiguous or outside the available specialist routes."
        )

    return {
        "intent": routes[0],
        "routes": routes,
        "errors": errors,
        "response_metadata": [],
    }


def dispatch_agents(state: FinWiseState) -> list[Send] | str:
    routes = state.get("routes", [])
    if state.get("errors") or not routes or RouteIntent.UNKNOWN in routes:
        return "synthesize"

    query = state.get("query", "")
    return [
        Send(
            AGENT_NODES[route],
            {
                "query": query,
                "route": route,
                "messages": state.get("messages", []),
                "portfolio": state.get("portfolio"),
                "goal": state.get("goal"),
            },
        )
        for route in routes
        if route in AGENT_NODES
    ] or "synthesize"
