from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from src.models.schemas import (
    AgentResponseMetadata,
    GoalInput,
    PortfolioInput,
    RouteIntent,
)


def _merge_responses(current: list[str], update: list[str]) -> list[str]:
    if not update:
        return []
    return [*current, *update]


def _merge_response_metadata(
    current: list[AgentResponseMetadata],
    update: list[AgentResponseMetadata],
) -> list[AgentResponseMetadata]:
    if not update:
        return []
    return [*current, *update]


class FinWiseState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    query: str
    intent: RouteIntent
    routes: list[RouteIntent]
    route: RouteIntent
    responses: Annotated[list[str], _merge_responses]
    response_metadata: Annotated[
        list[AgentResponseMetadata],
        _merge_response_metadata,
    ]
    final_response: str
    errors: list[str]
    portfolio: PortfolioInput | dict[str, object]
    goal: GoalInput | dict[str, object]
    market: dict[str, object]
