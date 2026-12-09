from operator import add
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from src.models.schemas import GoalInput, PortfolioInput, RouteIntent


class FinWiseState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    query: str
    intent: RouteIntent
    routes: list[RouteIntent]
    route: RouteIntent
    responses: Annotated[list[str], add]
    final_response: str
    errors: list[str]
    portfolio: PortfolioInput | dict[str, object]
    goal: GoalInput | dict[str, object]
