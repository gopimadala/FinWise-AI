"""Schemas shared by workflow orchestration and agent nodes."""

from enum import Enum

from pydantic import BaseModel, Field


class RouteIntent(str, Enum):
    FINANCE_QA = "finance_qa"
    PORTFOLIO = "portfolio"
    MARKET = "market"
    GOAL_PLANNING = "goal_planning"
    NEWS = "news"
    TAX = "tax"
    UNKNOWN = "unknown"


class RoutingDecision(BaseModel):
    routes: list[RouteIntent] = Field(
        min_length=1,
        description="One or more specialist routes selected for the query.",
    )
    ambiguous: bool = False
    reason: str = ""
