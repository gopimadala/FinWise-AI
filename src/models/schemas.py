"""Schemas shared by workflow orchestration and agent nodes."""

import math
from enum import Enum

from pydantic import BaseModel, Field, field_validator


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


class AgentResponseMetadata(BaseModel):
    route: RouteIntent
    unavailable: bool = False
    source_references: list[str] = Field(default_factory=list)


class PortfolioHolding(BaseModel):
    ticker: str = Field(min_length=1, max_length=20)
    value: float

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, ticker: str) -> str:
        normalized = "".join(
            character
            for character in ticker.upper()
            if character.isascii() and (character.isalnum() or character in ".^-")
        )
        if not normalized:
            raise ValueError("Ticker must contain at least one valid character.")
        return normalized

    @field_validator("value", mode="before")
    @classmethod
    def require_finite_positive_value(cls, value: object) -> float:
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("Holding value must be a finite number.") from exc
        if not math.isfinite(numeric_value) or numeric_value <= 0:
            raise ValueError("Holding value must be positive and finite.")
        return numeric_value


class PortfolioInput(BaseModel):
    holdings: list[PortfolioHolding] = Field(min_length=1)


class PortfolioAllocation(BaseModel):
    ticker: str
    value: float
    weight: float


class PortfolioAnalysis(BaseModel):
    total_value: float
    allocations: list[PortfolioAllocation]
    largest_holding: str
    largest_weight: float
    top_three_weight: float
    herfindahl_hirschman_index: float
    effective_number_of_holdings: float
    concentration_level: str
    diversification_assessment: str


class GoalInput(BaseModel):
    target_amount: float = Field(gt=0)
    current_savings: float = Field(default=0, ge=0)
    years: float = Field(gt=0)
    assumed_annual_return: float | None = Field(default=None, ge=-100)

    @field_validator(
        "target_amount",
        "current_savings",
        "years",
        "assumed_annual_return",
    )
    @classmethod
    def require_finite_goal_value(cls, value: object) -> object:
        if value is None:
            return value
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("Goal values must be finite numbers.") from exc
        if not math.isfinite(numeric_value):
            raise ValueError("Goal values must be finite numbers.")
        return numeric_value


class GoalScenario(BaseModel):
    assumed_annual_return: float
    projected_value: float
    monthly_savings_required: float


class GoalAnalysis(BaseModel):
    target_amount: float
    current_savings: float
    years: float
    monthly_savings_required: float
    scenarios: list[GoalScenario]
