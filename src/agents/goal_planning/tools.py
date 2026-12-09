"""Deterministic tools for financial goal planning."""

import math
import re

from src.models.schemas import GoalAnalysis, GoalInput, GoalScenario


def _require_finite_values(values: tuple[float, ...]) -> None:
    for value in values:
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("Goal calculation values must be finite.") from exc
        if not math.isfinite(numeric_value):
            raise ValueError("Goal calculation values must be finite.")


def parse_goal_input(goal: GoalInput | dict | str) -> GoalInput:
    """Parse and validate structured or text-based goal input."""
    if isinstance(goal, GoalInput):
        return goal

    if isinstance(goal, dict):
        if "target_amount" in goal:
            return GoalInput.model_validate(goal)
        normalized = {
            "target_amount": goal.get("target", goal.get("target_amount")),
            "current_savings": goal.get("current", goal.get("current_savings", 0)),
            "years": goal.get("years", goal.get("time_horizon")),
            "assumed_annual_return": goal.get(
                "return",
                goal.get("assumed_annual_return"),
            ),
        }
        return GoalInput.model_validate(normalized)

    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("Goal input is required.")

    fields: dict[str, float] = {}
    aliases = {
        "target": "target_amount",
        "target_amount": "target_amount",
        "current": "current_savings",
        "current_savings": "current_savings",
        "savings": "current_savings",
        "years": "years",
        "time_horizon": "years",
        "horizon": "years",
        "return": "assumed_annual_return",
        "rate": "assumed_annual_return",
        "assumed_annual_return": "assumed_annual_return",
    }
    number_pattern = r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?:\.\d+)?%?)"
    pattern = re.compile(
        r"\b(target(?:_amount)?|current(?:_savings)?|savings|years|"
        r"time_horizon|horizon|return|rate|assumed_annual_return)\b"
        rf"\s*(?:=|:|,|\s)\s*\$?\s*{number_pattern}",
        re.IGNORECASE,
    )
    for key, raw_value in pattern.findall(goal):
        value_text = raw_value.replace("$", "").replace(",", "")
        fields[aliases[key.lower()]] = float(value_text.rstrip("%"))

    if "target_amount" not in fields:
        currency_match = re.search(
            r"\$\s*([-+]?(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?))",
            goal,
        )
        if currency_match:
            fields["target_amount"] = float(currency_match.group(1).replace(",", ""))

    if "years" not in fields:
        horizon_match = re.search(
            r"\b(\d+(?:\.\d+)?)\s*(?:-?\s*(?:years?|yrs?)|year-long)\b",
            goal,
            re.IGNORECASE,
        )
        if horizon_match:
            fields["years"] = float(horizon_match.group(1))

    if "target_amount" not in fields:
        raise ValueError("A positive target amount is required.")

    return GoalInput.model_validate(
        {
            "target_amount": fields["target_amount"],
            "current_savings": fields.get("current_savings", 0),
            "years": fields.get("years"),
            "assumed_annual_return": fields.get("assumed_annual_return"),
        }
    )


def calculate_future_value(
    current_savings: float,
    monthly_contribution: float,
    years: float,
    assumed_annual_return: float,
) -> float:
    """Calculate future value using month-end contributions."""
    values = (current_savings, monthly_contribution, years, assumed_annual_return)
    _require_finite_values(values)
    if current_savings < 0:
        raise ValueError("Current savings must be non-negative.")
    if monthly_contribution < 0:
        raise ValueError("Monthly contribution must be non-negative.")
    if years <= 0:
        raise ValueError("Goal horizon must be positive.")
    if assumed_annual_return < -100:
        raise ValueError("Assumed annual return cannot be below -100 percent.")

    months = years * 12
    if not math.isfinite(months):
        raise ValueError("Goal horizon is too large.")

    monthly_rate = assumed_annual_return / 100 / 12
    if abs(monthly_rate) < 1e-12:
        projected = current_savings + monthly_contribution * months
    else:
        try:
            growth_factor = (1 + monthly_rate) ** months
        except OverflowError as exc:
            raise ValueError(
                "The assumed return produces an overflowing projection."
            ) from exc
        if not math.isfinite(growth_factor):
            raise ValueError("The assumed return produces an overflowing projection.")
        projected = (
            current_savings * growth_factor
            + monthly_contribution * (growth_factor - 1) / monthly_rate
        )
    if not math.isfinite(projected) or projected < 0:
        raise ValueError("The goal projection must be finite and non-negative.")
    return projected


def calculate_required_monthly_savings(
    target_amount: float,
    current_savings: float,
    years: float,
    assumed_annual_return: float,
) -> float:
    """Calculate the month-end contribution required to reach a target."""
    values = (target_amount, current_savings, years, assumed_annual_return)
    _require_finite_values(values)
    if target_amount <= 0:
        raise ValueError("Target amount must be positive.")
    if current_savings < 0:
        raise ValueError("Current savings must be non-negative.")
    if years <= 0:
        raise ValueError("Goal horizon must be positive.")
    if assumed_annual_return < -100:
        raise ValueError("Assumed annual return cannot be below -100 percent.")

    months = years * 12
    if not math.isfinite(months):
        raise ValueError("Goal horizon is too large.")
    monthly_rate = assumed_annual_return / 100 / 12

    if abs(monthly_rate) < 1e-12:
        required = (target_amount - current_savings) / months
    else:
        try:
            growth_factor = (1 + monthly_rate) ** months
        except OverflowError as exc:
            raise ValueError(
                "The assumed return produces an overflowing projection."
            ) from exc
        if not math.isfinite(growth_factor):
            raise ValueError("The assumed return produces an overflowing projection.")
        future_savings = current_savings * growth_factor
        required = (target_amount - future_savings) * monthly_rate / (growth_factor - 1)

    if not math.isfinite(required):
        raise ValueError("The required savings amount must be finite.")
    return max(0.0, required)


def calculate_goal_scenarios(goal: GoalInput | dict | str) -> GoalAnalysis:
    """Calculate base and illustrative 0%, 4%, and 8% return scenarios."""
    parsed = parse_goal_input(goal)

    return_rates = [0.0, 4.0, 8.0]
    if parsed.assumed_annual_return is not None:
        supplied_return = float(parsed.assumed_annual_return)
        if supplied_return not in return_rates:
            return_rates.append(supplied_return)

    base_required = calculate_required_monthly_savings(
        parsed.target_amount,
        parsed.current_savings,
        parsed.years,
        float(parsed.assumed_annual_return)
        if parsed.assumed_annual_return is not None
        else 4.0,
    )

    scenarios: list[GoalScenario] = []
    for return_rate in sorted(set(return_rates)):
        required = calculate_required_monthly_savings(
            parsed.target_amount,
            parsed.current_savings,
            parsed.years,
            return_rate,
        )
        projected = calculate_future_value(
            parsed.current_savings,
            required,
            parsed.years,
            return_rate,
        )
        scenarios.append(
            GoalScenario(
                assumed_annual_return=return_rate,
                projected_value=projected,
                monthly_savings_required=required,
            )
        )

    return GoalAnalysis(
        target_amount=parsed.target_amount,
        current_savings=parsed.current_savings,
        years=parsed.years,
        monthly_savings_required=base_required,
        scenarios=scenarios,
    )
