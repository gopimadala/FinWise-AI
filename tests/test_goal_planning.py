import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from src.agents.goal_planning.agent import goal_planning_agent
from src.agents.goal_planning.tools import (
    calculate_future_value,
    calculate_goal_scenarios,
    calculate_required_monthly_savings,
    parse_goal_input,
)
from src.core.llm import LLMConfigurationError
from src.models.schemas import GoalInput


def test_parse_goal_input_structured():
    goal = parse_goal_input(
        {
            "target_amount": 100000,
            "current_savings": 5000,
            "years": 10,
            "assumed_annual_return": 5,
        }
    )

    assert goal.target_amount == 100000
    assert goal.current_savings == 5000
    assert goal.years == 10
    assert goal.assumed_annual_return == 5


def test_parse_goal_input_text():
    goal = parse_goal_input("TARGET=100000; YEARS=10; CURRENT=5000; RETURN=5")

    assert goal.target_amount == 100000
    assert goal.current_savings == 5000
    assert goal.years == 10
    assert goal.assumed_annual_return == 5


def test_parse_goal_input_supports_commas_currency_and_negative_return():
    comma_goal = parse_goal_input("TARGET=100,000; YEARS=10")
    negative_goal = parse_goal_input("TARGET=100000; YEARS=10; RETURN=-5")

    assert comma_goal.target_amount == 100000
    assert negative_goal.assumed_annual_return == -5


def test_parse_natural_language_goal():
    goal = parse_goal_input("I need $100,000 in 10 years")

    assert goal.target_amount == 100000
    assert goal.years == 10


@pytest.mark.parametrize(
    "goal",
    [
        "",
        "Plan a vacation",
        "TARGET=100000",
        "TARGET=-100; YEARS=10",
        "TARGET=100000; YEARS=0",
    ],
)
def test_parse_goal_input_rejects_invalid_input(goal):
    with pytest.raises((ValidationError, ValueError)):
        parse_goal_input(goal)


def test_goal_input_rejects_non_finite_values():
    with pytest.raises(ValidationError, match="finite"):
        GoalInput.model_validate(
            {
                "target_amount": math.inf,
                "years": 10,
            }
        )


def test_calculate_future_value_with_month_end_contributions():
    projected = calculate_future_value(
        current_savings=0,
        monthly_contribution=100,
        years=1,
        assumed_annual_return=0,
    )

    assert projected == pytest.approx(1200)


def test_calculate_required_monthly_savings_without_return():
    required = calculate_required_monthly_savings(
        target_amount=12000,
        current_savings=0,
        years=1,
        assumed_annual_return=0,
    )

    assert required == pytest.approx(1000)


def test_calculate_required_monthly_savings_with_positive_return():
    required = calculate_required_monthly_savings(
        target_amount=12000,
        current_savings=0,
        years=1,
        assumed_annual_return=12,
    )
    projected = calculate_future_value(
        current_savings=0,
        monthly_contribution=required,
        years=1,
        assumed_annual_return=12,
    )

    assert required < 1000
    assert projected == pytest.approx(12000)


def test_calculate_required_monthly_savings_with_existing_savings():
    required = calculate_required_monthly_savings(
        target_amount=12000,
        current_savings=3000,
        years=1,
        assumed_annual_return=0,
    )

    assert required == pytest.approx(750)


def test_calculate_required_monthly_savings_across_different_periods():
    one_year = calculate_required_monthly_savings(12000, 0, 1, 0)
    two_years = calculate_required_monthly_savings(12000, 0, 2, 0)

    assert one_year == pytest.approx(1000)
    assert two_years == pytest.approx(500)


def test_calculate_required_monthly_savings_when_target_is_achieved():
    required = calculate_required_monthly_savings(
        target_amount=12000,
        current_savings=15000,
        years=5,
        assumed_annual_return=6,
    )

    assert required == 0


@pytest.mark.parametrize(
    ("function", "args"),
    [
        (calculate_future_value, (0, 100, 0, 0)),
        (calculate_future_value, (0, 100, -1, 0)),
        (
            calculate_required_monthly_savings,
            (12000, 0, 0, 0),
        ),
        (
            calculate_required_monthly_savings,
            (12000, 0, -1, 0),
        ),
        (
            calculate_required_monthly_savings,
            (12000, 0, 10, -101),
        ),
    ],
)
def test_goal_calculators_reject_invalid_direct_inputs(function, args):
    with pytest.raises(ValueError):
        function(*args)


def test_goal_calculators_reject_nonnumeric_direct_input():
    with pytest.raises(ValueError, match="finite"):
        calculate_required_monthly_savings(
            target_amount="unknown",
            current_savings=0,
            years=10,
            assumed_annual_return=4,
        )


def test_calculate_goal_scenarios_includes_multiple_returns():
    analysis = calculate_goal_scenarios(
        {
            "target_amount": 100000,
            "current_savings": 5000,
            "years": 10,
            "assumed_annual_return": 5,
        }
    )

    assert analysis.scenarios
    assert {scenario.assumed_annual_return for scenario in analysis.scenarios} == {
        0,
        4,
        5,
        8,
    }
    assert analysis.monthly_savings_required >= 0


def test_goal_agent_generates_deterministic_answer():
    update = goal_planning_agent(
        {
            "query": "TARGET=12000; YEARS=1; CURRENT=0; RETURN=0",
            "messages": [
                HumanMessage(content="TARGET=12000; YEARS=1; CURRENT=0; RETURN=0")
            ],
        },
        Mock(),
    )

    assert "Target amount: 12,000.00" in update["responses"][0]
    assert "monthly savings" in update["responses"][0].lower()
    assert "not guaranteed" in update["responses"][0]


def test_goal_agent_passes_calculations_to_model():
    chat_model = Mock()
    chat_model.invoke.return_value = SimpleNamespace(
        content="At 0% return, the example requires 1,000 per month."
    )

    update = goal_planning_agent(
        {
            "query": "TARGET=12000; YEARS=1; CURRENT=0; RETURN=0",
        },
        chat_model,
    )

    assert update["responses"] == [
        "At 0% return, the example requires 1,000 per month."
    ]
    messages = chat_model.invoke.call_args.args[0]
    assert isinstance(messages[0], SystemMessage)
    assert "Calculated goal data" in messages[-1].content


def test_goal_agent_handles_missing_llm(monkeypatch):
    monkeypatch.setattr(
        "src.agents.goal_planning.agent.get_chat_model",
        Mock(side_effect=LLMConfigurationError("missing credential")),
    )

    update = goal_planning_agent(
        {"query": "TARGET=12000; YEARS=1; CURRENT=0; RETURN=0"}
    )

    assert "0.0% return" in update["responses"][0]
    assert "educational" in update["responses"][0].lower()


def test_goal_agent_requires_target_and_horizon():
    update = goal_planning_agent(
        {"query": "How much should I save for retirement"},
        Mock(),
    )

    assert "TARGET=100000" in update["responses"][0]


def test_goal_agent_accepts_structured_state():
    goal = GoalInput.model_validate(
        {
            "target_amount": 12000,
            "current_savings": 0,
            "years": 1,
            "assumed_annual_return": 0,
        }
    )

    update = goal_planning_agent(
        {
            "query": "Plan my year-one savings goal",
            "goal": goal,
        },
        Mock(),
    )

    assert "Target amount: 12,000.00" in update["responses"][0]
