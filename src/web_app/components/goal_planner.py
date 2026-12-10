"""Financial goal planning component."""

import streamlit as st

from src.agents.goal_planning.tools import (
    calculate_future_value,
    calculate_goal_scenarios,
)
from src.models.schemas import GoalInput
from src.web_app.charts import goal_projection_chart
from src.web_app.components.chat import send_chat_query


def build_goal_chart(goal: GoalInput, goal_name: str) -> object:
    """Build an interactive projected-balance chart for the selected goal."""
    analysis = calculate_goal_scenarios(goal)
    months = max(1, round(goal.years * 12))
    month_values = range(months + 1)
    projected_values = [goal.current_savings]
    projected_values.extend(
        calculate_future_value(
            current_savings=goal.current_savings,
            monthly_contribution=analysis.monthly_savings_required,
            years=month / 12,
            assumed_annual_return=goal.assumed_annual_return or 0,
        )
        for month in month_values
        if month > 0
    )
    return goal_projection_chart(
        [month / 12 for month in month_values],
        projected_values,
        target_amount=goal.target_amount,
        goal_name=goal_name,
    )


def render_goal_planner() -> None:
    """Render goal inputs, calculated results, and an illustrative projection."""
    st.subheader("Plan a savings goal")
    st.caption(
        "Use this calculator for educational planning only. "
        "Results do not guarantee future returns."
    )

    goal_name = st.text_input(
        "Goal Name",
        value="Example: Home down payment",
        help="Example default; replace it with your savings goal.",
    )
    target_amount = st.number_input(
        "Target Amount ($)",
        min_value=1.0,
        value=100000.0,
        step=1000.0,
        help="Example default: $100,000.",
    )
    current_savings = st.number_input(
        "Current Savings ($)",
        min_value=0.0,
        value=5000.0,
        step=500.0,
        help="Example default: $5,000.",
    )
    years = st.number_input(
        "Investment Period (Years)",
        min_value=0.1,
        value=10.0,
        step=1.0,
        help="Example default: 10 years.",
    )
    assumed_return = st.number_input(
        "Expected Annual Return (%)",
        min_value=-100.0,
        max_value=100.0,
        value=4.0,
        step=0.5,
        help="Example default: 4%.",
    )

    try:
        goal = GoalInput(
            target_amount=float(target_amount),
            current_savings=float(current_savings),
            years=float(years),
            assumed_annual_return=float(assumed_return),
        )
        analysis = calculate_goal_scenarios(goal)
    except TypeError, ValueError:
        st.warning("Enter a positive target and time horizon.")
        return

    remaining_amount = max(goal.target_amount - goal.current_savings, 0.0)
    months = max(1, round(goal.years * 12))
    projected_balance = calculate_future_value(
        current_savings=goal.current_savings,
        monthly_contribution=analysis.monthly_savings_required,
        years=goal.years,
        assumed_annual_return=goal.assumed_annual_return or 0,
    )
    total_contributions = (
        goal.current_savings + analysis.monthly_savings_required * months
    )
    projected_growth = projected_balance - total_contributions

    if remaining_amount == 0:
        st.success("Your target is already achieved with the current savings.")

    metric_one, metric_two, metric_three, metric_four, metric_five = st.columns(5)
    metric_one.metric("Target Amount", f"${goal.target_amount:,.0f}")
    metric_two.metric("Current Savings", f"${goal.current_savings:,.0f}")
    metric_three.metric("Remaining Amount", f"${remaining_amount:,.0f}")
    metric_four.metric(
        "Required Monthly Contribution",
        f"${analysis.monthly_savings_required:,.0f}",
    )
    metric_five.metric(
        "Projected Investment Growth",
        f"${projected_growth:,.0f}",
    )

    chart_goal_name = goal_name.strip() or "Savings goal"
    st.plotly_chart(
        build_goal_chart(goal, chart_goal_name),
        width="stretch",
    )

    with st.expander("How the monthly contribution is calculated"):
        st.latex(r"P = \frac{T-C(1+r)^n}{\frac{(1+r)^n-1}{r}}")
        st.markdown(
            "The formula uses **T** = target amount, **C** = current savings, "
            "**n** = months, and **r** = annual return divided by 12. "
            "When the annual return is 0%, the calculation simplifies to "
            "**(T - C) / n**."
        )

    st.caption(
        "Hypothetical scenarios exclude taxes, fees, inflation, and contribution limits."
    )

    if st.button("Explain this goal"):
        goal_text = (
            f"TARGET={target_amount}; CURRENT={current_savings}; "
            f"YEARS={years}; RETURN={assumed_return}"
        )
        with st.spinner("Routing goal-planning request..."):
            try:
                response = send_chat_query(
                    f"Explain this savings goal: {goal_text}",
                    st.session_state.finwise_session_id,
                    goal=goal,
                )
            except Exception:  # noqa: BLE001
                response = (
                    "The goal-planning workflow is currently unavailable. "
                    "The illustrative chart above was calculated locally."
                )
            st.markdown(response)
