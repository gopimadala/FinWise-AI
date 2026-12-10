"""Financial goal planning component."""

import streamlit as st

from src.agents.goal_planning.tools import calculate_goal_scenarios
from src.models.schemas import GoalInput
from src.web_app.components.chat import send_chat_query


def build_goal_chart(goal: GoalInput) -> object:
    """Build a simple target comparison chart for goal scenarios."""
    import plotly.graph_objects as go

    analysis = calculate_goal_scenarios(goal)
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=[
                f"{scenario.assumed_annual_return:g}% return"
                for scenario in analysis.scenarios
            ],
            y=[scenario.monthly_savings_required for scenario in analysis.scenarios],
            marker_color=["#9dc3c2", "#2f80ed", "#20a66a"],
            text=[
                f"${scenario.monthly_savings_required:,.0f}"
                for scenario in analysis.scenarios
            ],
            textposition="outside",
        )
    )
    figure.update_layout(
        title="Estimated monthly savings by return assumption",
        xaxis_title="Assumed annual return",
        yaxis_title="Monthly savings",
        margin={"t": 50, "r": 20, "b": 20, "l": 20},
    )
    return figure


def render_goal_planner() -> None:
    """Render financial goal inputs and illustrative projections."""
    st.subheader("Plan a savings goal")
    st.caption(
        "Use this calculator for educational planning only. "
        "Results do not guarantee future returns."
    )

    target_amount = st.number_input(
        "Target amount",
        min_value=1.0,
        value=100000.0,
        step=1000.0,
    )
    current_savings = st.number_input(
        "Current savings",
        min_value=0.0,
        value=5000.0,
        step=500.0,
    )
    years = st.number_input(
        "Time horizon (years)",
        min_value=0.1,
        value=10.0,
        step=1.0,
    )
    assumed_return = st.number_input(
        "Assumed annual return (%)",
        min_value=-100.0,
        max_value=100.0,
        value=4.0,
        step=0.5,
    )

    if current_savings > target_amount:
        st.warning("Current savings exceed the target amount.")

    goal = GoalInput(
        target_amount=float(target_amount),
        current_savings=float(current_savings),
        years=float(years),
        assumed_annual_return=float(assumed_return),
    )

    try:
        analysis = calculate_goal_scenarios(goal)
    except (TypeError, ValueError):
        st.warning("Enter a positive target and time horizon.")
        return

    metric_one, metric_two = st.columns(2)
    metric_one.metric(
        "Monthly savings",
        f"${analysis.monthly_savings_required:,.0f}",
    )
    metric_two.metric("Target amount", f"${analysis.target_amount:,.0f}")

    st.plotly_chart(build_goal_chart(goal), width="stretch")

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
