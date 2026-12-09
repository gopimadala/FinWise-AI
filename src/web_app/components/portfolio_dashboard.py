"""Portfolio dashboard component."""

import re

import streamlit as st

from src.agents.portfolio_analysis.tools import calculate_portfolio_allocation
from src.models.schemas import PortfolioHolding, PortfolioInput
from src.web_app.charts import portfolio_allocation_chart


def parse_holdings(holding_text: str) -> list[tuple[str, float]]:
    """Parse holdings as ticker and value/weight pairs."""
    holdings: dict[str, float] = {}
    for line in holding_text.splitlines():
        parts = [part.strip() for part in line.split(",", 1)]
        if len(parts) != 2:
            continue

        ticker = re.sub(r"[^A-Z0-9.^-]", "", parts[0].upper())
        try:
            value = float(parts[1])
        except ValueError:
            continue
        if ticker and value > 0:
            holdings[ticker] = holdings.get(ticker, 0.0) + value

    total = sum(holdings.values())
    if total <= 0:
        return []
    return [(ticker, value / total) for ticker, value in holdings.items()]


def parse_portfolio_input(holding_text: str) -> PortfolioInput:
    """Parse text holdings into the shared Pydantic portfolio schema."""
    holdings: dict[str, float] = {}
    for line in holding_text.splitlines():
        parts = [part.strip() for part in line.split(",", 1)]
        if len(parts) != 2:
            continue
        ticker = re.sub(r"[^A-Z0-9.^-]", "", parts[0].upper())
        try:
            value = float(parts[1])
        except ValueError:
            continue
        if ticker and value > 0:
            holdings[ticker] = holdings.get(ticker, 0.0) + value

    if not holdings:
        raise ValueError("At least one valid portfolio holding is required.")
    return PortfolioInput(
        holdings=[
            PortfolioHolding(ticker=ticker, value=value)
            for ticker, value in holdings.items()
        ]
    )


def render_portfolio_dashboard() -> None:
    """Render portfolio input and allocation visualization."""
    st.subheader("Portfolio input")
    holding_text = st.text_area(
        "Enter one holding per line as `TICKER,VALUE`",
        value="AAPL,5000\nMSFT,3000\nBND,2000",
        height=150,
    )

    try:
        portfolio = parse_portfolio_input(holding_text)
    except ValueError:
        st.warning("Enter valid positive values using the TICKER,VALUE format.")
        return

    analysis = calculate_portfolio_allocation(portfolio)
    holdings = [
        (allocation.ticker, allocation.weight) for allocation in analysis.allocations
    ]

    st.plotly_chart(portfolio_allocation_chart(holdings), width="stretch")
    metric_one, metric_two, metric_three = st.columns(3)
    metric_one.metric("Largest holding", f"{analysis.largest_weight:.2%}")
    metric_two.metric("Top 3 concentration", f"{analysis.top_three_weight:.2%}")
    metric_three.metric(
        "Effective holdings",
        f"{analysis.effective_number_of_holdings:.2f}",
    )
    st.caption(analysis.diversification_assessment)

    if st.button("Analyze this portfolio"):
        with st.spinner("Routing portfolio request..."):
            from src.web_app.components.chat import send_chat_query

            session_id = st.session_state.finwise_session_id
            portfolio_summary = holding_text.strip()
            try:
                response = send_chat_query(
                    "Analyze this portfolio allocation and explain the concentration "
                    f"and diversification observations: {portfolio_summary}",
                    session_id,
                    portfolio=portfolio,
                )
            except Exception:  # noqa: BLE001
                response = (
                    "The portfolio workflow is currently unavailable. "
                    "The allocation chart above was calculated locally."
                )
            st.markdown(response)
