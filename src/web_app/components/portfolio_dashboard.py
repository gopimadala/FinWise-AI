"""Portfolio dashboard component."""

import re

import streamlit as st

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


def render_portfolio_dashboard() -> None:
    """Render portfolio input and allocation visualization."""
    st.subheader("Portfolio input")
    holding_text = st.text_area(
        "Enter one holding per line as `TICKER,VALUE`",
        value="AAPL,5000\nMSFT,3000\nBND,2000",
        height=150,
    )

    holdings = parse_holdings(holding_text)
    if not holdings:
        st.warning("Enter valid positive values using the TICKER,VALUE format.")
        return

    st.plotly_chart(portfolio_allocation_chart(holdings), width="stretch")

    if st.button("Analyze this portfolio"):
        with st.spinner("Routing portfolio request..."):
            from src.web_app.components.chat import send_chat_query

            session_id = st.session_state.finwise_session_id
            portfolio_summary = "; ".join(
                f"{ticker}: {weight:.2%}" for ticker, weight in holdings
            )
            try:
                response = send_chat_query(
                    "Analyze this portfolio allocation and explain the concentration "
                    f"and diversification observations: {portfolio_summary}",
                    session_id,
                )
            except Exception:
                response = (
                    "The portfolio workflow is currently unavailable. "
                    "The allocation chart above was calculated locally."
                )
            st.markdown(response)
