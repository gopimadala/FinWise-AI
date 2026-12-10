"""Market information dashboard component."""

import math
import re

import streamlit as st

from src.web_app.charts import market_history_chart
from src.web_app.components.chat import send_chat_query_with_metadata


def normalize_ticker(ticker: str) -> str:
    """Normalize a ticker symbol for display and workflow input."""
    return re.sub(r"[^A-Z0-9.^-]", "", ticker.upper().strip())


def extract_valid_history(history: dict) -> list[tuple[str, float]]:
    """Extract finite, chart-safe history rows."""
    if "error" in history:
        return []

    rows = history.get("history", [])
    if not isinstance(rows, list):
        return []

    valid_rows: list[tuple[str, float]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        date = str(row.get("date", "")).strip()
        try:
            close = float(row.get("close"))
        except (TypeError, ValueError):
            continue
        if date and math.isfinite(close):
            valid_rows.append((date, close))
    return valid_rows


def render_market_dashboard() -> None:
    """Render market request controls and workflow output."""
    st.subheader("Market information")
    ticker = normalize_ticker(
        st.text_input("Ticker symbol", value="AAPL", max_chars=20)
    )

    if not ticker:
        st.warning("Enter a ticker symbol.")
        return

    if st.button("Retrieve market information"):
        with st.spinner(f"Retrieving information for {ticker}..."):
            try:
                result = send_chat_query_with_metadata(
                    f"Provide current market information for {ticker}. "
                    "Include the data source and timestamp when available.",
                    st.session_state.finwise_session_id,
                )
            except Exception:  # noqa: BLE001
                result = {
                    "response": (
                        f"The market workflow is currently unavailable for {ticker}. "
                        "Please try again later."
                    ),
                    "agents": [],
                    "market": {
                        "quote": {"error": "Market provider unavailable."},
                        "history": {"error": "Historical provider unavailable."},
                    },
                }

            snapshot = result.get("market", {})
            quote = snapshot.get("quote", {})
            history = snapshot.get("history", {})

            if "error" not in quote:
                quote_col, change_col = st.columns(2)
                quote_col.metric("Latest price", f"{quote.get('price', 'N/A')}")
                change_col.metric(
                    "Change",
                    str(quote.get("change_percent", "N/A")),
                )
                st.caption(
                    f"Source: {quote.get('source', 'Unknown')} | "
                    f"Timestamp: {quote.get('timestamp', 'Unknown')} | "
                    f"Freshness: {quote.get('freshness', 'Unknown')}"
                )
            else:
                st.warning(str(quote.get("error", "Quote unavailable.")))

            history_rows = extract_valid_history(history)
            if history_rows:
                st.plotly_chart(
                    market_history_chart(
                        [date for date, _ in history_rows],
                        [close for _, close in history_rows],
                        ticker,
                    ),
                    width="stretch",
                )
                st.caption(
                    f"Source: {history.get('source', 'Unknown')} | "
                    f"Timestamp: {history.get('timestamp', 'Unknown')} | "
                    f"Freshness: {history.get('freshness', 'Unknown')}"
                )
            elif "error" in history:
                st.warning(str(history.get("error", "Historical data unavailable.")))

            st.markdown(result["response"])
