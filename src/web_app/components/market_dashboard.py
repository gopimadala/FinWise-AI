"""Market information dashboard component."""

import re

import streamlit as st

from src.web_app.components.chat import send_chat_query


def normalize_ticker(ticker: str) -> str:
    """Normalize a ticker symbol for display and workflow input."""
    return re.sub(r"[^A-Z0-9.^-]", "", ticker.upper().strip())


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
                response = send_chat_query(
                    f"Provide current educational market information for {ticker}. "
                    "Include the data source and timestamp when available.",
                    st.session_state.finwise_session_id,
                )
            except Exception:
                response = (
                    f"The market workflow is currently unavailable for {ticker}. "
                    "Please try again later."
                )
            st.markdown(response)
