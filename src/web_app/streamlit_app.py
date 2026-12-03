"""Streamlit application entry point."""

import streamlit as st

from src.workflow.main import create_session_id
from src.web_app.components.chat import render_chat
from src.web_app.components.market_dashboard import render_market_dashboard
from src.web_app.components.portfolio_dashboard import render_portfolio_dashboard


def initialize_session() -> None:
    """Initialize process-local Streamlit session state."""
    if "finwise_session_id" not in st.session_state:
        st.session_state.finwise_session_id = create_session_id()
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []


def main() -> None:
    """Render the FinWise AI Streamlit application."""
    st.set_page_config(
        page_title="FinWise AI",
        page_icon="FW",
        layout="wide",
    )
    initialize_session()

    st.title("FinWise AI")
    st.caption(
        "Educational multi-agent personal finance assistant "
        "(not personalized financial, investment, tax, or legal advice)"
    )

    with st.sidebar:
        st.header("Session")
        st.text_input(
            "Session ID",
            value=st.session_state.finwise_session_id,
            disabled=True,
        )
        if st.button("Clear conversation"):
            st.session_state.chat_messages = []
            st.session_state.finwise_session_id = create_session_id()
            st.rerun()

        st.divider()
        st.markdown(
            "FinWise AI is an educational prototype. "
            "It does not execute trades or provide guaranteed projections."
        )

    chat_tab, portfolio_tab, market_tab = st.tabs(
        ["Conversation", "Portfolio", "Market"]
    )
    with chat_tab:
        render_chat()
    with market_tab:
        render_market_dashboard()
    with portfolio_tab:
        render_portfolio_dashboard()


if __name__ == "__main__":
    main()
