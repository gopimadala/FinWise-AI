"""Streamlit application entry point."""

import sys
from pathlib import Path

# Add the repository root to Python's module search path.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.web_app.components.chat import render_chat
from src.web_app.components.goal_planner import render_goal_planner
from src.web_app.components.market_dashboard import render_market_dashboard
from src.web_app.components.portfolio_dashboard import render_portfolio_dashboard
from src.workflow.main import create_session_id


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
        page_icon="💰",
        layout="wide",
    )
    initialize_session()

    st.markdown(
        """
        <style>
        :root {
            --finwise-navy: #17324d;
            --finwise-blue: #2f80ed;
            --finwise-green: #20a66a;
            --finwise-cream: #f5f8fb;
        }
        .stApp {
            background: linear-gradient(135deg, #f8fbff 0%, #eef5f8 100%);
        }
        [data-testid="stHeader"] {
            background: rgba(248, 251, 255, 0.85);
        }
        [data-testid="stSidebar"] {
            background: #17324d;
        }
        [data-testid="stSidebar"] * {
            color: #f8fbff;
        }
        [data-testid="stSidebar"] .stButton > button,
        [data-testid="stSidebar"] .stButton > button * {
            color: #17324d !important;
        }
        [data-testid="stSidebar"] .stButton > button {
            background: #ffffff;
            border: 1px solid #dfe8ef;
        }
        [data-testid="stSidebar"] .stButton > button:hover,
        [data-testid="stSidebar"] .stButton > button:hover * {
            color: #17324d !important;
            background: #eaf2f8;
            border-color: #20a66a;
        }
        [data-testid="stSidebar"] hr {
            border-color: rgba(255, 255, 255, 0.25);
        }
        h1, h2, h3 {
            color: var(--finwise-navy);
        }
        [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
            border-bottom: 3px solid var(--finwise-green);
            color: var(--finwise-navy);
        }
        [data-testid="stMetric"] {
            background: white;
            border: 1px solid #dfe8ef;
            border-radius: 12px;
            padding: 14px;
            box-shadow: 0 3px 12px rgba(23, 50, 77, 0.07);
        }
        .stButton > button {
            border-radius: 8px;
            border: 1px solid #2f80ed;
            color: #17324d;
            background: white;
            font-weight: 600;
        }
        .stButton > button:hover {
            border-color: #20a66a;
            color: #20a66a;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("FinWise AI")
    st.caption(
        "Educational multi-agent personal finance assistant "
        "(not personalized financial, investment, tax, or legal advice)"
    )

    with st.sidebar:
        st.header("FinWise")
        if st.button("Clear conversation"):
            st.session_state.chat_messages = []
            st.session_state.finwise_session_id = create_session_id()
            st.rerun()

        st.divider()
        st.markdown(
            "FinWise AI is an educational prototype. "
            "It does not execute trades or provide guaranteed projections."
        )

    chat_tab, portfolio_tab, market_tab, goal_tab = st.tabs(
        ["Chat", "Portfolio", "Market", "Goals"]
    )
    with chat_tab:
        render_chat()
    with market_tab:
        render_market_dashboard()
    with portfolio_tab:
        render_portfolio_dashboard()
    with goal_tab:
        render_goal_planner()


if __name__ == "__main__":
    main()
