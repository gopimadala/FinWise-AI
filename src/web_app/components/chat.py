"""Conversational chat component."""

import logging

import streamlit as st

from src.models.schemas import GoalInput, PortfolioInput
from src.workflow.main import run_query, run_query_with_metadata

logger = logging.getLogger(__name__)


def send_chat_query(
    query: str,
    session_id: str,
    *,
    portfolio: PortfolioInput | dict[str, object] | None = None,
    goal: GoalInput | dict[str, object] | None = None,
) -> str:
    """Invoke the LangGraph workflow for a chat request."""
    if portfolio is None and goal is None:
        return run_query(query, session_id)
    return run_query(
        query,
        session_id,
        portfolio=portfolio,
        goal=goal,
    )


def send_chat_query_with_metadata(query: str, session_id: str) -> dict:
    """Invoke the workflow and include routed specialist agent names."""
    return run_query_with_metadata(query, session_id)


def format_agent_labels(routes: list[str]) -> str:
    """Convert route identifiers into readable UI labels."""
    labels = {
        "finance_qa": "Finance Q&A",
        "portfolio": "Portfolio analysis",
        "market": "Market analysis",
        "goal_planning": "Goal planning",
        "news": "Financial news",
        "tax": "Tax education",
    }
    return ", ".join(labels.get(route, route) for route in routes)


def render_chat() -> None:
    """Render the conversational chat interface."""
    st.subheader("Ask FinWise AI")
    st.caption(
        "Educational information only. Responses are not individualized investment "
        "or tax advice."
    )

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("agents"):
                st.caption("Agents called: " + format_agent_labels(message["agents"]))

    prompt = st.chat_input("Ask about finance, markets, goals, portfolio, news, or tax")
    if not prompt:
        return

    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with (
        st.chat_message("assistant"),
        st.spinner("FinWise AI is analyzing your request..."),
    ):
        try:
            result = send_chat_query_with_metadata(
                prompt,
                st.session_state.finwise_session_id,
            )
            response = result["response"]
            agents = result["agents"]
        except Exception:
            logger.exception("Streamlit chat request failed.")
            response = (
                "I could not complete that request because the FinWise workflow "
                "is currently unavailable. Please try again."
            )
            agents = []
        st.markdown(response)
        if agents:
            st.caption("Agents called: " + format_agent_labels(agents))

    st.session_state.chat_messages.append(
        {"role": "assistant", "content": response, "agents": agents}
    )
