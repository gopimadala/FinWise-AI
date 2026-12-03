"""Conversational chat component."""

import logging

import streamlit as st

from src.workflow.main import run_query


logger = logging.getLogger(__name__)


def send_chat_query(query: str, session_id: str) -> str:
    """Invoke the LangGraph workflow for a chat request."""
    return run_query(query, session_id)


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

    prompt = st.chat_input(
        "Ask about finance, markets, goals, portfolio, news, or tax"
    )
    if not prompt:
        return

    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("FinWise AI is analyzing your request..."):
            try:
                response = send_chat_query(
                    prompt,
                    st.session_state.finwise_session_id,
                )
            except Exception:
                logger.exception("Streamlit chat request failed.")
                response = (
                    "I could not complete that request because the FinWise workflow "
                    "is currently unavailable. Please try again."
                )
            st.markdown(response)

    st.session_state.chat_messages.append(
        {"role": "assistant", "content": response}
    )
