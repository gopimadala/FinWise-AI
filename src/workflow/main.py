"""Application entry point for invoking the FinWise AI workflow."""

from uuid import uuid4

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from src.core.config import settings
from src.workflow.graph import build_graph


def create_session_id() -> str:
    """Create an unpredictable identifier for one conversation session."""
    return str(uuid4())


def run_query(query: str, session_id: str | None = None) -> str:
    """Run a query in an isolated, SQLite-checkpointed session."""
    thread_id = create_session_id() if session_id is None else session_id.strip()
    if not thread_id:
        raise ValueError("session_id must not be empty.")

    settings.checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(settings.checkpoint_db_path)) as checkpoint:
        graph = build_graph(checkpointer=checkpoint)
        result = graph.invoke(
            {
                "query": query,
                "messages": [HumanMessage(content=query)],
                "responses": [],
                "errors": [],
            },
            config={"configurable": {"thread_id": thread_id}},
        )
    return result["final_response"]


def main() -> None:
    session_id = input("Session ID (leave blank for a new session): ").strip()
    if not session_id:
        session_id = create_session_id()
    print(f"Session ID: {session_id}")
    print("FinWise AI - type 'quit' or 'exit' to stop.")
    while True:
        query = input("Ask FinWise AI: ").strip()
        if query.lower() in {"quit", "exit"}:
            break
        if not query:
            continue
        print(run_query(query, session_id))


if __name__ == "__main__":
    main()
