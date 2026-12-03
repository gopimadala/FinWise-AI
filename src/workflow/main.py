"""Application entry point for invoking the FinWise AI workflow."""


from uuid import uuid4

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from src.workflow.graph import build_graph


checkpoint = MemorySaver()
session_id = str(uuid4())
session = {"configurable": {"thread_id": session_id}}
config = session


def run_query(query: str, session_id: str | None = None) -> str:
    """Run a query in a persistent in-memory LangGraph conversation."""
    graph = build_graph(checkpointer=checkpoint)
    thread_id = session_id or session["configurable"]["thread_id"]
    query_config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(
        {
            "query": query,
            "messages": [HumanMessage(content=query)],
            "responses": [],
            "errors": [],
        },
        config=query_config,
    )
    return result["final_response"]


def main() -> None:
    print("FinWise AI - type 'quit' or 'exit' to stop.")
    while True:
        query = input("Ask FinWise AI: ").strip()
        if query.lower() in {"quit", "exit"}:
            break
        if not query:
            continue
        print(run_query(query))


if __name__ == "__main__":
    main()
