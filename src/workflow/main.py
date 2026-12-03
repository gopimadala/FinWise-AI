"""Application entry point for invoking the FinWise AI workflow."""


from langchain_core.messages import HumanMessage

from src.workflow.graph import build_graph


def run_query(query: str) -> str:
    graph = build_graph()
    result = graph.invoke(
        {
            "query": query,
            "messages": [HumanMessage(content=query)],
            "responses": [],
            "errors": [],
        }
    )
    return result["final_response"]


def main() -> None:
    query = input("Ask FinWise AI: ").strip()
    print(run_query(query))


if __name__ == "__main__":
    main()
