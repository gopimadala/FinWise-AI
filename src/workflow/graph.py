"""Build the LangGraph workflow for FinWise AI."""

from collections.abc import Callable

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from src.agents.finance_qa.agent import finance_qa_agent
from src.agents.goal_planning.agent import goal_planning_agent
from src.agents.market_analysis.agent import market_analysis_agent
from src.agents.news_synthesizer.agent import news_synthesizer_agent
from src.agents.orchestrator import AGENT_NODES, dispatch_agents, orchestrator_node
from src.agents.portfolio_analysis.agent import portfolio_analysis_agent
from src.agents.synthesizer import synthesizer_node
from src.agents.tax_education.agent import tax_education_agent
from src.models.schemas import RouteIntent
from src.rag.retriever import RAGRetriever
from src.workflow.state import FinWiseState

AGENT_LABELS = {
    RouteIntent.FINANCE_QA: "Finance Q&A",
    RouteIntent.PORTFOLIO: "Portfolio analysis",
    RouteIntent.MARKET: "Market analysis",
    RouteIntent.GOAL_PLANNING: "Goal planning",
    RouteIntent.NEWS: "Financial news",
    RouteIntent.TAX: "Tax education",
}


def _placeholder_agent(route: RouteIntent) -> Callable[[FinWiseState], dict]:
    label = AGENT_LABELS[route]

    def run_agent(state: FinWiseState) -> dict:
        query = state.get("query", "")
        return {
            "responses": [
                (
                    f"{label} agent received the request: {query}. "
                    "This specialist agent is not implemented yet."
                )
            ]
        }

    return run_agent


def build_graph(
    chat_model: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    rag_retriever: RAGRetriever | None = None,
):
    graph = StateGraph(FinWiseState)
    graph.add_node(
        "orchestrator",
        lambda state: orchestrator_node(state, chat_model),
    )
    for route, node_name in AGENT_NODES.items():
        if route == RouteIntent.FINANCE_QA:
            graph.add_node(
                node_name,
                lambda state: finance_qa_agent(
                    state,
                    chat_model,
                    rag_retriever,
                ),
            )
        elif route == RouteIntent.TAX:
            graph.add_node(
                node_name,
                lambda state: tax_education_agent(state, chat_model),
            )
        elif route == RouteIntent.MARKET:
            graph.add_node(
                node_name,
                lambda state: market_analysis_agent(state, chat_model),
            )
        elif route == RouteIntent.PORTFOLIO:
            graph.add_node(
                node_name,
                lambda state: portfolio_analysis_agent(state, chat_model),
            )
        elif route == RouteIntent.GOAL_PLANNING:
            graph.add_node(
                node_name,
                lambda state: goal_planning_agent(state, chat_model),
            )
        elif route == RouteIntent.NEWS:
            graph.add_node(
                node_name,
                lambda state: news_synthesizer_agent(state, chat_model),
            )
        else:
            graph.add_node(node_name, _placeholder_agent(route))
    graph.add_node(
        "synthesize",
        lambda state: synthesizer_node(state, chat_model),
    )

    graph.add_edge(START, "orchestrator")
    graph.add_conditional_edges(
        "orchestrator",
        dispatch_agents,
        {
            "finance_qa_agent": "finance_qa_agent",
            "portfolio_analysis_agent": "portfolio_analysis_agent",
            "market_analysis_agent": "market_analysis_agent",
            "goal_planning_agent": "goal_planning_agent",
            "news_synthesizer_agent": "news_synthesizer_agent",
            "tax_education_agent": "tax_education_agent",
            "synthesize": "synthesize",
        },
    )

    graph.add_edge("finance_qa_agent", "synthesize")
    graph.add_edge("portfolio_analysis_agent", "synthesize")
    graph.add_edge("market_analysis_agent", "synthesize")
    graph.add_edge("goal_planning_agent", "synthesize")
    graph.add_edge("news_synthesizer_agent", "synthesize")
    graph.add_edge("tax_education_agent", "synthesize")
    graph.add_edge("synthesize", END)
    return graph.compile(checkpointer=checkpointer)
