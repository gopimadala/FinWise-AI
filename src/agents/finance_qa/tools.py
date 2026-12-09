"""RAG tools for the Finance Q&A agent."""

import logging

from langchain_core.embeddings import Embeddings

from src.core.config import Settings
from src.rag.retriever import RAGRetriever, RetrievalResult

logger = logging.getLogger(__name__)


def retrieve_financial_knowledge(
    query: str,
    retriever: RAGRetriever | None = None,
    config: Settings | None = None,
    embeddings: Embeddings | None = None,
) -> list[RetrievalResult]:
    """Retrieve trusted financial knowledge with explicit failure handling."""
    if not query.strip():
        return []
    try:
        knowledge_retriever = retriever or RAGRetriever(config, embeddings)
        return knowledge_retriever.retrieve(query)
    except Exception:
        logger.exception("Financial knowledge retrieval failed.")
        return []
