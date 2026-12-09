"""Retriever for the trusted FinWise financial knowledge base."""

from dataclasses import dataclass

from langchain_core.embeddings import Embeddings

from src.core.config import Settings, settings
from src.rag.vector_store import RAGVectorStore


@dataclass(frozen=True)
class RetrievalResult:
    """A normalized retrieved knowledge chunk."""

    text: str
    title: str
    source: str
    chunk_id: str
    score: float


class RAGRetriever:
    """Retrieve normalized chunks from the persistent RAG vector store."""

    def __init__(
        self,
        config: Settings | None = None,
        embeddings: Embeddings | None = None,
        vector_store: RAGVectorStore | None = None,
    ) -> None:
        configured_settings = config or settings
        self.top_k = configured_settings.rag_top_k
        self.vector_store = vector_store or RAGVectorStore(
            configured_settings,
            embeddings,
        )

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievalResult]:
        """Return the strongest matching trusted document chunks."""
        limit = self.top_k if top_k is None else top_k
        if limit < 1:
            return []
        if self.vector_store.is_empty():
            self.vector_store.ingest()

        matches = self.vector_store.similarity_search(query, limit)
        return [
            RetrievalResult(
                text=document.page_content,
                title=str(document.metadata.get("title", "Financial knowledge")),
                source=str(document.metadata.get("source", "unknown")),
                chunk_id=str(document.metadata.get("chunk_id", "")),
                score=float(score),
            )
            for document, score in matches
            if document.page_content.strip()
        ]
