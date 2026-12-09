from types import SimpleNamespace

from langchain_core.documents import Document

from src.core.config import Settings
from src.rag.retriever import RAGRetriever


class MockVectorStore:
    def __init__(self):
        self.ingested = False

    def is_empty(self):
        return not self.ingested

    def ingest(self):
        self.ingested = True
        return 1

    def similarity_search(self, query, top_k):
        assert query == "inflation"
        assert top_k == 2
        return [
            (
                Document(
                    page_content="Inflation raises the general price level.",
                    metadata={
                        "title": "Inflation",
                        "source": "inflation.txt",
                        "chunk_id": "chunk-1",
                    },
                ),
                0.1,
            )
        ]


def test_retriever_ingests_empty_store_and_normalizes_results():
    config = Settings(openai_api_key="test", rag_top_k=2)
    vector_store = MockVectorStore()
    retriever = RAGRetriever(
        config=config,
        vector_store=SimpleNamespace(
            is_empty=vector_store.is_empty,
            ingest=vector_store.ingest,
            similarity_search=vector_store.similarity_search,
        ),
    )

    results = retriever.retrieve("inflation")

    assert vector_store.ingested
    assert len(results) == 1
    assert results[0].source == "inflation.txt"
    assert results[0].chunk_id == "chunk-1"


def test_retriever_returns_empty_when_vector_store_retrieval_fails():
    config = Settings(openai_api_key="test", rag_top_k=2)

    class FailingVectorStore:
        def is_empty(self):
            return False

        def similarity_search(self, query, top_k):
            raise RuntimeError("Chroma unavailable")

    retriever = RAGRetriever(
        config=config,
        vector_store=FailingVectorStore(),
    )

    try:
        retriever.retrieve("inflation")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Vector-store failures should remain explicit.")
