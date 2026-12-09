from langchain_core.embeddings import Embeddings

from src.core.config import Settings
from src.rag.vector_store import RAGVectorStore


class TestEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), float(text.count("a")), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), float(text.count("a")), 1.0]


def test_vector_store_ingests_and_retrieves_documents(tmp_path):
    documents_path = tmp_path / "documents"
    vector_path = tmp_path / "vector"
    documents_path.mkdir()
    (documents_path / "inflation.txt").write_text(
        "Inflation is the increase in the general level of prices.",
        encoding="utf-8",
    )
    config = Settings(
        openai_api_key="test",
        rag_documents_path=documents_path,
        rag_vector_store_path=vector_path,
        rag_collection_name="test-rag",
        rag_chunk_size=800,
        rag_chunk_overlap=150,
    )

    vector_store = RAGVectorStore(config, TestEmbeddings())

    assert vector_store.ingest() == 1
    matches = vector_store.similarity_search("inflation", 1)

    assert len(matches) == 1
    assert "Inflation" in matches[0][0].page_content


def test_vector_store_ingestion_is_repeatable(tmp_path):
    documents_path = tmp_path / "documents"
    vector_path = tmp_path / "vector"
    documents_path.mkdir()
    (documents_path / "inflation.txt").write_text(
        "Inflation is the increase in the general level of prices.",
        encoding="utf-8",
    )
    config = Settings(
        openai_api_key="test",
        rag_documents_path=documents_path,
        rag_vector_store_path=vector_path,
        rag_collection_name="repeat-rag",
    )
    vector_store = RAGVectorStore(config, TestEmbeddings())

    first_count = vector_store.ingest()
    second_count = vector_store.ingest()

    assert first_count == 1
    assert second_count == 1
    assert len(vector_store.store.get(include=[]).get("ids", [])) == 1


def test_vector_store_ingestion_removes_deleted_documents(tmp_path):
    documents_path = tmp_path / "documents"
    vector_path = tmp_path / "vector"
    documents_path.mkdir()
    document_path = documents_path / "inflation.txt"
    document_path.write_text(
        "Inflation is the increase in the general level of prices.",
        encoding="utf-8",
    )
    config = Settings(
        openai_api_key="test",
        rag_documents_path=documents_path,
        rag_vector_store_path=vector_path,
        rag_collection_name="sync-rag",
    )
    vector_store = RAGVectorStore(config, TestEmbeddings())

    assert vector_store.ingest() == 1
    document_path.unlink()

    assert vector_store.ingest() == 0
    assert vector_store.is_empty()


def test_vector_store_ingestion_replaces_modified_documents(tmp_path):
    documents_path = tmp_path / "documents"
    vector_path = tmp_path / "vector"
    documents_path.mkdir()
    document_path = documents_path / "inflation.txt"
    document_path.write_text(
        "Inflation is the increase in the general level of prices.",
        encoding="utf-8",
    )
    config = Settings(
        openai_api_key="test",
        rag_documents_path=documents_path,
        rag_vector_store_path=vector_path,
        rag_collection_name="modified-rag",
    )
    vector_store = RAGVectorStore(config, TestEmbeddings())

    assert vector_store.ingest() == 1
    document_path.write_text(
        "Inflation is a sustained increase in the general price level.",
        encoding="utf-8",
    )

    assert vector_store.ingest() == 1
    assert len(vector_store.store.get(include=[]).get("ids", [])) == 1
