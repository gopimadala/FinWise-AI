from langchain_core.documents import Document

from src.rag.document_processor import chunk_documents


def test_chunk_documents_preserves_metadata_and_stable_ids():
    document = Document(
        page_content="A" * 500,
        metadata={"title": "Test", "source": "test.txt"},
    )

    chunks = chunk_documents(
        [document],
        chunk_size=300,
        chunk_overlap=50,
    )
    repeated = chunk_documents(
        [document],
        chunk_size=300,
        chunk_overlap=50,
    )

    assert len(chunks) >= 2
    assert chunks[0].metadata["title"] == "Test"
    assert chunks[0].metadata["source"] == "test.txt"
    assert chunks[0].metadata["chunk_index"] == 0
    assert [chunk.metadata["chunk_id"] for chunk in chunks] == [
        chunk.metadata["chunk_id"] for chunk in repeated
    ]


def test_chunk_documents_rejects_invalid_overlap():
    try:
        chunk_documents([], chunk_size=100, chunk_overlap=100)
    except ValueError as exc:
        assert "chunk_overlap" in str(exc)
    else:
        raise AssertionError("Invalid chunk overlap should raise ValueError.")
