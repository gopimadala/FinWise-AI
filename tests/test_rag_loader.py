import pytest
from langchain_core.documents import Document

from src.rag.document_loader import (
    DocumentLoadError,
    load_trusted_documents,
)


def test_load_trusted_documents_reads_supported_files(tmp_path):
    (tmp_path / "supported.txt").write_text("Financial text", encoding="utf-8")
    (tmp_path / "ignored.pdf").write_text("Ignored", encoding="utf-8")

    documents = load_trusted_documents(tmp_path)

    assert len(documents) == 1
    assert isinstance(documents[0], Document)
    assert documents[0].page_content == "Financial text"
    assert documents[0].metadata["source"] == "supported.txt"
    assert documents[0].metadata["document_type"] == "trusted_local"


def test_load_trusted_documents_skips_empty_files(tmp_path):
    (tmp_path / "empty.md").write_text("  ", encoding="utf-8")

    assert load_trusted_documents(tmp_path) == []


def test_load_trusted_documents_rejects_missing_directory(tmp_path):
    missing = tmp_path / "missing"

    with pytest.raises(DocumentLoadError, match="does not exist"):
        load_trusted_documents(missing)
