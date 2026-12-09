"""Document chunking and processing utilities."""

import hashlib

from langchain_core.documents import Document


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Split documents while preserving source metadata and stable chunk IDs."""
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size."
        )

    chunks: list[Document] = []
    for document in documents:
        text = document.page_content.strip()
        if not text:
            continue

        start = 0
        chunk_index = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()
            if chunk_text:
                source = str(document.metadata.get("source", "unknown"))
                identity = f"{source}:{chunk_index}:{chunk_text}"
                chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
                metadata = dict(document.metadata)
                metadata.update(
                    {
                        "chunk_index": chunk_index,
                        "chunk_id": chunk_id,
                    }
                )
                chunks.append(Document(page_content=chunk_text, metadata=metadata))
                chunk_index += 1
            if end == len(text):
                break
            start = max(start + 1, end - chunk_overlap)

    return chunks
