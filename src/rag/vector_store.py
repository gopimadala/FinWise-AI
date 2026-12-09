"""Persistent ChromaDB storage for trusted financial documents."""

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.core.config import Settings, settings
from src.rag.document_loader import load_trusted_documents
from src.rag.document_processor import chunk_documents
from src.rag.embeddings import get_embeddings


class VectorStoreError(RuntimeError):
    """Raised when the financial knowledge vector store cannot be used."""


class RAGVectorStore:
    """Manage persistent Chroma storage and retrieval."""

    def __init__(
        self,
        config: Settings | None = None,
        embeddings: Embeddings | None = None,
    ) -> None:
        configured_settings = config or settings
        persist_directory = configured_settings.rag_vector_store_path.expanduser()
        persist_directory.mkdir(parents=True, exist_ok=True)
        self.persist_directory = str(persist_directory)
        self.collection_name = configured_settings.rag_collection_name
        self.embedding_function: Embeddings

        try:
            embedding_function = get_embeddings(configured_settings, embeddings)
            self.embedding_function = embedding_function
            self.store = Chroma(
                collection_name=self.collection_name,
                embedding_function=embedding_function,
                persist_directory=self.persist_directory,
            )
        except Exception as exc:
            raise VectorStoreError(
                "Could not initialize the financial knowledge vector store."
            ) from exc

        self.documents_path = configured_settings.rag_documents_path
        self.chunk_size = configured_settings.rag_chunk_size
        self.chunk_overlap = configured_settings.rag_chunk_overlap

    def is_empty(self) -> bool:
        """Return whether the Chroma collection has no stored chunks."""
        try:
            return len(self.store.get(include=[]).get("ids", [])) == 0
        except Exception as exc:
            raise VectorStoreError(
                "Could not inspect the financial knowledge vector store."
            ) from exc

    def ingest(self) -> int:
        """Ingest trusted local documents and return the number of chunks stored."""
        documents = load_trusted_documents(self.documents_path)
        chunks = chunk_documents(
            documents,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        try:
            desired_chunks = {
                str(chunk.metadata["chunk_id"]): chunk for chunk in chunks
            }
            existing_ids = set(self.store.get(include=[]).get("ids", []))
            stale_ids = sorted(existing_ids - set(desired_chunks))
            if stale_ids:
                self.store.delete(ids=stale_ids)

            new_chunks = [
                chunk
                for chunk_id, chunk in desired_chunks.items()
                if chunk_id not in existing_ids
            ]
            if new_chunks:
                new_ids = [str(chunk.metadata["chunk_id"]) for chunk in new_chunks]
                self.store.add_documents(new_chunks, ids=new_ids)
        except Exception as exc:
            raise VectorStoreError(
                "Could not synchronize trusted financial documents in ChromaDB."
            ) from exc
        return len(desired_chunks)

    def similarity_search(
        self,
        query: str,
        top_k: int,
    ) -> list[tuple[Document, float]]:
        """Retrieve document chunks and Chroma relevance scores."""
        if not query.strip():
            return []
        try:
            return self.store.similarity_search_with_score(query=query, k=top_k)
        except Exception as exc:
            raise VectorStoreError(
                "Could not retrieve financial knowledge from ChromaDB."
            ) from exc

    def reset(self) -> None:
        """Delete and recreate the configured collection."""
        try:
            self.store.delete_collection()
            self.store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_function,
                persist_directory=self.persist_directory,
            )
        except Exception as exc:
            raise VectorStoreError(
                "Could not reset the financial knowledge vector store."
            ) from exc
