"""OpenAI embeddings construction for FinWise RAG."""

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from src.core.config import Settings, settings


class EmbeddingConfigurationError(RuntimeError):
    """Raised when an embeddings provider cannot be configured."""


def get_embeddings(
    config: Settings | None = None,
    embeddings: Embeddings | None = None,
) -> Embeddings:
    """Create the configured OpenAI embeddings provider or use an injected provider."""
    if embeddings is not None:
        return embeddings

    configured_settings = config or settings
    if not configured_settings.openai_api_key:
        raise EmbeddingConfigurationError(
            "OPENAI_API_KEY is not set. RAG embeddings are unavailable."
        )
    try:
        return OpenAIEmbeddings(
            model=configured_settings.rag_embedding_model,
            api_key=configured_settings.openai_api_key,
        )
    except Exception as exc:
        raise EmbeddingConfigurationError(
            "Could not initialize the configured OpenAI embeddings provider."
        ) from exc
