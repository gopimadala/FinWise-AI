from langchain_core.embeddings import Embeddings

from src.core.config import Settings
from src.rag.embeddings import (
    EmbeddingConfigurationError,
    get_embeddings,
)


class TestEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


def test_get_embeddings_uses_injected_provider():
    injected = TestEmbeddings()

    assert get_embeddings(embeddings=injected) is injected


def test_get_embeddings_requires_api_key():
    config = Settings(openai_api_key="")

    try:
        get_embeddings(config)
    except EmbeddingConfigurationError as exc:
        assert "OPENAI_API_KEY" in str(exc)
    else:
        raise AssertionError(
            "Missing credentials should raise EmbeddingConfigurationError."
        )
