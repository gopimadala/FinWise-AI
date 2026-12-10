from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    openai_model: str = "gpt-4o-mini"
    openai_temperature: float = 0.2
    checkpoint_db_path: Path = Path.home() / ".finwise-ai" / "checkpoints.sqlite3"
    alpha_vantage_api_key: str = ""
    market_cache_ttl_seconds: int = 1800
    market_request_retries: int = 2
    news_cache_ttl_seconds: int = 900
    news_request_retries: int = 2
    rag_documents_path: Path = Path("src") / "data" / "financial_knowledge"
    rag_vector_store_path: Path = Path("src") / "data" / "vector_store"
    rag_collection_name: str = "finwise-financial-knowledge"
    rag_chunk_size: int = 800
    rag_chunk_overlap: int = 150
    rag_top_k: int = 4
    rag_embedding_model: str = "text-embedding-3-small"

    def __post_init__(self) -> None:
        api_key = self.openai_api_key.strip()
        model = self.openai_model.strip() or "gpt-4o-mini"

        try:
            temperature = float(self.openai_temperature)
        except (TypeError, ValueError) as exc:
            raise ValueError("OPENAI_TEMPERATURE must be a number.") from exc

        if not math.isfinite(temperature) or not 0.0 <= temperature <= 2.0:
            raise ValueError("OPENAI_TEMPERATURE must be between 0.0 and 2.0.")

        object.__setattr__(self, "openai_api_key", api_key)
        object.__setattr__(self, "openai_model", model)
        object.__setattr__(self, "openai_temperature", temperature)
        object.__setattr__(
            self,
            "checkpoint_db_path",
            Path(self.checkpoint_db_path).expanduser(),
        )
        object.__setattr__(
            self,
            "rag_documents_path",
            Path(self.rag_documents_path).expanduser(),
        )
        object.__setattr__(
            self,
            "rag_vector_store_path",
            Path(self.rag_vector_store_path).expanduser(),
        )
        object.__setattr__(
            self,
            "rag_collection_name",
            self.rag_collection_name.strip() or "finwise-financial-knowledge",
        )
        object.__setattr__(
            self,
            "rag_embedding_model",
            self.rag_embedding_model.strip() or "text-embedding-3-small",
        )
        object.__setattr__(
            self,
            "alpha_vantage_api_key",
            self.alpha_vantage_api_key.strip(),
        )
        if self.market_cache_ttl_seconds < 1:
            raise ValueError("MARKET_CACHE_TTL_SECONDS must be at least 1.")
        if self.market_request_retries < 0:
            raise ValueError("MARKET_REQUEST_RETRIES must be at least 0.")
        if self.news_cache_ttl_seconds < 1:
            raise ValueError("NEWS_CACHE_TTL_SECONDS must be at least 1.")
        if self.news_request_retries < 0:
            raise ValueError("NEWS_REQUEST_RETRIES must be at least 0.")
        if self.rag_chunk_size < 100:
            raise ValueError("RAG_CHUNK_SIZE must be at least 100.")
        if self.rag_chunk_overlap < 0:
            raise ValueError("RAG_CHUNK_OVERLAP must be non-negative.")
        if self.rag_chunk_overlap >= self.rag_chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE.")
        if self.rag_top_k < 1:
            raise ValueError("RAG_TOP_K must be at least 1.")

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv()
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
        model = model or "gpt-4o-mini"

        temperature_text = os.getenv("OPENAI_TEMPERATURE", "0.2").strip()
        try:
            temperature = float(temperature_text)
        except ValueError as exc:
            raise ValueError("OPENAI_TEMPERATURE must be a number.") from exc

        if not math.isfinite(temperature) or not 0.0 <= temperature <= 2.0:
            raise ValueError("OPENAI_TEMPERATURE must be between 0.0 and 2.0.")

        checkpoint_db_path = os.getenv("FINWISE_CHECKPOINT_DB", "").strip()
        if not checkpoint_db_path:
            checkpoint_db_path = str(
                Path.home() / ".finwise-ai" / "checkpoints.sqlite3"
            )

        alpha_vantage_api_key = os.getenv("ALPHA_VANTAGE_API_KEY", "").strip()
        try:
            market_cache_ttl_seconds = int(
                os.getenv("MARKET_CACHE_TTL_SECONDS", "1800").strip()
            )
            market_request_retries = int(
                os.getenv("MARKET_REQUEST_RETRIES", "2").strip()
            )
            news_cache_ttl_seconds = int(
                os.getenv("NEWS_CACHE_TTL_SECONDS", "900").strip()
            )
            news_request_retries = int(os.getenv("NEWS_REQUEST_RETRIES", "2").strip())
        except ValueError as exc:
            raise ValueError(
                "Market and news cache/retry environment variables must be integers."
            ) from exc

        try:
            rag_chunk_size = int(os.getenv("RAG_CHUNK_SIZE", "800").strip())
            rag_chunk_overlap = int(os.getenv("RAG_CHUNK_OVERLAP", "150").strip())
            rag_top_k = int(os.getenv("RAG_TOP_K", "4").strip())
        except ValueError as exc:
            raise ValueError(
                "RAG chunk size, overlap, and top-k variables must be integers."
            ) from exc

        rag_documents_path = os.getenv("RAG_DOCUMENTS_PATH", "").strip()
        rag_vector_store_path = os.getenv("RAG_VECTOR_STORE_PATH", "").strip()

        return cls(
            openai_api_key=api_key,
            openai_model=model,
            openai_temperature=temperature,
            checkpoint_db_path=Path(checkpoint_db_path),
            alpha_vantage_api_key=alpha_vantage_api_key,
            market_cache_ttl_seconds=market_cache_ttl_seconds,
            market_request_retries=market_request_retries,
            news_cache_ttl_seconds=news_cache_ttl_seconds,
            news_request_retries=news_request_retries,
            rag_documents_path=Path(
                rag_documents_path or str(Path("src") / "data" / "financial_knowledge")
            ),
            rag_vector_store_path=Path(
                rag_vector_store_path or str(Path("src") / "data" / "vector_store")
            ),
            rag_collection_name=os.getenv(
                "RAG_COLLECTION_NAME",
                "finwise-financial-knowledge",
            ).strip(),
            rag_chunk_size=rag_chunk_size,
            rag_chunk_overlap=rag_chunk_overlap,
            rag_top_k=rag_top_k,
            rag_embedding_model=os.getenv(
                "RAG_EMBEDDING_MODEL",
                "text-embedding-3-small",
            ).strip(),
        )


settings = Settings.from_env()
