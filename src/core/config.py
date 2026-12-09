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
        )


settings = Settings.from_env()
