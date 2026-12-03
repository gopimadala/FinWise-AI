from dataclasses import dataclass
import math
import os
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    openai_model: str = "gpt-4o-mini"
    openai_temperature: float = 0.2
    checkpoint_db_path: Path = Path.home() / ".finwise-ai" / "checkpoints.sqlite3"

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

    @classmethod
    def from_env(cls) -> "Settings":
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

        return cls(
            openai_api_key=api_key,
            openai_model=model,
            openai_temperature=temperature,
            checkpoint_db_path=Path(checkpoint_db_path),
        )


settings = Settings.from_env()