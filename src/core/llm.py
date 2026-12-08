from langchain_openai import ChatOpenAI
from openai import OpenAI

from src.core.config import Settings, settings


class LLMConfigurationError(RuntimeError):
    """Raised when LLM configuration is missing or invalid."""


class LLMVerificationError(RuntimeError):
    """Raised when a live OpenAI connectivity check fails."""


def get_openai_client(config: Settings | None = None) -> OpenAI:
    configured_settings = config or settings
    if not configured_settings.openai_api_key:
        raise LLMConfigurationError(
            "OPENAI_API_KEY is not set. Add it to .env or export it as an environment variable."
        )

    try:
        return OpenAI(api_key=configured_settings.openai_api_key)
    except Exception as exc:
        raise LLMConfigurationError("Could not initialize the OpenAI client.") from exc


def get_chat_model(config: Settings | None = None) -> ChatOpenAI:
    configured_settings = config or settings
    if not configured_settings.openai_api_key:
        raise LLMConfigurationError(
            "OPENAI_API_KEY is not set. Add it to .env or export it as an environment variable."
        )

    try:
        return ChatOpenAI(
            model=configured_settings.openai_model,
            temperature=configured_settings.openai_temperature,
            api_key=configured_settings.openai_api_key,
        )
    except Exception as exc:
        raise LLMConfigurationError(
            "Could not initialize the configured chat model."
        ) from exc


def verify_openai_connection(config: Settings | None = None) -> str:
    configured_settings = config or settings
    client = get_openai_client(configured_settings)

    try:
        response = client.chat.completions.create(
            model=configured_settings.openai_model,
            messages=[{"role": "user", "content": "Reply with the single word: OK"}],
            max_tokens=5,
            temperature=configured_settings.openai_temperature,
        )
        return response.choices[0].message.content or ""
    except Exception as exc:
        raise LLMVerificationError("OpenAI connection verification failed.") from exc


if __name__ == "__main__":
    try:
        print(verify_openai_connection())
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
