import pytest
from types import SimpleNamespace
from unittest.mock import Mock

from src.core.config import Settings
from src.core.llm import (
    LLMConfigurationError,
    LLMVerificationError,
    get_chat_model,
    get_openai_client,
    verify_openai_connection,
)


def test_get_chat_model_uses_configured_model_and_temperature():
    config = Settings(
        openai_api_key="test-key",
        openai_model="test-model",
        openai_temperature=0.65,
    )

    model = get_chat_model(config)

    assert model.model_name == "test-model"
    assert model.temperature == 0.65


def test_get_openai_client_requires_api_key():
    config = Settings(openai_api_key="")

    with pytest.raises(LLMConfigurationError, match="OPENAI_API_KEY"):
        get_openai_client(config)


def test_get_chat_model_requires_api_key():
    config = Settings(openai_api_key="")

    with pytest.raises(LLMConfigurationError, match="OPENAI_API_KEY"):
        get_chat_model(config)


def test_get_openai_client_initializes_with_config(monkeypatch):
    openai_constructor = Mock(return_value=Mock())
    monkeypatch.setattr("src.core.llm.OpenAI", openai_constructor)
    config = Settings(openai_api_key="test-key")

    client = get_openai_client(config)

    openai_constructor.assert_called_once_with(api_key="test-key")
    assert client is openai_constructor.return_value


def test_get_chat_model_wraps_constructor_failure(monkeypatch):
    monkeypatch.setattr(
        "src.core.llm.ChatOpenAI",
        Mock(side_effect=RuntimeError("provider initialization failed")),
    )
    config = Settings(openai_api_key="test-key")

    with pytest.raises(
        LLMConfigurationError,
        match="Could not initialize the configured chat model",
    ):
        get_chat_model(config)


def test_verify_openai_connection_handles_success(monkeypatch):
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))]
    )
    create_completion = Mock(return_value=response)
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=create_completion)
        )
    )
    monkeypatch.setattr("src.core.llm.get_openai_client", Mock(return_value=client))
    config = Settings(
        openai_api_key="test-key",
        openai_model="test-model",
        openai_temperature=0.4,
    )

    result = verify_openai_connection(config)

    assert result == "OK"
    create_completion.assert_called_once_with(
        model="test-model",
        messages=[{"role": "user", "content": "Reply with the single word: OK"}],
        max_tokens=5,
        temperature=0.4,
    )


def test_verify_openai_connection_handles_empty_content(monkeypatch):
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=None))]
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=Mock(return_value=response))
        )
    )
    monkeypatch.setattr("src.core.llm.get_openai_client", Mock(return_value=client))

    assert verify_openai_connection(Settings(openai_api_key="test-key")) == ""


def test_verify_openai_connection_wraps_provider_failure(monkeypatch):
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=Mock(side_effect=RuntimeError("provider unavailable"))
            )
        )
    )
    monkeypatch.setattr("src.core.llm.get_openai_client", Mock(return_value=client))

    with pytest.raises(
        LLMVerificationError,
        match="OpenAI connection verification failed",
    ):
        verify_openai_connection(Settings(openai_api_key="test-key"))
