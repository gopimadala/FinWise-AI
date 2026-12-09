import pytest

from src.core.config import Settings


def test_settings_defaults_to_supported_model(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.setattr("src.core.config.load_dotenv", lambda: None)

    settings = Settings.from_env()

    assert settings.openai_api_key == ""
    assert settings.openai_model == "gpt-4o-mini"
    assert settings.openai_temperature == 0.2
    assert settings.news_cache_ttl_seconds == 900
    assert settings.news_request_retries == 2


def test_settings_reads_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setenv("OPENAI_TEMPERATURE", "0.7")
    monkeypatch.setenv("FINWISE_CHECKPOINT_DB", "data/checkpoints.sqlite3")

    settings = Settings.from_env()

    assert settings.openai_api_key == "test-key"
    assert settings.openai_model == "test-model"
    assert settings.openai_temperature == 0.7
    assert str(settings.checkpoint_db_path) == "data\\checkpoints.sqlite3"


@pytest.mark.parametrize("temperature", ["invalid", "-0.1", "2.1", "inf"])
def test_settings_rejects_invalid_temperature(monkeypatch, temperature):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_TEMPERATURE", temperature)

    with pytest.raises(ValueError, match="OPENAI_TEMPERATURE"):
        Settings.from_env()


@pytest.mark.parametrize(
    ("environment_variable", "invalid_value"),
    [
        ("NEWS_CACHE_TTL_SECONDS", "0"),
        ("NEWS_REQUEST_RETRIES", "-1"),
        ("NEWS_CACHE_TTL_SECONDS", "invalid"),
    ],
)
def test_settings_rejects_invalid_news_configuration(
    monkeypatch,
    environment_variable,
    invalid_value,
):
    monkeypatch.setenv(environment_variable, invalid_value)

    with pytest.raises(ValueError):
        Settings.from_env()


@pytest.mark.parametrize("temperature", [-0.1, 2.1, float("inf"), "invalid"])
def test_settings_direct_construction_validates_temperature(temperature):
    with pytest.raises(ValueError, match="OPENAI_TEMPERATURE"):
        Settings(openai_api_key="test-key", openai_temperature=temperature)
