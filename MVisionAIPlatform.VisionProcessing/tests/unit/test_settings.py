import pytest
from pydantic import ValidationError

from vision_processing.settings import LogFormat, Settings


def test_defaults_apply_without_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("VP_PORT", "VP_LOG_LEVEL", "VP_LOG_FORMAT", "VP_HOST"):
        monkeypatch.delenv(key, raising=False)

    settings = Settings(_env_file=None)

    assert settings.port == 8000
    assert settings.host == "127.0.0.1"
    assert settings.log_level == "INFO"
    assert settings.log_format is LogFormat.JSON


def test_environment_variables_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VP_PORT", "9100")
    monkeypatch.setenv("VP_LOG_FORMAT", "text")

    settings = Settings(_env_file=None)

    assert settings.port == 9100
    assert settings.log_format is LogFormat.TEXT


@pytest.mark.parametrize(("key", "value"), [("VP_PORT", "0"), ("VP_LOG_LEVEL", "VERBOSE")])
def test_invalid_values_are_rejected(monkeypatch: pytest.MonkeyPatch, key: str, value: str) -> None:
    monkeypatch.setenv(key, value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)
