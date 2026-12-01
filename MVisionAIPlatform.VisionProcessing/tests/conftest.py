import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from paths import NO_MODELS_DIR, TEST_PIPELINES_DIR

from vision_processing.api.app import create_app
from vision_processing.settings import Settings


@pytest.fixture
def settings() -> Settings:
    # _env_file=None keeps a developer's local .env from changing test results.
    return Settings(_env_file=None, pipelines_dir=TEST_PIPELINES_DIR, models_dir=NO_MODELS_DIR)


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings)


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app, raise_server_exceptions=False)
