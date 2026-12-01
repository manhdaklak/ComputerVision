"""Application settings from ``VP_``-prefixed environment variables and an optional ``.env``."""

from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class LogFormat(StrEnum):
    JSON = "json"
    TEXT = "text"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VP_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "MVisionAIPlatform.VisionProcessing"
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: LogLevel = "INFO"
    log_format: LogFormat = LogFormat.JSON

    pipelines_dir: Path = Path("config/pipelines")
    models_dir: Path = Path("config/models")
    references_dir: Path = Path("config/references")
    # Preference order; unavailable providers are skipped. On a CUDA machine (e.g. Kaggle)
    # set VP_ONNX_PROVIDERS='["CUDAExecutionProvider", "CPUExecutionProvider"]'.
    onnx_providers: list[str] = Field(default_factory=lambda: ["CPUExecutionProvider"])
    max_image_bytes: int = Field(default=50 * 1024 * 1024, gt=0)
    max_image_pixels: int = Field(default=50_000_000, gt=0)
    max_concurrent_jobs: int = Field(default=2, ge=1, le=64)
    processing_timeout_seconds: float = Field(default=30.0, gt=0, le=600)
    # Inline pipelines let any caller run arbitrary step lists; useful for tuning,
    # usually switched off in production so only catalog pipelines run.
    allow_inline_pipelines: bool = True
