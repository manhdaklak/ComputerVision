"""Liveness and readiness probes."""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from vision_processing import __version__

router = APIRouter(prefix="/health", tags=["health"])


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str


@router.get("/live")
def live() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)


@router.get("/ready")
def ready() -> HealthResponse:
    # Pipelines are loaded and validated in create_app, so a running app is ready.
    # Checks for lazily loaded models belong here once models exist.
    return HealthResponse(status="ok", version=__version__)
