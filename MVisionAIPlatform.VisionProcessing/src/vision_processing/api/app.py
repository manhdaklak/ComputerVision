"""FastAPI application factory."""

from fastapi import FastAPI

from vision_processing import __version__
from vision_processing.api import health
from vision_processing.api.errors import register_error_handlers
from vision_processing.api.middleware import RequestContextMiddleware
from vision_processing.settings import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    app = FastAPI(title=settings.app_name, version=__version__)
    app.state.settings = settings
    app.add_middleware(RequestContextMiddleware)
    register_error_handlers(app)
    app.include_router(health.router)
    return app
