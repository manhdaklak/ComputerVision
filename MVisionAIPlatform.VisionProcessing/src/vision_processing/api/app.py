"""FastAPI application factory."""

import asyncio

from fastapi import FastAPI

from vision_processing import __version__
from vision_processing.api import health, v1
from vision_processing.api.errors import register_error_handlers
from vision_processing.api.limits import BodySizeLimitMiddleware
from vision_processing.api.middleware import RequestContextMiddleware
from vision_processing.api.openapi import install_contract_schema
from vision_processing.imaging.decode import ImageLimits
from vision_processing.operations import default_registry
from vision_processing.pipeline import PipelineCatalog
from vision_processing.service import ProcessingService
from vision_processing.settings import Settings

# Room for the multipart framing and the JSON request part next to the image.
FORM_OVERHEAD_BYTES = 1024 * 1024


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the app. Invalid pipeline files raise ConfigurationError here, before serving."""
    settings = settings or Settings()
    registry = default_registry()
    service = ProcessingService(
        registry=registry,
        catalog=PipelineCatalog.load(settings.pipelines_dir, registry),
        limits=ImageLimits(
            max_bytes=settings.max_image_bytes, max_pixels=settings.max_image_pixels
        ),
        timeout_seconds=settings.processing_timeout_seconds,
        allow_inline_pipelines=settings.allow_inline_pipelines,
    )

    # One schema per model: PipelineDefinition is both sent (inline) and returned
    # (GET /v1/pipelines/{id}); split input/output schemas would give C# two classes.
    app = FastAPI(title=settings.app_name, version=__version__, separate_input_output_schemas=False)
    app.state.settings = settings
    app.state.service = service
    app.state.limiter = asyncio.Semaphore(settings.max_concurrent_jobs)
    # Added first so it runs inside RequestContextMiddleware and its 413/411 carry ids.
    app.add_middleware(
        BodySizeLimitMiddleware, max_body_bytes=settings.max_image_bytes + FORM_OVERHEAD_BYTES
    )
    app.add_middleware(RequestContextMiddleware)
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(v1.router)
    install_contract_schema(app)
    return app
