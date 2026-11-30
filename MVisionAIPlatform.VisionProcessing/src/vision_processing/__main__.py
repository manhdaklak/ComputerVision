"""Entry point: ``vision-processing`` or ``python -m vision_processing``."""

import uvicorn

from vision_processing.api.app import create_app
from vision_processing.log import configure_logging
from vision_processing.settings import Settings


def main() -> None:
    settings = Settings()
    configure_logging(settings.log_level, settings.log_format)
    # log_config=None keeps uvicorn from replacing the logging set up above; its access log is
    # off because RequestContextMiddleware already logs each request with ids and duration.
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        log_config=None,
        access_log=False,
    )


if __name__ == "__main__":
    main()
