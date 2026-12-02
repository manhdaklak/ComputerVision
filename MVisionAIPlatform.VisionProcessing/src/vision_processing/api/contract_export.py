"""``vision-openapi``: write the OpenAPI contract the C# backend generates its client from.

The document is built from default settings and empty config folders, so it does not
depend on the local environment; a test keeps the committed copy up to date.
"""

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from vision_processing.api.app import create_app
from vision_processing.settings import Settings

DEFAULT_PATH = Path("contracts/openapi.json")


def contract() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as empty:
        folder = Path(empty)
        # model_construct skips VP_* variables, e.g. a custom app name changing the title.
        settings = Settings.model_construct(
            pipelines_dir=folder, models_dir=folder, references_dir=folder
        )
        return create_app(settings).openapi()


def render() -> str:
    return json.dumps(contract(), indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vision-openapi", description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(), encoding="utf-8", newline="\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
