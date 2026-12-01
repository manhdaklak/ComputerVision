"""Named pipelines loaded from YAML files at startup."""

import logging
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import ValidationError

from vision_processing.errors import ConfigurationError, EngineError, NotFoundError
from vision_processing.operations.registry import OperationRegistry
from vision_processing.pipeline.definition import (
    CompiledPipeline,
    PipelineDefinition,
    compile_pipeline,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CatalogEntry:
    definition: PipelineDefinition
    compiled: CompiledPipeline


class PipelineCatalog:
    def __init__(self, entries: dict[str, CatalogEntry]) -> None:
        self._entries = dict(entries)

    @classmethod
    def load(
        cls,
        directory: Path,
        registry: OperationRegistry,
        model_ids: Collection[str] | None = None,
    ) -> "PipelineCatalog":
        """Load every ``*.yaml`` / ``*.yml`` file; any invalid file stops startup.

        Stored pipelines must pin operation versions so their results stay reproducible
        when a newer operation version is added. An empty directory is allowed (inline
        pipelines still work) but logged as a warning.
        """
        if not directory.is_dir():
            raise ConfigurationError(f"Pipelines directory '{directory}' does not exist.")
        entries: dict[str, CatalogEntry] = {}
        paths = sorted([*directory.glob("*.yaml"), *directory.glob("*.yml")])
        if not paths:
            logger.warning("no pipeline files found", extra={"directory": str(directory)})
        for path in paths:
            definition = _read_definition(path)
            if definition.id in entries:
                raise ConfigurationError(
                    f"Pipeline id '{definition.id}' is defined twice ({path})."
                )
            try:
                compiled = compile_pipeline(
                    definition, registry, require_pinned_versions=True, model_ids=model_ids
                )
            except EngineError as exc:
                raise ConfigurationError(
                    f"Pipeline file {path.name} is invalid: {exc.message}",
                    details={"file": path.name, **exc.details},
                ) from exc
            entries[definition.id] = CatalogEntry(definition, compiled)
        logger.info("pipelines loaded", extra={"count": len(entries), "directory": str(directory)})
        return cls(entries)

    def get(self, pipeline_id: str) -> CatalogEntry:
        entry = self._entries.get(pipeline_id)
        if entry is None:
            raise NotFoundError(
                f"Pipeline '{pipeline_id}' does not exist.", details={"pipeline_id": pipeline_id}
            )
        return entry

    def __iter__(self) -> Iterator[CatalogEntry]:
        return iter([self._entries[key] for key in sorted(self._entries)])

    def __len__(self) -> int:
        return len(self._entries)


def _read_definition(path: Path) -> PipelineDefinition:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return PipelineDefinition.model_validate(raw)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"Cannot read pipeline file {path.name}: {exc}") from exc
    except ValidationError as exc:
        raise ConfigurationError(
            f"Pipeline file {path.name} does not match the schema.",
            details={"file": path.name, "errors": exc.errors(include_input=False)},
        ) from exc
