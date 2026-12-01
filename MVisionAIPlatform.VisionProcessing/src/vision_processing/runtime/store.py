"""Model specs loaded at startup; sessions created lazily on first use."""

import logging
import threading
from collections.abc import Sequence
from pathlib import Path

import yaml
from pydantic import ValidationError

from vision_processing.errors import ConfigurationError, EngineError, InputValidationError
from vision_processing.runtime.model_spec import ModelSpec
from vision_processing.runtime.onnx_model import OnnxModel

logger = logging.getLogger(__name__)


class ModelStore:
    def __init__(self, specs: dict[str, tuple[ModelSpec, Path]], providers: Sequence[str]) -> None:
        self._specs = dict(specs)
        self._providers = tuple(providers)
        self._models: dict[str, OnnxModel] = {}
        # A broken model stays broken until restart; re-hashing it per request would only
        # add load.
        self._failures: dict[str, EngineError] = {}
        self._locks = {model_id: threading.Lock() for model_id in self._specs}

    @classmethod
    def load(cls, directory: Path, providers: Sequence[str]) -> "ModelStore":
        """Read every model spec; a missing directory means no models are configured."""
        specs: dict[str, tuple[ModelSpec, Path]] = {}
        if not directory.is_dir():
            logger.info("no models directory", extra={"directory": str(directory)})
            return cls(specs, providers)
        for path in sorted([*directory.glob("*.yaml"), *directory.glob("*.yml")]):
            spec = _read_spec(path)
            if spec.id in specs:
                raise ConfigurationError(f"Model id '{spec.id}' is defined twice ({path.name}).")
            specs[spec.id] = (spec, (path.parent / spec.path).resolve())
        logger.info("model specs loaded", extra={"count": len(specs)})
        return cls(specs, providers)

    @property
    def model_ids(self) -> frozenset[str]:
        return frozenset(self._specs)

    def spec(self, model_id: str) -> ModelSpec:
        return self._entry(model_id)[0]

    def get(self, model_id: str) -> OnnxModel:
        """Return the session, creating it on first use (ModelError if that fails)."""
        model = self._models.get(model_id)
        if model is not None:
            return model
        spec, file = self._entry(model_id)
        with self._locks[model_id]:  # one load per model; other models load in parallel
            model = self._models.get(model_id)
            if model is not None:
                return model
            failure = self._failures.get(model_id)
            if failure is not None:
                raise failure
            try:
                model = OnnxModel(spec, file, self._providers)
            except EngineError as exc:
                self._failures[model_id] = exc
                raise
            self._models[model_id] = model
        return model

    def _entry(self, model_id: str) -> tuple[ModelSpec, Path]:
        entry = self._specs.get(model_id)
        if entry is None:
            raise InputValidationError(
                f"Unknown model '{model_id}'.",
                details={"model_id": model_id, "available": sorted(self._specs)},
            )
        return entry


def _read_spec(path: Path) -> ModelSpec:
    try:
        return ModelSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"Cannot read model spec {path.name}: {exc}") from exc
    except ValidationError as exc:
        raise ConfigurationError(
            f"Model spec {path.name} does not match the schema.",
            details={"file": path.name, "errors": exc.errors(include_input=False)},
        ) from exc
