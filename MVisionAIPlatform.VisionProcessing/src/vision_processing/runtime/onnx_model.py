"""A loaded ONNX Runtime session plus its spec."""

import hashlib
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from vision_processing.errors import ConfigurationError, ModelError
from vision_processing.runtime.model_spec import ModelSpec

logger = logging.getLogger(__name__)


class OnnxModel:
    """Thread-safe for inference: ONNX Runtime allows concurrent ``run`` calls.

    Problems with the file or its spec are server configuration errors (500, not worth
    retrying); only failures while running inference are ModelError (503).
    """

    def __init__(self, spec: ModelSpec, file: Path, providers: Sequence[str]) -> None:
        self.spec = spec
        if not file.is_file():
            raise ConfigurationError(
                f"Model file for {spec.key} is missing.", details={"model": spec.key}
            )
        if spec.sha256 is not None and _sha256(file) != spec.sha256:
            raise ConfigurationError(
                f"Model file for {spec.key} does not match its sha256.",
                details={"model": spec.key},
            )

        available = ort.get_available_providers()
        chosen = [p for p in providers if p in available] or ["CPUExecutionProvider"]
        try:
            self.session = ort.InferenceSession(str(file), providers=chosen)
        except Exception as exc:  # ORT raises several unrelated exception types
            raise ConfigurationError(
                f"ONNX Runtime cannot load {spec.key}.", details={"model": spec.key}
            ) from exc

        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        expected = [1, 3, spec.input.height, spec.input.width]
        # Dynamic dimensions appear as strings or None and accept any size.
        if (
            any(
                isinstance(actual, int) and actual != wanted
                for actual, wanted in zip(model_input.shape, expected, strict=False)
            )
            or len(model_input.shape) != 4
        ):
            raise ConfigurationError(
                f"Model {spec.key} expects input {model_input.shape}, spec says {expected}.",
                details={"model": spec.key},
            )
        if model_input.type != "tensor(float)":
            raise ConfigurationError(
                f"Model {spec.key} takes {model_input.type}; only float32 input is supported.",
                details={"model": spec.key},
            )
        self.output_names = [output.name for output in self.session.get_outputs()]
        self.providers = self.session.get_providers()
        logger.info(
            "model loaded",
            extra={"model": spec.key, "providers": self.providers, "file": file.name},
        )

    def run(self, tensor: NDArray[np.float32]) -> dict[str, NDArray[np.float32]]:
        """Outputs by name, in the model's output order."""
        try:
            outputs = self.session.run(None, {self.input_name: tensor})
        except Exception as exc:
            raise ModelError(
                f"Inference failed for {self.spec.key}.", details={"model": self.spec.key}
            ) from exc
        return {
            name: np.asarray(output, dtype=np.float32)
            for name, output in zip(self.output_names, outputs, strict=True)
        }


def _sha256(file: Path) -> str:
    digest = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
