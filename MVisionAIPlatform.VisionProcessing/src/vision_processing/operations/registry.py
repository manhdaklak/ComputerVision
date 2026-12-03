"""Lookup of operations by name and version.

The registry is built explicitly by ``default_registry()`` and owned by whoever needs it
(the API app state, a benchmark run); there is no import-time global registration.
"""

from collections.abc import Iterable, Iterator

from vision_processing.errors import ConfigurationError, InputValidationError
from vision_processing.operations.base import OperationSpec


class OperationRegistry:
    def __init__(self, specs: Iterable[OperationSpec] = ()) -> None:
        self._specs: dict[str, dict[int, OperationSpec]] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: OperationSpec) -> None:
        versions = self._specs.setdefault(spec.name, {})
        if spec.version in versions:
            raise ConfigurationError(f"Operation {spec.key} is registered twice.")
        versions[spec.version] = spec

    def get(self, name: str, version: int | None = None) -> OperationSpec:
        """Return the requested version, or the latest one when ``version`` is None."""
        versions = self._specs.get(name)
        if not versions:
            raise InputValidationError(f"Unknown operation '{name}'.", details={"operation": name})
        if version is None:
            return versions[max(versions)]
        if version not in versions:
            raise InputValidationError(
                f"Operation '{name}' has no version {version}.",
                details={"operation": name, "available_versions": sorted(versions)},
            )
        return versions[version]

    def __iter__(self) -> Iterator[OperationSpec]:
        for name in sorted(self._specs):
            versions = self._specs[name]
            for version in sorted(versions):
                yield versions[version]

    def __len__(self) -> int:
        return sum(len(versions) for versions in self._specs.values())


def default_registry() -> OperationRegistry:
    # Imported here so the registry module does not depend on every operation module.
    from vision_processing.operations import (
        counting,
        defects,
        detection,
        pockets,
        preprocess,
        quality,
        segment,
        transform,
        tray,
    )

    return OperationRegistry(
        [
            *transform.OPERATIONS,
            *preprocess.OPERATIONS,
            *segment.OPERATIONS,
            *counting.OPERATIONS,
            *detection.OPERATIONS,
            *defects.OPERATIONS,
            *quality.OPERATIONS,
            *tray.OPERATIONS,
            *pockets.OPERATIONS,
        ]
    )
