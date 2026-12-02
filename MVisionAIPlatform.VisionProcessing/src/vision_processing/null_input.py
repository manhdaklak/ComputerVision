"""Lenient null handling for models that clients send to the engine over HTTP."""

from typing import Any

from pydantic import BaseModel, ValidationInfo, model_validator

# Pass as validation context to opt in; catalog YAML files are validated strictly.
NULL_MEANS_DEFAULT = {"null_means_default": True}


class NullMeansDefault(BaseModel):
    """With NULL_MEANS_DEFAULT as context, JSON null for an optional field means "not given".

    Generated clients (NSwag's C# client among them) serialise every unset property as
    null. Required and unknown fields keep null, so they are still rejected. The context
    also reaches nested models, e.g. an inline PipelineDefinition.
    """

    @model_validator(mode="before")
    @classmethod
    def _drop_optional_nulls(cls, data: Any, info: ValidationInfo) -> Any:
        if not isinstance(data, dict) or not (info.context or {}).get("null_means_default"):
            return data
        fields = cls.model_fields
        return {
            key: value
            for key, value in data.items()
            if value is not None or key not in fields or fields[key].is_required()
        }
