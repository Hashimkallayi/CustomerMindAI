"""Shared Pydantic schema configuration and constrained field types."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints


class APIModel(BaseModel):
    """Base schema with strict extra-field handling and ORM serialization."""

    model_config = ConfigDict(
        from_attributes=True,
        str_strip_whitespace=True,
        extra="forbid",
    )


RequiredText = Annotated[str, StringConstraints(min_length=1)]
