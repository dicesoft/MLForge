"""Pipeline configuration models for DAG-based multi-step workflows."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PipelineStep(BaseModel):
    """A single step in a pipeline DAG."""

    model_config = ConfigDict(extra="forbid")

    name: str
    command: str
    args: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    when: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    timeout: int | None = None
    shell: bool = False

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Step name must not be empty.")
        return v

    @field_validator("command")
    @classmethod
    def validate_command(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Step command must not be empty.")
        return v

    @field_validator("timeout")
    @classmethod
    def validate_timeout(cls, v: int | None) -> int | None:
        if v is not None and v <= 0:
            raise ValueError(f"Step timeout must be positive, got {v}.")
        return v


class PipelineConfig(BaseModel):
    """Root configuration for a multi-step pipeline."""

    model_config = ConfigDict(extra="forbid")

    name: str = "pipeline"
    steps: list[PipelineStep] = Field(default_factory=list)
    variables: dict[str, str] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Pipeline name must not be empty.")
        return v

    @field_validator("steps")
    @classmethod
    def validate_steps_unique_names(cls, v: list[PipelineStep]) -> list[PipelineStep]:
        names = [s.name for s in v]
        dupes = [n for n in names if names.count(n) > 1]
        if dupes:
            raise ValueError(f"Duplicate step names: {', '.join(sorted(set(dupes)))}")
        return v
