"""Eval case definitions, loaded from YAML."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class Expect(BaseModel):
    model_config = ConfigDict(extra="forbid")

    facts: list[str] = Field(default_factory=list, description="Each must appear in the answer.")
    sources_any: list[str] = Field(
        default_factory=list, description="Some cited URL must contain one of these."
    )
    abstain: bool = Field(
        default=False, description="The right answer is 'I could not find it' (low confidence)."
    )


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    expect: Expect
    max_steps: int = 12
    tags: list[str] = Field(default_factory=list)


def load_cases(path: Path) -> list[Case]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cases = [Case.model_validate(item) for item in raw["cases"]]
    ids = [c.id for c in cases]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate case ids: {sorted(duplicates)}")
    return cases
