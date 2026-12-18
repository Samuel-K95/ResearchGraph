"""Pydantic schemas for the API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class RunCreate(BaseModel):
    question: str = Field(min_length=1)
    planner: Literal["rule", "ollama"] = "rule"


class RunOut(BaseModel):
    id: str
    question: str
    planner: str
    status: str
    report: dict[str, Any] | None = None
    unresolved: list[Any] | None = None
    steps: int = 0
    created_at: datetime | None = None
    finished_at: datetime | None = None

    model_config = {"from_attributes": True}


class HealthOut(BaseModel):
    api: str
    database: str
    postgres: str
    ollama: dict[str, Any]
