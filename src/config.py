"""Configuration loading for companies.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator


class CompanyConfig(BaseModel):
    name: str
    cik: str
    ticker: str
    fiscal_calendar: dict[str, Any]
    sec: dict[str, Any] = Field(default_factory=dict)
    investor_relations: dict[str, Any] = Field(default_factory=dict)

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("cik")
    @classmethod
    def normalize_cik(cls, value: str) -> str:
        return value.strip().zfill(10)


class ProjectConfig(BaseModel):
    project: dict[str, Any]
    sec: dict[str, Any]
    tsmc: dict[str, Any]
    companies: dict[str, CompanyConfig]


def load_project_config(path: str | Path) -> ProjectConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return ProjectConfig.model_validate(raw)

