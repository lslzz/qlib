from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ProductionRoles(BaseModel):
    qlib: str = ""
    terminal: str = ""
    user: str = ""


class ProductionStatusResponse(BaseModel):
    roles: ProductionRoles = Field(default_factory=ProductionRoles)
    label: dict[str, Any] = Field(default_factory=dict)
    online: dict[str, Any] = Field(default_factory=dict)
    signal_exists: bool = False
    signal_meta: dict[str, Any] = Field(default_factory=dict)
    publication: dict[str, Any] = Field(default_factory=dict)
    learning: dict[str, Any] = Field(default_factory=dict)
    latest_eval: dict[str, Any] | None = None
    weekly_report: dict[str, Any] | None = None
    factor_gates: dict[str, Any] | None = None
    capabilities: dict[str, Any] = Field(default_factory=dict)
    operations: dict[str, Any] = Field(default_factory=dict)
    config_path: str = ""


class ProductionRunResponse(BaseModel):
    ok: bool = True
    result: dict[str, Any] = Field(default_factory=dict)
