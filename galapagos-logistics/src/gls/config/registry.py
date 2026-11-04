"""Carga del registro de inputs (única fuente de parámetros).

La carga es tolerante: lee todas las filas aunque tengan defectos para que los
checks puedan informar de todos a la vez. Los errores se detectan en
`gls.checks.registry_checks`, no aquí.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel, field_validator

from .paths import REGISTRY_PATH
from .vocab import SHARE_TOKEN

COLUMNS = (
    "id", "module", "name", "description", "unit", "island", "category",
    "base", "low", "high", "distribution", "source", "year", "status",
    "method", "pending_request", "updated", "notes",
)


def _to_float(v):
    if v is None or (isinstance(v, str) and v.strip() == ""):
        return None
    return float(v)


class Param(BaseModel):
    id: str
    module: str = ""
    name: str = ""
    description: str = ""
    unit: str = ""
    island: str = ""
    category: str = ""
    base: float | None = None
    low: float | None = None
    high: float | None = None
    distribution: str = ""
    source: str = ""
    year: int | None = None
    status: str = ""
    method: str = ""
    pending_request: str = ""
    updated: str = ""
    notes: str = ""

    @field_validator("base", "low", "high", mode="before")
    @classmethod
    def _num(cls, v):
        return _to_float(v)

    @field_validator("year", mode="before")
    @classmethod
    def _year(cls, v):
        f = _to_float(v)
        return None if f is None else int(f)

    @field_validator("*", mode="before")
    @classmethod
    def _strip(cls, v):
        return v.strip() if isinstance(v, str) else v

    @property
    def share_group(self) -> str | None:
        if SHARE_TOKEN not in self.id:
            return None
        return self.id.rsplit(".", 1)[0]


class Registry:
    def __init__(self, params: Iterable[Param], path: Path | None = None, columns=COLUMNS):
        self.params: list[Param] = list(params)
        self.path = path
        self.columns = tuple(columns)
        self._by_id = {p.id: p for p in self.params}

    # --- acceso ---
    def __contains__(self, pid: str) -> bool:
        return pid in self._by_id

    def __len__(self) -> int:
        return len(self.params)

    def param(self, pid: str) -> Param:
        try:
            return self._by_id[pid]
        except KeyError:
            raise KeyError(f"Parámetro '{pid}' no está en el registro") from None

    def get(self, pid: str) -> float:
        """Valor base de un parámetro. Falla si no existe o no tiene base."""
        p = self.param(pid)
        if p.base is None:
            raise ValueError(f"Parámetro '{pid}' sin valor base")
        return p.base

    def select(self, prefix: str) -> list[Param]:
        return [p for p in self.params if p.id.startswith(prefix)]

    def duplicate_ids(self) -> list[str]:
        return [i for i, n in Counter(p.id for p in self.params).items() if n > 1]

    def with_overrides(self, overrides: dict[str, float]) -> "Registry":
        """Copia del registro con valores base sustituidos (no modifica el original)."""
        unknown = [k for k in overrides if k not in self]
        if unknown:
            raise KeyError(f"Overrides sobre parámetros inexistentes: {unknown}")
        new = [
            p.model_copy(update={"base": float(overrides[p.id])}) if p.id in overrides else p
            for p in self.params
        ]
        return Registry(new, self.path, self.columns)

    # --- semáforo ---
    def status_summary(self) -> dict[str, int]:
        c = Counter(p.status or "(vacío)" for p in self.params)
        return dict(sorted(c.items()))

    def pending_requests(self) -> list[tuple[str, str]]:
        return [(p.id, p.pending_request) for p in self.params if p.pending_request]


def load_registry(path: Path | str = REGISTRY_PATH) -> Registry:
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns = tuple(reader.fieldnames or ())
        params = [Param(**{k: (v or "") for k, v in row.items() if k in COLUMNS}) for row in reader]
    return Registry(params, path, columns)
