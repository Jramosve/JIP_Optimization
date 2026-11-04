"""Resultado de check común a todos los módulos."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Status(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    SKIP = "SKIP"  # el módulo que produce los datos aún no existe o falta un input


@dataclass
class CheckResult:
    check: str
    status: Status
    message: str
    items: list[str] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return self.status is Status.FAIL


def ok(check, message="OK"):
    return CheckResult(check, Status.PASS, message)


def from_issues(check, issues, *, level=Status.FAIL, ok_message="OK", message=None):
    if not issues:
        return ok(check, ok_message)
    return CheckResult(check, level, message or f"{len(issues)} incidencia(s)", list(issues))
