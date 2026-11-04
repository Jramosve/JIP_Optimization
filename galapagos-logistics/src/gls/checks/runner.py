"""Ejecuta todos los checks sobre un escenario."""
from __future__ import annotations

from gls.config.scenario import Scenario

from . import model_checks, registry_checks, scenario_checks
from .base import CheckResult, Status


def run_all(sc: Scenario, products: dict | None = None) -> list[CheckResult]:
    base = sc.base_registry()
    results = registry_checks.run(base)
    try:
        resolved = sc.resolved_registry()
    except KeyError as e:
        return results + [CheckResult("escenario.overrides", Status.FAIL, str(e))]
    results += scenario_checks.run(sc, base, resolved)
    results += model_checks.run(resolved, products)
    return results


def has_failures(results: list[CheckResult]) -> bool:
    return any(r.failed for r in results)
