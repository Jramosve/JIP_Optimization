"""Checks del escenario: overrides, gobierno de percentiles y decisiones abiertas."""
from __future__ import annotations

from gls.config.registry import Registry
from gls.config.scenario import PERCENTILE_PARAMS, Scenario

from .base import CheckResult, Status, from_issues

NETWORK_CONFIGS = ("A", "B", "C", "D")


def check_overrides(sc: Scenario, base: Registry) -> CheckResult:
    issues, warns = [], []
    for pid, v in sc.overrides.items():
        if pid not in base:
            issues.append(f"{pid}: no existe en el registro")
            continue
        p = base.param(pid)
        if p.low is not None and p.high is not None and not (p.low <= v <= p.high):
            warns.append(f"{pid}: override {v} fuera del rango [{p.low}; {p.high}]")
    if issues:
        return CheckResult("escenario.overrides", Status.FAIL, "Overrides no válidos", issues + warns)
    return from_issues("escenario.overrides", warns, level=Status.WARN,
                       ok_message=f"{len(sc.overrides)} override(s) válidos")


def check_percentiles(sc: Scenario, reg: Registry) -> CheckResult:
    issues = []
    for field, pid in PERCENTILE_PARAMS.items():
        v = getattr(sc.percentiles, field)
        p = reg.param(pid)
        if not (p.low <= v <= p.high):
            issues.append(f"{field} = P{v:g} fuera del rango gobernado P{p.low:g}–P{p.high:g} ({pid})")
    pc = sc.percentiles
    if not (pc.lenders < pc.base_case < pc.capacity):
        issues.append("Debe cumplirse P_financiadores < P_base < P_capacidad")
    return from_issues("escenario.percentiles", issues)


def check_open_decisions(sc: Scenario) -> CheckResult:
    warns = []
    if sc.horizon.end_year is None:
        warns.append("horizon.end_year pendiente: debe cubrir el plazo de la concesión (spec §8)")
    elif sc.horizon.end_year <= sc.horizon.base_year:
        return CheckResult("escenario.decisiones_abiertas", Status.FAIL, "end_year ≤ base_year")
    cfg = sc.network.configuration
    if cfg is None:
        warns.append("network.configuration sin elegir (A–D)")
    elif cfg not in NETWORK_CONFIGS:
        return CheckResult("escenario.decisiones_abiertas", Status.FAIL, f"Configuración de red '{cfg}' no válida")
    return from_issues("escenario.decisiones_abiertas", warns, level=Status.WARN,
                       message=f"{len(warns)} decisión(es) abierta(s)")


def run(sc: Scenario, base: Registry, resolved: Registry) -> list[CheckResult]:
    return [check_overrides(sc, base), check_percentiles(sc, resolved), check_open_decisions(sc)]
