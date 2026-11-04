"""Checks de coherencia del modelo (spec §6: checks 1, 2, 5 y 6).

Son funciones puras sobre los productos de cada módulo. Mientras el módulo
correspondiente no exista, el runner las ejecuta con `None` y devuelven SKIP.
Las tolerancias se leen del registro.
"""
from __future__ import annotations

import numpy as np

from gls.config.registry import Registry

from .base import CheckResult, Status, ok


def _skip(name, what):
    return CheckResult(name, Status.SKIP, f"Pendiente: {what}")


def check_mass_balance(reg: Registry, inflow=None, consumption=None, outflow=None, stock_delta=None) -> CheckResult:
    """Check 1: entradas − consumo − salidas ≈ Δstock, por isla (arrays alineados)."""
    name = "1.balance_de_masas"
    if inflow is None:
        return _skip(name, "módulo demand (DemandCube)")
    tol = reg.get("chk.tol.mass_balance")
    inflow, consumption, outflow, stock_delta = (np.asarray(x, float) for x in (inflow, consumption, outflow, stock_delta))
    resid = inflow - consumption - outflow - stock_delta
    rel = np.abs(resid) / np.where(inflow > 0, inflow, 1.0)
    worst = float(rel.max()) if rel.size else 0.0
    if worst > tol:
        return CheckResult(name, Status.FAIL, f"Residuo relativo máximo {worst:.2%} > {tol:.0%}",
                           [f"índice {tuple(int(j) for j in i)}: {rel[tuple(i)]:.2%}" for i in np.argwhere(rel > tol)[:20]])
    return ok(name, f"Residuo relativo máximo {worst:.2%}")


def check_capacity(offered=None, demand_at_design_pct=None) -> CheckResult:
    """Check 2: capacidad ofrecida ≥ demanda al percentil de diseño; si no, alerta."""
    name = "2.capacidad_vs_demanda"
    if offered is None:
        return _skip(name, "módulos network/operations (ServicePlan)")
    gap = np.asarray(offered, float) - np.asarray(demand_at_design_pct, float)
    n = int((gap < 0).sum())
    if n:
        return CheckResult(name, Status.WARN, f"{n} periodo(s)/tramo(s) con capacidad < demanda de diseño")
    return ok(name, "Capacidad ofrecida ≥ demanda de diseño en todos los periodos")


def check_sources_uses(reg: Registry, sources=None, uses=None) -> CheckResult:
    """Check 5a: fuentes = usos de financiación."""
    name = "5a.fuentes_igual_usos"
    if sources is None:
        return _skip(name, "módulo finance (FinResults)")
    tol = reg.get("chk.tol.sources_uses")
    s, u = float(np.sum(sources)), float(np.sum(uses))
    dev = abs(s - u) / max(abs(u), 1e-12)
    if dev > tol:
        return CheckResult(name, Status.FAIL, f"Fuentes {s:,.0f} ≠ usos {u:,.0f} ({dev:.3%})")
    return ok(name, f"Fuentes = usos ({s:,.0f})")


def check_dscr(reg: Registry, dscr=None) -> CheckResult:
    """Check 5b: DSCR mínimo frente al covenant `fin.dscr.covenant`."""
    name = "5b.dscr_vs_covenant"
    if dscr is None:
        return _skip(name, "módulo finance (FinResults)")
    if "fin.dscr.covenant" not in reg:
        return _skip(name, "parámetro fin.dscr.covenant en el registro")
    cov = reg.get("fin.dscr.covenant")
    m = float(np.min(dscr))
    if m < cov:
        return CheckResult(name, Status.FAIL, f"DSCR mínimo {m:.2f} < covenant {cov:.2f}")
    return ok(name, f"DSCR mínimo {m:.2f} ≥ {cov:.2f}")


def check_calibration(reg: Registry, modeled_total_2025=None) -> CheckResult:
    """Check 6: el modelo reproduce la carga de entrada de 2025 dentro de la tolerancia."""
    name = "6.calibracion_ano_base"
    if modeled_total_2025 is None:
        return _skip(name, "módulo demand (carga modelizada 2025)")
    target = reg.get("dem.cargo.in.2025.total")
    tol = reg.get("chk.tol.calibration")
    dev = abs(float(modeled_total_2025) - target) / target
    status = Status.PASS if dev <= tol else Status.FAIL
    return CheckResult(name, status, f"Modelo {float(modeled_total_2025):,.0f} t vs objetivo {target:,.0f} t ({dev:.2%}, tol {tol:.0%})")


def run(reg: Registry, products: dict | None = None) -> list[CheckResult]:
    p = products or {}
    return [
        check_mass_balance(reg, **p.get("mass_balance", {})),
        check_capacity(**p.get("capacity", {})),
        check_sources_uses(reg, **p.get("sources_uses", {})),
        check_dscr(reg, **p.get("dscr", {})),
        check_calibration(reg, **p.get("calibration", {})),
    ]
