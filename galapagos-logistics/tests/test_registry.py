import re
from pathlib import Path

import pytest

from gls.checks import Status, registry_checks
from gls.config import load_registry

from .conftest import edit_registry

SRC = Path(__file__).resolve().parents[1] / "src"


def by_name(results):
    return {r.check: r for r in results}


def test_base_registry_passes_all_checks():
    res = registry_checks.run(load_registry())
    assert not [r for r in res if r.status is Status.FAIL], [r for r in res if r.failed]


def test_datos_de_partida_loaded():
    reg = load_registry()
    assert reg.get("dem.pop.res.total") == 30000
    assert reg.get("dem.visitors.total.2025") == 290404
    islands = ["santa_cruz", "san_cristobal", "isabela", "floreana"]
    assert sum(reg.get(f"dem.cargo.in.2025.{i}") for i in islands) == 87044
    # Ningún dato de partida se marca como verificado sin contraste con fuente primaria.
    assert all(p.status != "verificado" for p in reg.select("dem."))


def test_missing_source_fails(registry_copy):
    edit_registry(registry_copy, "dem.visitors.total.2025", source="")
    r = by_name(registry_checks.run(load_registry(registry_copy)))["registro.fuente_y_estado"]
    assert r.status is Status.FAIL and any("sin source" in i for i in r.items)


def test_missing_status_fails(registry_copy):
    edit_registry(registry_copy, "dem.pop.res.total", status="")
    r = by_name(registry_checks.run(load_registry(registry_copy)))["registro.fuente_y_estado"]
    assert r.status is Status.FAIL


def test_invalid_status_fails(registry_copy):
    edit_registry(registry_copy, "dem.pop.res.total", status="probable")
    assert by_name(registry_checks.run(load_registry(registry_copy)))["registro.fuente_y_estado"].failed


def test_shares_must_sum_to_one(registry_copy):
    edit_registry(registry_copy, "dem.pop.res.share.isabela", base="0.15")
    assert by_name(registry_checks.run(load_registry(registry_copy)))["4.repartos_suman_1"].failed


def test_total_vs_islands(registry_copy):
    edit_registry(registry_copy, "dem.cargo.in.2025.total", base="77000")
    assert by_name(registry_checks.run(load_registry(registry_copy)))["registro.total_vs_islas"].failed


def test_range_order(registry_copy):
    edit_registry(registry_copy, "dem.pop.res.floreana", base="200")
    assert by_name(registry_checks.run(load_registry(registry_copy)))["registro.valores_y_rangos"].failed


def test_triangular_needs_range(registry_copy):
    edit_registry(registry_copy, "ops.res.disruption.rate", distribution="triangular")
    assert by_name(registry_checks.run(load_registry(registry_copy)))["registro.valores_y_rangos"].failed


def test_unknown_unit_fails(registry_copy):
    edit_registry(registry_copy, "dem.pop.res.total", unit="people")
    assert by_name(registry_checks.run(load_registry(registry_copy)))["registro.unidades"].failed


def test_module_prefix_mismatch_fails(registry_copy):
    edit_registry(registry_copy, "dem.pop.res.total", module="finance")
    assert by_name(registry_checks.run(load_registry(registry_copy)))["registro.vocabulario"].failed


def test_estimate_without_method_warns(registry_copy):
    edit_registry(registry_copy, "dem.pop.res.total", method="")
    assert by_name(registry_checks.run(load_registry(registry_copy)))["registro.metodo_estimados"].status is Status.WARN


def test_missing_tolerance_fails_cleanly(registry_copy):
    edit_registry(registry_copy, "chk.tol.shares", id="chk.tol.renamed")
    res = registry_checks.run(load_registry(registry_copy))
    assert any(r.failed and "chk.tol.shares" in r.message for r in res)


def test_param_ids_used_in_src_exist_in_registry():
    """Todo id de parámetro citado en src/ existe en el registro (o es opcional y se trata como SKIP)."""
    reg = load_registry()
    optional = {"fin.dscr.covenant"}
    pattern = re.compile(r"""["']((?:dem|net|ops|cost|fin|imp|chk|gov)\.[a-z0-9_.]+)["']""")
    used = {m for f in SRC.rglob("*.py") for m in pattern.findall(f.read_text(encoding="utf-8"))}
    used = {u for u in used if not u.endswith(".")}  # prefijos de vocabulario
    missing = sorted(u for u in used - optional if u not in reg)
    assert not missing, missing
