import numpy as np

from gls.checks import Status, model_checks
from gls.config import load_registry

REG = load_registry()


def test_all_skip_without_products():
    assert all(r.status is Status.SKIP for r in model_checks.run(REG))


def test_calibration():
    assert model_checks.check_calibration(REG, 87044).status is Status.PASS
    assert model_checks.check_calibration(REG, 77000).failed  # cifra OIM 2021: -11%


def test_mass_balance():
    inflow = np.array([100.0, 50.0])
    ok = model_checks.check_mass_balance(REG, inflow, [70, 30], [25, 18], [5, 2])
    bad = model_checks.check_mass_balance(REG, inflow, [70, 30], [10, 18], [5, 2])
    assert ok.status is Status.PASS and bad.failed


def test_capacity_warns():
    assert model_checks.check_capacity([10, 10], [9, 11]).status is Status.WARN
    assert model_checks.check_capacity([10, 10], [9, 10]).status is Status.PASS


def test_sources_uses_and_dscr():
    assert model_checks.check_sources_uses(REG, [60, 40], [100]).status is Status.PASS
    assert model_checks.check_sources_uses(REG, [60, 30], [100]).failed
    # Sin covenant en el registro, el DSCR se salta en lugar de inventar un umbral.
    assert model_checks.check_dscr(REG, [1.4, 1.2]).status is Status.SKIP
