import pytest
import yaml

from gls.checks import Status, has_failures, run_all
from gls.checks.__main__ import main
from gls.config import load_scenario


def write_sc(tmp_path, base_scenario_path, **changes):
    data = yaml.safe_load(base_scenario_path.read_text(encoding="utf-8"))
    for k, v in changes.items():
        data[k] = v
    p = tmp_path / "sc.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return load_scenario(p)


def result(results, name):
    return next(r for r in results if r.check == name)


def test_base_scenario_has_no_failures():
    res = run_all(load_scenario("base"))
    assert not has_failures(res)
    assert result(res, "escenario.decisiones_abiertas").status is Status.WARN


def test_cli_exit_code_zero_on_base(capsys):
    assert main(["base"]) == 0
    assert "Semáforo del registro" in capsys.readouterr().out


def test_override_applies_without_mutating_base(tmp_path, base_scenario_path):
    sc = write_sc(tmp_path, base_scenario_path, overrides={"dem.pop.res.floreana": 140})
    assert sc.resolved_registry().get("dem.pop.res.floreana") == 140
    assert sc.base_registry().get("dem.pop.res.floreana") == 125


def test_override_unknown_param_fails(tmp_path, base_scenario_path):
    sc = write_sc(tmp_path, base_scenario_path, overrides={"dem.no.existe": 1})
    assert has_failures(run_all(sc))


def test_override_out_of_range_warns(tmp_path, base_scenario_path):
    sc = write_sc(tmp_path, base_scenario_path, overrides={"dem.pop.res.floreana": 300})
    assert result(run_all(sc), "escenario.overrides").status is Status.WARN


@pytest.mark.parametrize("pct", [{"base_case": 50, "lenders": 30, "capacity": 90},
                                 {"base_case": 50, "lenders": 10, "capacity": 95}])
def test_percentile_governance(tmp_path, base_scenario_path, pct):
    sc = write_sc(tmp_path, base_scenario_path, percentiles=pct)
    assert result(run_all(sc), "escenario.percentiles").failed


def test_invalid_network_config_fails(tmp_path, base_scenario_path):
    sc = write_sc(tmp_path, base_scenario_path, network={"configuration": "E"})
    assert result(run_all(sc), "escenario.decisiones_abiertas").failed
