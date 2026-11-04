import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import csv
import shutil
from pathlib import Path

import pytest

from gls.config.paths import REGISTRY_PATH, SCENARIOS_DIR


@pytest.fixture
def registry_copy(tmp_path) -> Path:
    dst = tmp_path / "input_registry.csv"
    shutil.copy(REGISTRY_PATH, dst)
    return dst


def edit_registry(path: Path, pid: str, **changes) -> None:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    for r in rows:
        if r["id"] == pid:
            r.update({k: str(v) for k, v in changes.items()})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def base_scenario_path() -> Path:
    return SCENARIOS_DIR / "base.yaml"
