"""Rutas del proyecto."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
INPUTS_DIR = DATA_DIR / "inputs"
SCENARIOS_DIR = DATA_DIR / "scenarios"
REGISTRY_PATH = INPUTS_DIR / "input_registry.csv"
