"""CLI: `python -m gls.checks [escenario]` (por defecto `base`). Sale con código 1 si hay FAIL."""
from __future__ import annotations

import sys

from gls.config.scenario import load_scenario

from .runner import has_failures, run_all


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    sc = load_scenario(argv[0] if argv else "base")
    results = run_all(sc)
    reg = sc.base_registry()

    print(f"Escenario: {sc.name}  |  registro: {reg.path}")
    print(f"Semáforo del registro ({len(reg)} parámetros): {reg.status_summary()}\n")
    w = max(len(r.check) for r in results)
    for r in results:
        print(f"[{r.status.value:4}] {r.check:<{w}}  {r.message}")
        for it in r.items:
            print(f"{'':{w + 9}}- {it}")
    counts = {s: sum(r.status.value == s for r in results) for s in ("PASS", "WARN", "FAIL", "SKIP")}
    print(f"\nResumen: {counts}")
    return 1 if has_failures(results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
