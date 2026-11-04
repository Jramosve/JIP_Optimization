# Modelo logístico — APP Galápagos (ALG–D&O)

Modelo del sistema logístico de abastecimiento de Galápagos (Bloque 1, Prefactibilidad y CNI).
Contexto y reglas: [`CLAUDE.md`](CLAUDE.md). Especificación: [`docs/model_spec.md`](docs/model_spec.md).

> Proyecto independiente del modelo de JIP que vive en la raíz de este repositorio. No comparten código.

## Estado: paso 1 de la hoja de ruta
- Estructura del repositorio según la spec §2 (los módulos de cálculo están vacíos).
- Registro de inputs `data/inputs/input_registry.csv` con los datos de partida de la propuesta,
  el gobierno de percentiles, los parámetros de resiliencia y las tolerancias de los checks.
- Carga y validación del registro y de los escenarios (`src/gls/config`).
- Checks automáticos (`src/gls/checks`): integridad del registro, escenario y checks 1–6 de la spec
  (los que dependen de módulos aún no construidos dan SKIP).

## Uso
```bash
pip install -e ".[dev]"
python -m gls.checks base      # o: gls-check base ; sale con código 1 si hay algún FAIL
pytest
```

## Convenciones del registro
- `id` = `<prefijo>.<concepto>[.<isla|categoría>]`. Prefijos por módulo: `dem`, `net`, `ops`, `cost`, `fin`, `imp`, `chk`; `gov` para el gobierno de percentiles.
- Repartos: los ids con `.share.` forman un grupo que debe sumar 1 (check 4).
- Totales: `<prefijo>.total` se contrasta con la suma de `<prefijo>.<isla>` cuando están las cuatro islas.
- Sin rango conocido → `low`/`high` vacíos y `distribution = fixed`. No se inventan rangos.
- `status`: verificado (contrastado con fuente primaria) / estimado (con `method`) / supuesto.
- Los catálogos (`islands.csv`, `vessel_catalog.csv`, `fleet_authorized_2026.csv`) son tablas de dimensiones con fuente y estado; los parámetros numéricos (distancias, calados, costes) van al registro.
- `data/raw/` no se versiona (confidencialidad).
