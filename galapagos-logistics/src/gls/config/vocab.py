"""Vocabularios controlados del registro.

No son parámetros del modelo (no tienen valor numérico ni fuente): definen qué
etiquetas son válidas. Los valores numéricos viven en input_registry.csv.
"""

MODULES = frozenset(
    {"demand", "network", "operations", "costs", "finance", "impacts", "checks"}
)

# Prefijo de id esperado por módulo. `gov.` (gobierno de percentiles) se admite
# en finance y operations.
ID_PREFIXES = {
    "demand": ("dem.",),
    "network": ("net.",),
    "operations": ("ops.", "gov."),
    "costs": ("cost.",),
    "finance": ("fin.", "gov."),
    "impacts": ("imp.",),
    "checks": ("chk.",),
}

STATUSES = frozenset({"verificado", "estimado", "supuesto"})

DISTRIBUTIONS = frozenset({"fixed", "triangular", "normal", "lognormal", "empirical"})
# Distribuciones que necesitan rango (low/high) para poder muestrearse.
DISTRIBUTIONS_NEED_RANGE = frozenset({"triangular", "normal", "lognormal"})

UNITS = frozenset(
    {
        "persons",
        "visitors/year",
        "nights/year",
        "t/year",
        "t/month",
        "m3/year",
        "t/m3",
        "fraction",
        "days",
        "hours",
        "events/year",
        "percentile",
        "nm",
        "m",
        "knots",
        "USD",
        "USD/t",
        "USD/year",
        "1/year",
        "ratio",
    }
)

ISLANDS = frozenset({"all", "guayaquil", "santa_cruz", "san_cristobal", "isabela", "floreana"})

# Marcador de reparto: ids con `.share.` forman grupos que deben sumar 1.
SHARE_TOKEN = ".share."
