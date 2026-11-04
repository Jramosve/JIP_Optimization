# Especificación del modelo logístico — v0.1 (04/11/2026)

## 1. Principios de arquitectura
1. **Un solo registro de inputs** (`data/inputs/input_registry.csv`). Es la única fuente de parámetros para el código y para el dashboard.
2. **Módulos con contratos de datos explícitos.** Cada módulo consume y produce objetos tipados (pydantic o dataclasses), así que se puede probar por separado.
3. **El escenario es un objeto.** Un escenario = registro base + overrides del usuario + configuración de red + gobierno de percentiles. Se guarda en YAML para que sea reproducible.
4. **Monte Carlo de extremo a extremo.** Cada simulación propaga la incertidumbre de la demanda a la operación, los costes y el financiero. No se calcula sobre medias.
5. **Checks automáticos** en cada ejecución: balance de masas, unidades, rangos y coherencia entre módulos.

## 2. Estructura del repositorio
```
galapagos-logistics/
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── data/
│   ├── inputs/input_registry.csv     # todos los parámetros
│   ├── inputs/vessel_catalog.csv     # buques tipo
│   ├── inputs/islands.csv            # nodos, distancias, restricciones náuticas
│   ├── scenarios/*.yaml              # escenarios guardados
│   └── raw/                          # NO versionado (.gitignore)
├── src/gls/
│   ├── config/      # carga y validación del registro y los escenarios
│   ├── demand/      # población equivalente, tipologías, estacionalidad, Monte Carlo, retornos
│   ├── network/     # configuraciones A–D, rutas, asignación de buques, conversión de unidades
│   ├── operations/  # SimPy: buque, muelle, gabarras, patio, inspección; KPI; resiliencia
│   ├── costs/       # CapEx/OpEx por activo y actor, fases y disparadores
│   ├── finance/     # lente sistema, lente APP, comparador público-privado
│   ├── impacts/     # bioseguridad, emisiones, asequibilidad
│   ├── evaluation/  # comparación de alternativas, multicriterio, inputs para la Matriz de Riesgos
│   ├── optimization/# búsqueda de flota y frecuencia por configuración
│   └── checks/      # validaciones
├── app/             # Streamlit (una página por pestaña)
├── tests/
└── notebooks/       # calibración y exploración
```

## 3. Pestañas del dashboard

| # | Pestaña | El usuario decide | El usuario ve |
|---|---|---|---|
| 0 | **Escenario** | Horizonte, nº de simulaciones, régimen de política, percentiles por uso, semilla | Resumen del escenario y semáforo de supuestos |
| 1 | **Demanda** | Población, pernoctaciones, consumo por habitante equivalente y categoría, crecimiento, indicadores de construcción, eventos | Abanico mensual por categoría e isla (t, m³); entradas frente a salidas; contribución por driver |
| 2 | **Red y flota** | Configuración A–D, unidad de carga, buque(s) del catálogo, nº de buques, frecuencia, escalas | Rotación, capacidad ofrecida frente a demanda por percentil, factor de ocupación, unidades por salida |
| 3 | **Operación y terminal** | Muelle o gabarras por isla, medios de manipulación, rendimientos, capacidad de inspección ABG, días de autonomía | Tiempo de extremo a extremo (P50/P90) por etapa; ocupación de muelle y patio; permanencia; área de patio y longitud de muelle requeridas; indicador de resiliencia |
| 4 | **Costes** | CapEx unitarios, fases y disparadores, OpEx, imputación por actor | CapEx/OpEx por año, activo y actor; coste por t entregada por isla |
| 5 | **Financiero** | Perímetro APP, estructura tarifaria, apalancamiento, plazo, tasas, pagos públicos | Lente sistema (coste generalizado, VAN); lente APP (tarifa necesaria, TIR, DSCR/LLCR, brecha); comparador público-privado; casos P50 y de financiadores |
| 6 | **Impactos** | Coeficientes de emisión, indicador de bioseguridad acordado con la ABG | Puntos de entrada, carga de inspección, emisiones por t, impacto en la cesta por isla |
| 7 | **Comparación y decisión** | Pesos del multicriterio (editables en vivo para el taller) | Alternativas en paralelo, ranking, robustez del ranking ante cambios de pesos, inputs para la Matriz de Riesgos |
| 8 | **Registro de inputs** | Edición de valores y rangos | Tabla filtrable por estado (verde = verificado, ámbar = estimado, rojo = supuesto); peticiones pendientes |

## 4. Esquema del registro de inputs
| Campo | Descripción |
|---|---|
| `id` | Clave única, p. ej. `dem.pop.res.santa_cruz` |
| `module` | demand / network / operations / costs / finance / impacts |
| `name`, `description` | Nombre legible y definición |
| `unit` | Unidad explícita |
| `island`, `category` | Dimensiones (o `all`) |
| `base`, `low`, `high` | Valor central y rango |
| `distribution` | fixed / triangular / normal / lognormal / empirical |
| `source`, `year` | Fuente y año |
| `status` | verificado / estimado / supuesto |
| `method` | Método, si es estimado |
| `pending_request` | Entidad a la que se ha pedido el dato |
| `updated`, `notes` | Control de cambios |

**Regla:** un parámetro sin `source` o sin `status` hace fallar los checks.

## 5. Contratos de datos entre módulos
- **demand → `DemandCube`.** Dimensiones [sim, mes, isla, categoría, sentido entrada/salida]; valores en t y m³.
- **network → `ServicePlan`.** Por configuración: tramos, escalas, buque asignado, frecuencia, unidad de carga, factores de conversión t/m³ → unidades.
- **operations → `OpsResults`.** Por simulación: distribución del tiempo de extremo a extremo por etapa, ocupaciones, picos de patio, capacidad requerida al percentil de diseño, ocupación de buques, P(rotura).
- **costs → `CostFrame`.** [año, activo, actor, tipo CapEx/OpEx], con fases activadas por disparadores sobre `OpsResults`.
- **finance → `FinResults`.** Lente sistema y lente APP por caso (P50, financiadores).
- **evaluation** consume todo lo anterior junto con `impacts`.

## 6. Checks mínimos
1. Balance de masas por isla (entradas − consumo − salidas ≈ variación de stock).
2. Capacidad ofrecida ≥ demanda al percentil de diseño, o alerta.
3. Unidades coherentes entre módulos.
4. Suma de repartos por categoría e isla = 1.
5. Fuentes de financiación = usos; DSCR mínimo frente a covenant.
6. Calibración del año base: el modelo reproduce las ~87.000 t de 2025 dentro de una tolerancia.

## 7. Hoja de ruta (semana 1: esqueleto completo de extremo a extremo)
1. Repositorio, registro de inputs, carga de escenarios y checks.
2. Demanda (nivel definitivo de estructura, con datos provisionales).
3. Red y catálogo de buques (4 configuraciones, 2–3 buques tipo).
4. Operación en SimPy (versión simplificada) con el indicador de resiliencia.
5. Costes y financiero con las dos lentes.
6. Integración en Streamlit y revisión adversaria (skill infra-stress-test).

Luego: calibración con datos primarios, optimización, multicriterio para el taller e impactos.

## 8. Decisiones abiertas que afectan al código
- Perímetro APP y relación concesionario–OPG (ingresos por tarifa o canon).
- Perímetro de combustibles y GLP.
- Horizonte del modelo (debe cubrir el plazo de la concesión; pendiente).
- Catálogo de buques tipo y restricciones de calado por isla.
