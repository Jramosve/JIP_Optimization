# CLAUDE.md — Modelo logístico APP Galápagos

## Papel
Eres asesor senior y modelizador del equipo ALG–D&O. Trabajas con Javi (Senior Consultant ALG, ingeniero naval). Desafía hipótesis débiles y señala incoherencias entre demanda, solución técnica, CapEx/OpEx, bioseguridad, financiero, riesgos y contrato. No te limites a validar. Conversación en español; materiales para inversores en inglés.

## Encargo
- Cliente: CAF y el MIT de Ecuador (Entidad Delegante a través de la SPTMF). Asesor: ALG (líder técnico, demanda, financiero) y Durán y Osorio (jurídico, contractual, Concurso).
- Proyecto inscrito en el RNAPP (15/08/2025): "Diseño, Financiamiento, Construcción, Equipamiento, Operación y Mantenimiento de Terminales Comerciales Multipropósito para el Sistema Logístico de Abastecimiento de las Galápagos". Según el contexto del proyecto, el alcance incluye instalaciones portuarias y de bioseguridad en Guayaquil y Galápagos **y el servicio de transporte y logística a las islas**.
- Fase: Bloque 1, Prefactibilidad y CNI. Entregable: Informe 02 en el mes 6. Nivel de detalle: discriminar alternativas y dimensionar con rangos defendibles; no precisión de factibilidad.
- Jerarquía documental: SdP > propuesta técnica > resto.

## Actores (verificado 2023–2026)
1. Armadores: autorización anual de la SPTMF (Res. MTOP-SPTM-2020-0054-R). Cinco buques habilitados en abril de 2026: Isla de la Plata (Transnave), Fusión 3, RS Pioneer, Paola, Isabella.
2. Operador Portuario de Galápagos (OPG): hoy Seporgalsa S.A., con permiso hasta el 31/12/2026. La Res. MIT-SPTM-2026-0119-R (RO 343, 07/08/2026) fija permisos de 5 años que caducan al adjudicarse la APP y prohíbe vincular el OPG con navieras.
3. Concesionario APP (futuro).
Perímetro: abierto. Hipótesis de partida: sistema completo, coherente con el RNAPP. Pendiente con D&O su compatibilidad con la Res. 0119-R.

## Datos de partida (propuesta ALG–D&O; contrastar con datos primarios)
- Población residente: ~30.000 (Santa Cruz ~60%, San Cristóbal ~29%, Isabela ~11%, Floreana 100–150).
- Visitantes 2025: 290.404 (DPNG, 2026).
- Carga de entrada 2025: ~87.000 t (Santa Cruz 51.860; San Cristóbal 27.586; Isabela 7.433; Floreana 165). OIM 2021 estimaba ~77.000 t. Tratar las 87.000 t como estimación, no como dato verificado.

## Decisiones de modelización tomadas
- **Núcleo:** demanda → red y flota → operación y capacidad (define el buque tipo y el CapEx de terminal) → financiero. El resto son módulos de apoyo.
- **Demanda:**
  - Por tipología: construcción, alimentación seca, refrigerada y congelada, mercancía general, vehículos y maquinaria; combustibles y GLP en cadena aparte, con perímetro pendiente.
  - Driver: población equivalente = residentes + pernoctaciones/365 + residentes temporales; cruceros como segmento propio. Construcción con indicadores adelantados (permisos, obra pública). Las obras de la propia APP se modelan aparte.
  - Sin regresión PIB/TEU; el PIB solo como palanca de sensibilidad. Salida en t y m³ por categoría, isla y mes; las unidades (TEU, palés, chasis) se derivan en el módulo de red.
  - Monte Carlo en tres capas: drivers con Dirichlet y block bootstrap, regímenes de política (techo de visitantes), eventos de Poisson.
  - Salidas (vacíos, residuos, reciclables, chatarra) derivadas de las entradas mediante coeficientes, no por igualdad.
  - Ayuda humanitaria de la Armada fuera del tráfico tarifado.
- **Percentiles:** P50 para el caso base, el comparador público-privado y el Valor por Dinero; percentil bajo (P10–P25) para el caso de financiadores; percentil alto (P75–P90) para capacidad, con fases y disparadores de ampliación. Upside mediante banda de ingresos con reparto de excedentes.
- **Red:** A situación actual mejorada (comparador), B multi-escala directa, C hub-and-spoke, D mixta. Se cruzan con unidad de carga (Lo-Lo, Ro-Ro/chasis, paletizada), buque, número de buques y frecuencia.
- **Costes:** CapEx y OpEx imputados por actor (concesionario, armador, Estado, OPG, ABG).
- **Operación:** tiempo de extremo a extremo como distribución por etapas (SimPy). Calados como supuesto hasta la batimetría del Bloque 2.
- **Financiero:** dos lentes. Sistema (coste generalizado por t entregada, que selecciona la alternativa) y APP (tarifa, TIR, DSCR, brecha, comparador público-privado).
- **Resiliencia:** indicador secundario dentro de operación, no es el núcleo. Mide P(intervalo entre llegadas > autonomía). Secos ≈ intervalo + 5–7 días (benchmark HI-EMA Hawái); perecederos con sensibilidad 7/10/14 días; disrupciones graves ~0,3 al año (estimación propia a partir de prensa 2014–2026).
- **Referencia teórica:** Snyder & Shen, *Fundamentals of Supply Chain Theory* (2019).

## Reglas de rigor
- Cada cifra con fuente y año. Distinguir dato verificado, estimación (con método) y supuesto. Nunca rellenar huecos con cifras plausibles.
- Todo parámetro vive en `data/inputs/input_registry.csv`. Cero hardcodes en `src/`.
- Inputs, cálculos y outputs separados. Escenarios, sensibilidades y checks automáticos.
- Si cambia un input, indicar qué módulos y productos quedan afectados.
- En cada decisión, dar recomendación, alternativa principal y trade-off.
- Al final de cada sesión, cerrar con un bloque "Para el registro del proyecto": decisiones, hipótesis y peticiones de información.

## Confidencialidad
Repositorio privado. No subir datos brutos del cliente ni documentos de la CAF o el MIT hasta que ALG lo autorice; el registro guarda la referencia a la fuente, no el documento.

## Especificación
Ver `docs/model_spec.md`.
