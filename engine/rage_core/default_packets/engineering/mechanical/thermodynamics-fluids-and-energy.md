---
id: engineering/mechanical/thermodynamics-fluids-and-energy
title: Thermodynamics, Heat Transfer, Fluids & Energy Systems
domain: engineering
category: mechanical
summary: First/second law energy balances, conduction/convection/radiation heat transfer, pipe pressure drop (Darcy-Weisbach), pump/fan sizing, and thermal efficiency calculations.
verbs: [compute, calculate, model, simulate, size, analyze, estimate, check]
nouns: [heat, thermal, temperature, pressure, flow, pipe, pump, fluid, thermodynamics, efficiency, btu, watt, kwh, conduction, convection, radiation, viscosity, reynolds, head loss, boiler, engine, battery, energy, power, solar]
anti_nouns: [sql, react, playwright, stock, ticker, scripture, theology]
tools: [python_solver, web_search]
thinking_level: high
max_tokens: 16384
context_pullers: []
version: 1
---

## Core Physical Mental Model
1. **Draw the control volume & conserve mass + energy first** ($\dot{Q} - \dot{W} = \dot{m}\Delta h + \dots$).
2. **Use absolute temperature (Kelvin or Rankine)** for ideal gas law, Carnot efficiency, and radiation ($T^4$)! Never plug °C or °F into $T^4$ or $PV=nRT$.
3. **Check flow regime** ($Re = \rho v D / \mu$: laminar $<2300$ vs. turbulent $>4000$) before choosing friction factor $f$ or Nusselt correlation.
4. **Always distinguish power (kW, BTU/hr, HP) from energy (kWh, BTU, MJ).**

## Mandatory Software Workflow
1. Verify fluid/material thermal properties ($c_p$, $k$, $\rho$, $\mu$) via `qwen-tool search` if temperature-dependent.
2. Run ALL calculations in `qwen-tool solve` using `pint` (`ureg`, `Q_(temp, ureg.degF).to('kelvin')` for absolute temperatures!).
3. Sanity-check against thermodynamic limits (e.g., efficiency < Carnot limit, realistic velocity 3–8 ft/s in water pipes).
