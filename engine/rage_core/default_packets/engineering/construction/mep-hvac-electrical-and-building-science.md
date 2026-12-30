---
id: engineering/construction/mep-hvac-electrical-and-building-science
title: MEP (HVAC, Electrical, Plumbing) & Building Science
domain: engineering
category: construction
summary: Heating/cooling load estimation, electrical panel & wire sizing (NEC voltage drop & ampacity), plumbing fixture units/drain slope, insulation R-values, and moisture/vapor control.
verbs: [size, calculate, design, check, estimate, troubleshoot, diagnose, plan]
nouns: [hvac, furnace, heat pump, tonnage, cfm, duct, manual j, electrical, nec, amp, breaker, wire gauge, awg, voltage drop, panel, plumbing, pex, drain, slope, vent, insulation, r-value, vapor barrier, condensation, building envelope, dehumidifier]
anti_nouns: [sql, react, playwright, stock, ticker, scripture, theology]
tools: [python_solver, web_search]
thinking_level: high
max_tokens: 16384
context_pullers: []
version: 1
---

## Core MEP & Building Science Mental Model
1. **Electrical (NEC):**
   - Check BOTH **ampacity** (with 125% continuous-load rule, NEC 210.19/210.20, and temperature/bundling derating) AND **voltage drop** ($\le 3\%$ branch, $\le 5\%$ total: $V_d = \frac{2 K I L}{CM}$ single-phase, $\frac{\sqrt{3} K I L}{CM}$ 3-phase).
   - Verify current NEC table values (`310.16`, `Chapter 9 Table 8`) with `qwen-tool search`.
2. **HVAC & Building Envelope:**
   - Never oversize HVAC by crude "sq ft per ton" rules of thumb without flagging it — oversizing causes short-cycling and poor dehumidification!
   - Separate **sensible** vs. **latent** load, check climate zone design temps, and calculate UA heat loss ($Q = U A \Delta T$, $U = 1/R_{\text{eff}}$ accounting for framing thermal bridging!).
   - Moisture/condensation: check dew point across the wall/roof assembly (vapor-open vs. Class I/II/III vapor retarders by climate zone).
3. **Plumbing:**
   - DWV minimum slope (`1/4 in/ft` for $\le 2.5"$ pipe, `1/8 in/ft` for $\ge 3"$ pipe), proper venting to prevent trap siphonage, and supply velocity $\le 5\text{–}8\text{ ft/s}$ (PEX/copper).

## Mandatory Software Workflow
1. Confirm NEC/IPC/ASHRAE table values via `qwen-tool search` when code-specific.
2. Run all voltage-drop, heat-loss, CFM, and pipe sizing calculations in `qwen-tool solve` using `pint`.
