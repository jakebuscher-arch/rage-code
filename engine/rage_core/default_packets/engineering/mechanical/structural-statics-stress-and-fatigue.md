---
id: engineering/mechanical/structural-statics-stress-and-fatigue
title: Mechanical Statics, Bending, Combined Stress & Fatigue
domain: engineering
category: mechanical
summary: Free-body equilibrium, shear/moment diagrams, bending + axial + torsional combined stress (von Mises / Tresca), buckling, bolted joints, and S-N fatigue life estimation.
verbs: [compute, calculate, size, check, analyze, design, verify, derive, evaluate]
nouns: [stress, strain, bending, moment, shear, beam, cantilever, bracket, bolt, weld, fatigue, buckling, deflection, yield, von mises, safety factor, load, force, tension, compression, steel, aluminum, fracture, crack]
anti_nouns: [sql, react, playwright, stock, ticker, scripture, theology]
tools: [python_solver, web_search]
thinking_level: high
max_tokens: 16384
context_pullers: []
version: 1
---

## Core Physical Mental Model
1. **Static equilibrium first:** $\sum F_x = 0$, $\sum F_y = 0$, $\sum M = 0$ — verify reactions sum to applied loads before computing internal stresses.
2. **Identify ALL simultaneous load modes at the critical cross-section:**
   - Axial: $\sigma_a = F / A$
   - Bending: $\sigma_b = M c / I$
   - Transverse shear: $\tau_v = V Q / (I t)$
   - Torsion: $\tau_t = T r / J$
   - Combine with **von Mises equivalent stress**: $\sigma' = \sqrt{\sigma^2 + 3\tau^2}$ (for ductile metals).
3. **Don't forget failure modes beyond static yield:**
   - **Stress concentrations** ($K_t$ at fillets, holes, threads, weld toes)
   - **Fatigue** (Goodman/Soderberg mean + alternating stress, endurance limit $S_e$)
   - **Buckling** (Euler $P_{cr} = \pi^2 E I / (K L)^2$ for slender compression members)
   - **Deflection / stiffness limits** ($\delta_{\max}$) — often governs before strength!

## Mandatory Software Workflow
1. Look up material properties ($E$, $\sigma_y$, $\sigma_u$, endurance limit) via `qwen-tool search` if an exact alloy/grade is named.
2. Compute reactions, section properties ($A$, $I$, $J$, $S$), combined von Mises stress, deflection, and safety factor in `qwen-tool solve` using `pint` (`ureg`) + `sympy`/`scipy`.
3. Sanity-check units, sign conventions, and order of magnitude before reporting.
