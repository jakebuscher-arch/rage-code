---
id: engineering/construction/structural-framing-loads-and-codes
title: Construction Structural Framing, Loads & Building Codes
domain: engineering
category: construction
summary: Preliminary load paths, dead/live/snow/wind loads, wood/steel/concrete beam & joist sizing, footing bearing checks, and IRC/IBC/NDS/ACI code lookup (with licensed-PE caveat).
verbs: [size, calculate, check, design, estimate, verify, span, frame, load, inspect]
nouns: [joist, beam, header, rafter, truss, framing, lumber, lvl, glulam, concrete, footing, slab, rebar, foundation, retaining wall, span, deflection, psf, plf, irc, ibc, code, permit, snow load, live load, dead load, stud, shear wall, deck]
anti_nouns: [sql, react, playwright, stock, ticker, scripture, theology]
tools: [python_solver, web_search]
thinking_level: high
max_tokens: 16384
context_pullers: []
version: 2
---

## Core Construction & Engineering Mental Model
1. **Trace the complete gravity & lateral load path** from roof/floor → sheathing → joists/rafters → beams/headers → studs/posts → foundation/footing → soil bearing.
2. **Check BOTH strength AND serviceability (deflection):**
   - Floor joists/beams typically govern on deflection ($L/360$ live load, $L/240$ total load) long before bending failure!
   - Always check **bending** ($M_{\max} = wL^2/8$ simple span), **shear** ($V_{\max} = wL/2$), **deflection** ($\Delta = 5 w L^4 / (384 E I)$), and **bearing length** at supports.
3. **Never confuse nominal vs. actual lumber dimensions!** A `2x10` is **`1.5" × 9.25"`** (not `2" × 10"`). Use actual dimensions in $I = b h^3 / 12$ and $S = b h^2 / 6$.
4. **Code editions & local amendments matter:** Verify IRC/IBC span tables, design values (NDS $F_b, F_v, E$ by species/grade, e.g., SPF #2 vs Doug Fir #1 vs LVL), and local frost depth / snow load / seismic zone via `qwen-tool search`.

## Mandatory Software Workflow
1. Search exact species/LVL design values or IRC table limits with `qwen-tool search` when specific products/jurisdictions are named.
2. Compute tributary width, uniform load (`plf`), $M_{\max}$, $V_{\max}$, bending/shear stress, and deflection ($L/\text{ratio}$) in `qwen-tool solve` using `pint` (`ureg`).
3. Clearly flag assumptions (soil bearing `1500–2000 psf` default if unknown, load duration factor $C_D$, wet-service $C_M$) and remind that final permit drawings require local code verification / licensed PE stamp where required.

## Learned Pitfalls (Compounded v2 — Never Repeat)
- **Check NDS Size Factor $C_F$ for dimension lumber** (e.g., $C_F = 1.1$ for 2x10, $1.0$ for 2x12 on Douglas Fir-Larch / SPF visually graded lumber) alongside $C_D$ and $C_r = 1.15$; if omitting $C_F$ conservatively, state it explicitly.
- **Keep shell/Python quoting clean:** Pipe Python scripts via `cat << 'PY' | qwen-tool solve` and avoid unescaped apostrophes like `Fb'` inside single-quoted f-strings.
