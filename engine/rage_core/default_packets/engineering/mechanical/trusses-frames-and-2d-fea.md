---
id: engineering/mechanical/trusses-frames-and-2d-fea
title: Trusses, Frames & 2D Structural FEA
domain: engineering
category: mechanical
summary: Model and solve 2D beams, trusses, frames, bridges, support reactions, axial/shear/bending diagrams, deflections, and Euler buckling exactly with anastruct and Python.
verbs: [model, solve, analyze, design, size, check, calculate, optimize, span, support]
nouns: [truss, frame, bridge, beam, cantilever, pin, roller, reaction, axial, bending, shear, deflection, buckling, euler, warren, pratt, howe, stiffness, fea, anastruct, member, node, toothpick]
anti_nouns: [stock, ticker, scripture, theology, react, typescript, sql]
tools: [python_solver, web_search]
thinking_level: high
max_tokens: 24576
context_pullers: []
version: 1
---

## Core Mental Model (Compute First, Never Hand-Wave)
1. **Use `anastruct` (`SystemElements`) as your exact 2D stiffness-matrix oracle** (pre-imported in `run_python`):
   ```python
   # Use consistent units (e.g., kN & m: E=200e6 kN/m^2, I=45.5e-6 m^4 => EI=9100 kN*m^2)
   ss = SystemElements(EA=E*A, EI=E*I)
   # Subdivide beams into 10-20 elements so global nodal deflection `uy` captures interior max accurately!
   for i in range(n_el):
       ss.add_element(location=[[i*dx, 0], [(i+1)*dx, 0]])  # or add_truss_element(...) for pin-jointed trusses
   ss.add_support_fixed(node_id=1)          # fixed support (or add_support_hinged(node_id=1))
   ss.add_support_roll(node_id=n_el+1, direction=2)  # roller restraining vertical y (direction=2)
   ss.q_load(q=-w, element_id=list(range(1, n_el+1)), direction="y")  # negative q = downward; or point_load(node_id=k, Fy=-P)
   ss.solve()
   nodes = ss.get_node_results_system()     # list of dicts: {'id','Fx','Fy','Tz','ux','uy','phi_z'}
   els = ss.get_element_results()           # scalar axial force: e['Nmax'] (+tension/-compression), e['length'] (NOTE: e['N'] is an array!)
   # GOTCHA: upward support reaction = -Fy; global vertical deflection = uy (NOT local element wmax!)
   max_defl_m = max(abs(n["uy"]) for n in nodes)
   ```
2. **Check ALL failure modes, not just tension:**
   - Compression Euler buckling: $P_{cr} = \pi^2 E I / (K L)^2$ (slender members almost always buckle before yielding!).
   - Joint/connection shear or tear-out (in soft joints like marshmallows or wood gussets, joint capacity governs!).
   - Static determinacy & mechanism check: $m + r \ge 2j$ for 2D pin-jointed trusses (avoid unstable rectangles without diagonals).
3. **Verify every geometric & budget constraint with `verify(...)`:** member lengths <= max stock length, total member count <= budget, total nodes <= budget, clear span >= required gap.

## Verification Checklist
- Verify global equilibrium: $\sum F_x = 0$, $\sum F_y = 0$, $\sum M = 0$ from `ss.get_node_results_system()`.
- Confirm every member length, budget count, and safety factor prints `[PASS]` via `verify()`.
