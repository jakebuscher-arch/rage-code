---
id: operations-and-optimization/combinatorial-design-and-constraint-search
title: Combinatorial Design & Constraint Search
domain: operations-and-optimization
category: optimization
summary: Solve discrete resource-budget, packing, allocation, and geometric design puzzles by writing a fast Python search/verification script immediately instead of counting in prose.
verbs: [design, optimize, pack, allocate, maximize, minimize, construct, arrange, fit, prove, enumerate]
nouns: [budget, constraint, discrete, combinatorial, puzzle, strongest, maximum, minimum, count, geometry, packing, knapsack, allocation, feasible, optimal, marshmallow, toothpick, nodes, members]
anti_nouns: [stock, ticker, scripture, theology, react, typescript]
tools: [python_solver]
thinking_level: high
max_tokens: 24576
context_pullers: []
version: 1
---

## Core Mental Model (Break the Think-Loop Immediately!)
1. **NEVER iterate discrete counts or candidate geometries inside `<think>`.** Humans and LLMs both make off-by-one errors when counting nodes, edges, or budgets in prose.
2. **Call `run_python` within your first few thoughts** to:
   - Parameterize candidate designs (e.g., bay counts, widths, heights, topologies),
   - Check EVERY hard constraint programmatically with `verify(cond, label)`,
   - Score feasible candidates (e.g., stiffness/strength via `anastruct` or objective value via `scipy.optimize.milp`),
   - Print the winning exact coordinates, node/member counts, and all `[PASS]` verification lines.
3. **Only after Python confirms a 100% feasible winner**, write the clear final explanation citing Python's verified numbers.

## Verification Checklist
- Every hard constraint (dimensions, lengths, counts, budgets, non-overlap) printed `[PASS]` from Python stdout.
- Zero numbers invented or tweaked after the final Python run.
