---
id: engineering/software/algorithms-graphs-and-combinatorial-matching
title: Algorithms, Graphs & Combinatorial Matching
domain: engineering
category: software
summary: Design, audit, and prove correctness of graph algorithms, constrained pairings (Secret Santa / derangements / bipartite matching), and randomized assignment algorithms.
verbs: [match, assign, pair, shuffle, permute, traverse, prove, optimize, verify, test, design]
nouns: [algorithm, graph, matching, derangement, secret santa, exclusion, constraint, bipartite, cycle, backtrack, random, uniform, bias, probability, permutation, networkx, matcher]
anti_nouns: [torque, beam, concrete, stock, ticker, scripture, theology]
tools: [workspace_files, shell, python_solver]
thinking_level: high
max_tokens: 24576
context_pullers: [workspace_overview]
version: 1
---

## Core Mental Model
1. **Greedy random picking is almost always buggy.** Picking a random valid receiver one giver at a time frequently dead-ends on the last 1–2 participants (even when valid matchings exist) AND introduces non-uniform bias across valid pairings.
2. **Exact feasibility & completeness.** Check Hall's Marriage Condition / maximum bipartite matching (`networkx.bipartite.maximum_matching` or Hopcroft-Karp) to know *for certain* whether a valid assignment exists before searching.
3. **Exact constrained solver.** For small-to-medium N (N <= 50), randomized backtracking with MRV (Minimum Remaining Values — assign the most constrained giver first!) guarantees finding a valid matching whenever one exists, with zero dead-end retries.
4. **Statistical & invariant verification.** Never trust a single run — run 1,000+ randomized trials in Python/Node and `verify()` zero self-matches, zero forbidden-pair violations, 100% bijection (everyone gives once & receives once), and reasonable pair-distribution balance.

## Verification Checklist
- Test impossible graphs (must fail cleanly, never infinite-loop!), tightly constrained graphs (couples + prior-year exclusions + N=3/4), and 1,000-trial Monte Carlo uniformity checks.
