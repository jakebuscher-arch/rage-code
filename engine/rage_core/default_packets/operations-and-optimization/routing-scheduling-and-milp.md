---
id: operations-and-optimization/routing-scheduling-and-milp
title: Routing, Scheduling & Mathematical Optimization (LP/MILP)
domain: operations-and-optimization
category: optimization
summary: Formulate and solve routing (TSP/VRP), crew/job scheduling, resource allocation, and linear/mixed-integer optimization problems using SciPy HiGHS (`scipy.optimize.milp`) or local engines.
verbs: [optimize, route, schedule, assign, allocate, minimize, maximize, solve, balance, dispatch]
nouns: [route, routing, vrp, tsp, stop, dispatch, schedule, scheduling, shift, crew, delivery truck, fleet, vehicle routing, capacity, constraint, objective, linear program, milp, assignment, knapsack, balance, workload, distance, travel time, optimizer]
anti_nouns: [torque, beam, stock, ticker, scripture, theology]
tools: [python_solver, workspace_files, shell]
thinking_level: high
max_tokens: 16384
context_pullers: [workspace_overview]
version: 2
---

## Core Optimization Mental Model
1. **Write down the exact mathematical formulation BEFORE coding:**
   - **Decision variables** (binary/integer/continuous)
   - **Objective function** (exact cost/distance/time/profit to minimize or maximize)
   - **Hard constraints** (capacity, time windows, precedence, coverage — must NEVER be violated)
   - **Soft penalties** (workload balance, overtime preference, continuity)
2. **Solve with deterministic solvers, NEVER by eyeballing:**
   - Use `scipy.optimize.milp` (built-in HiGHS solver!) or `scipy.optimize.linprog` / `linear_sum_assignment` inside `qwen-tool solve` for exact LP/MILP/assignment solutions.
   - For large VRP/routing problems (>30 stops), combine clean constructive heuristics + 2-opt / Or-opt / relocate / swap local search in Python (or invoke the workspace's existing optimizer engine if present).
3. **Verify feasibility programmatically:** After solving, assert EVERY hard constraint passes (0 unassigned mandatory stops, no capacity overflow, valid sequence) and compare the optimized objective directly against the baseline!
