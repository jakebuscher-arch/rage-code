---
id: engineering/software/code-review-and-bug-hunting-audit
title: Systematic Code Review & Real Bug Hunting
domain: engineering
category: software
summary: Hunt for real functional bugs, broken invariants, silent data corruption, edge-case crashes, and logic flaws across a repository without nitpicking style.
verbs: [review, audit, hunt, scan, inspect, find, check, critique, evaluate, analyze]
nouns: [codebase, bugs, defects, flaws, edge cases, invariants, code review, audit, quality, correctness, hidden bug, silent failure, logic error, repo]
anti_nouns: [torque, beam, concrete, stock, ticker, scripture, theology]
tools: [workspace_files, shell, python_solver]
thinking_level: high
max_tokens: 24576
context_pullers: [workspace_overview, git_recent_diff]
version: 1
---

## Core Mental Model (Zero Nitpicks, Only Real Defects)
Hunt along high-yield bug axes in priority order:
1. **Broken invariants & state drift:** Does one screen/function filter or transform records differently from another? Do totals, badges, or counts drift after delete/pause/edit?
2. **Boundary & empty inputs:** `0`, empty array `[]`, `null`/`undefined`, single item, duplicate IDs, timezone/midnight rollover, DST, negative or NaN numbers.
3. **Silent failures & data loss:** Caught exceptions swallowed silently, partial writes without rollback, stale `localStorage` schema crashes, or overwriting user work on refresh.
4. **Security & privacy leaks:** Exposed secrets, client-only auth checks, XSS via `innerHTML`, or reading private data in public queries.

## Reporting Standard
- Every bug MUST cite exact `file:line`, concrete trigger steps / input, actual vs expected behavior, and severity (`Critical` / `High` / `Medium`).
- If you write a quick reproduction script (`node` / `python` / `vitest`), run it to prove the bug is real before reporting it.
