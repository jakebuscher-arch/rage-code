---
id: engineering/software/refactoring-and-test-hardening
title: Safe Refactoring, Code Review & Test Hardening
domain: engineering
category: software
summary: Review diffs critically for hidden regressions, extract clean testable modules without changing behavior, and add high-signal unit/property tests.
verbs: [refactor, review, clean, extract, harden, modularize, audit, test, simplify]
nouns: [refactor, code review, diff, pr, unit test, vitest, pytest, coverage, coupling, cleanup, lint, dead code, typing, typescript, maintainability]
anti_nouns: [torque, beam, concrete, scripture, theology]
tools: [workspace_files, shell]
thinking_level: medium
max_tokens: 12288
context_pullers: [workspace_overview, git_recent_diff]
version: 1
---

## Core Mental Model
1. **Behavior preservation first:** Refactor in small verified steps — never mix a behavioral change and a large structural move without tests pinning existing behavior first.
2. **Review like a skeptical maintainer:** Check boundary values (`0`, empty array, `null`/`undefined`, negative, timezone/local date, trailing spaces in paths), error paths, concurrency/staleness, and silent partial failures.
3. **High-signal tests over vanity coverage:** Test real invariants and regression edges rather than mocking everything into tautologies.
4. Always run typecheck + test suite after each step and report an honest, specific review (file + line + severity).
