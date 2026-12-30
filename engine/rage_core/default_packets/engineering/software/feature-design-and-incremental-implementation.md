---
id: engineering/software/feature-design-and-incremental-implementation
title: Feature Design & Incremental Implementation
domain: engineering
category: software
summary: Design and implement a new user-facing or backend feature cleanly inside an existing codebase without breaking invariants, existing workflows, or adjacent modes.
verbs: [build, implement, add, create, design, integrate, extend, support, enable, wire]
nouns: [feature, workflow, mode, screen, button, endpoint, filter, export, import, setting, option, toggle, next step, roadmap, todo, enhancement]
anti_nouns: [torque, beam, concrete, stock, ticker, scripture, theology]
tools: [workspace_files, shell, browser_playwright]
thinking_level: high
max_tokens: 24576
context_pullers: [workspace_overview, git_recent_diff]
version: 1
---

## Core Mental Model
1. **Trace the existing architecture before inventing a new one.** Read how a similar feature flows end-to-end (data model -> service/store -> UI -> persistence -> tests) and mirror the repo's exact conventions.
2. **Ship the minimal complete vertical slice.** Prefer one clean, working path with real validation over sprawling speculative abstractions.
3. **Protect existing behavior.** Explicitly check whether the repo supports parallel modes (e.g., headless vs UI, offline vs online, admin vs guest) and keep both working.
4. **Edge cases up front.** Handle empty inputs, duplicate actions, undo/cancel, and persistence reload before calling the feature done.

## Verification Checklist
- Confirm zero new type/lint/syntax errors (`tsc --noEmit`, `node --check`, or `py_compile`).
- Write at least one focused automated test covering the new feature's core path + one failure/boundary case.
- Run the existing test suite to prove zero regressions.
