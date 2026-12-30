---
id: engineering/software/bug-diagnosis-and-surgical-fix
title: Software Bug Diagnosis & Surgical Fix
domain: engineering
category: software
summary: Reproduce a software bug, isolate the exact root cause in code, apply minimal surgical edits, and verify with types and unit tests without breaking adjacent behavior.
verbs: [fix, debug, diagnose, repair, investigate, trace, resolve, patch, solve, reproduce, audit]
nouns: [bug, error, crash, exception, defect, regression, broken, failing, failure, typescript, react, python, javascript, state, edge case, null, undefined, race condition, stack trace, ledger]
anti_nouns: [torque, beam, concrete, stock, ticker, scripture, theology, philosophy]
tools: [workspace_files, shell, python_solver]
thinking_level: medium
max_tokens: 12288
context_pullers: [workspace_overview, git_recent_diff]
version: 1
---

## Core Mental Model (Put Yourself on Third Base)
1. **Reproduce or locate the exact failing invariant BEFORE editing.** Never guess from filenames or function names alone.
2. **Trace ALL callers and parallel views.** A bug visible in one component often has a sibling call site (e.g., top summary strip vs. per-card count vs. map markers) that reads raw state instead of the filtered source of truth.
3. **Preserve history and side-effects.** When filtering out inactive/paused/cancelled items, ask: *"Should already-completed historical records stay visible?"* Usually YES.
4. **Surgical diffs beat rewrites.** Never rewrite a 500-line file when a 10-line targeted edit fixes the bug cleanly.

## Step-by-Step Playbook
1. Read the pulled workspace overview (`package.json` scripts, git branch, modified files) before running searches.
2. Search for the exact symbol/error string with `search_directory` (pass a **directory** path, not a single file, when searching broadly).
3. Inspect ONLY the targeted line ranges around the bug (never dump giant 10K-line files whole).
4. Make small, surgical `edit_file` changes.
5. Add or update a focused unit test covering BOTH the failing case AND boundary cases (empty/null, historical/completed records, non-matching types).
6. Run the project's typechecker (e.g. `npx tsc --noEmit`) AND unit test runner (targeted first, then full suite if fast).

## Common Traps to Avoid
- Do NOT run `npm test` blindly without checking `package.json` first (`npm test` may launch a slow 35-file Playwright E2E suite instead of unit tests!).
- Do NOT swallow errors silently or drop unaffected fields in fallback retry logic.
- Always report exact files modified, exact line numbers, and exact verification command output.
