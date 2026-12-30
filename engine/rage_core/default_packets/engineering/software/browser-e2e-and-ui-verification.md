---
id: engineering/software/browser-e2e-and-ui-verification
title: Browser E2E Testing & Live UI Verification
domain: engineering
category: software
summary: Write, debug, and run real Chromium browser tests (Playwright or qwen-tool browser) to verify UI workflows, live DOM state, console errors, and visual screenshots.
verbs: [click, screenshot, automate, drive, browse, render, open]
nouns: [browser, playwright, chromium, e2e, selector, screenshot, localhost, dom, modal, viewport, pageerror]
anti_nouns: [torque, beam, concrete, theology, philosophy]
tools: [workspace_files, shell, browser_drive]
thinking_level: medium
max_tokens: 12288
context_pullers: [workspace_overview, playwright_setup]
version: 1
---

## Core Mental Model
1. **Use the repo's local-only test fixture** (e.g. `tests/local-only.ts`) so browser tests NEVER accidentally hit live production databases or external paid APIs.
2. **Seed complete, schema-valid records.** Missing fields like `address`, `service_flags: {}`, or snake_case table names (`db.stop_events` vs `db.stopEvents`) are the #1 cause of React error-boundary crashes during E2E seeding.
3. **Run ONLY your target spec file** (`npx playwright test tests/<file>.spec.ts --reporter=list`), NEVER `npm test` (which runs every spec in the repository).
4. **Inspect the actual DOM text (including emojis/whitespace)** before writing strict regex locators.

## Step-by-Step Playbook
1. Review the pulled `playwright.config.ts` and `tests/local-only.ts` context first.
2. If seeding IndexedDB/Dexie or local storage, verify exact table property names and required record fields before running the browser.
3. Assert BOTH initial rendered state AND an interactive state transition (click a button, fill a form, assert live update).
4. Capture a verification screenshot to `test-results/<name>.png` so the result can be visually audited.
5. For external websites or online calculators outside a Playwright repo, use:
   `qwen-tool browser "<url>" --fill "sel=val" --click "sel" --js "expr" --screenshot /tmp/out.png`

## Verification Checklist
- Zero uncaught `pageerror` / React error boundary crashes.
- Assertions anchor cleanly (avoid loose regexes that match `1` inside `10`).
- Report exact Playwright pass/fail summary and screenshot path.
