---
id: engineering/software/frontend-state-ui-and-accessibility
title: Frontend State, UI & Accessibility
domain: engineering
category: software
summary: Build or fix React, TypeScript, and vanilla JS/HTML/CSS UI state, rendering bugs, event lifecycles, responsive layout, and keyboard/screen-reader accessibility.
verbs: [render, style, build, fix, update, display, toggle, click, animate, layout, responsive, focus]
nouns: [ui, frontend, react, component, dom, css, html, button, modal, form, input, state, hook, useeffect, closure, event listener, aria, accessibility, viewport, scroll, sidebar, tab]
anti_nouns: [torque, beam, concrete, stock, ticker, scripture, theology]
tools: [workspace_files, shell, browser_playwright]
thinking_level: high
max_tokens: 24576
context_pullers: [workspace_overview, git_recent_diff]
version: 1
---

## Core Mental Model
1. **Single source of truth for UI state.** Never mirror derived state in two places (`useState` + prop or DOM attribute + JS object) without a clear sync boundary.
2. **Event & lifecycle hygiene.** Check stale closures in `useEffect`/timers, missing cleanup on listeners/subscriptions, double-firing click/submit handlers, and `innerHTML` wiping user focus or scroll position.
3. **XSS & safe rendering.** Never interpolate untrusted user strings into `innerHTML` without escaping (`textContent` or `escapeHtml`).
4. **Real viewport verification.** Mobile widths (375px), keyboard-only Tab/Enter/Escape navigation, and empty/loading/error states break far more often than the happy-path desktop screen.

## Verification Checklist
- Run typecheck (`tsc --noEmit`) or JS syntax check (`node --check` on inline/plain JS).
- Test both happy path AND edge states (empty list, rapid double-click, narrow viewport, Escape to close).
- When UI behavior is nontrivial, verify in headless Chromium (Playwright) and inspect console errors (`page.on('pageerror')`).
