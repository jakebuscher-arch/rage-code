---
id: engineering/software/mobile-pwa-and-capacitor-packaging
title: Mobile, PWA & Capacitor App Engineering
domain: engineering
category: software
summary: Solve mobile web, PWA, and Capacitor (iOS/Android) issues including asset paths, offline caching, safe areas, touch UX, storage limits, and native bridge plugins.
verbs: [package, build, mobile, wrap, cache, offline, fix, configure, test]
nouns: [capacitor, pwa, mobile, android, ios, webview, service worker, manifest, safe area, touch, offline, localstorage, indexeddb, apk, playstore, capacitor.config.json, asset path]
anti_nouns: [torque, beam, concrete, stock, ticker, scripture, theology]
tools: [workspace_files, shell, browser_playwright]
thinking_level: high
max_tokens: 24576
context_pullers: [workspace_overview]
version: 1
---

## Core Mental Model
1. **Relative vs root-absolute paths.** Capacitor/WebView and subpath hosting break `/assets/...` or `fetch('/data/...')` if the app isn't served at origin root; check `base`, `webDir`, and relative URL resolution.
2. **Offline & storage resilience.** `localStorage` is ~5 MB and synchronous; guard `JSON.parse` with `try/catch` and schema version checks so corrupted/old state never white-screens the app.
3. **Mobile viewport & safe areas.** Use `dvh`/`svh` over `100vh`, respect `env(safe-area-inset-*)`, keep tap targets >= 44px, and test 375x812 touch layout.
4. **Service worker staleness.** Verify cache-busting / update activation so users aren't stuck on an old `app.js` forever.

## Verification Checklist
- Verify asset paths exist on disk and load cleanly with zero 404s.
- Test at mobile viewport (375x812) and check offline/corrupted-localStorage boot behavior.
