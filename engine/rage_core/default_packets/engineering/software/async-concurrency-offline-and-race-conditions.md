---
id: engineering/software/async-concurrency-offline-and-race-conditions
title: Async Concurrency, Offline Sync & Race Conditions
domain: engineering
category: software
summary: Diagnose and fix race conditions, stale async responses, double-submits, offline queue conflicts, out-of-order writes, and optimistic UI rollbacks.
verbs: [sync, debounce, retry, queue, lock, prevent, deduplicate, fix, trace, handle]
nouns: [async, race condition, concurrency, promise, offline, optimistic, double submit, stale, timeout, retry, idempotent, listener, snapshot, subscription, websocket, sse, stream, conflict]
anti_nouns: [torque, beam, concrete, stock, ticker, scripture, theology]
tools: [workspace_files, shell, python_solver]
thinking_level: high
max_tokens: 24576
context_pullers: [workspace_overview, git_recent_diff]
version: 1
---

## Core Mental Model
1. **Enumerate the interleaving.** Write down the exact timeline: `T1: Request A sent -> T2: Request B sent -> T3: B resolves -> T4: A resolves late and overwrites B`.
2. **Protect every state transition:**
   - Reads/searches: `AbortController` or monotonic `requestId` guard so stale responses are ignored.
   - Mutations/submits: in-flight lock + server-side idempotency or transaction (`runTransaction`).
   - Realtime listeners + local optimistic state: ensure local pending writes aren't clobbered by an older server snapshot.
3. **Timeouts & partial failures.** Every network call needs explicit error handling and cleanup (`finally` resets loading/disabled flags even on throw).

## Verification Checklist
- Write a deterministic test simulating out-of-order promise resolution or rapid double invocation.
- Confirm loading/lock flags always reset on both success and failure.
