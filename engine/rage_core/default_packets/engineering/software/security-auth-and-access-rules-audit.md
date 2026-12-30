---
id: engineering/software/security-auth-and-access-rules-audit
title: Security, Auth & Access Rules Audit
domain: engineering
category: software
summary: Audit authentication boundaries, Firestore/Supabase/RBAC security rules, client-side trust bugs, IDOR, XSS, and secret exposure by testing hostile caller scenarios.
verbs: [audit, secure, harden, review, check, verify, protect, restrict, lock, authorize]
nouns: [security, auth, authentication, authorization, firestore, rules, firestore.rules, rls, rbac, permission, token, secret, xss, injection, idor, privilege, bypass, vulnerability, role, admin]
anti_nouns: [torque, beam, concrete, stock, ticker, scripture, theology]
tools: [workspace_files, shell, python_solver]
thinking_level: high
max_tokens: 24576
context_pullers: [workspace_overview]
version: 1
---

## Core Mental Model (Think Like a Hostile Client)
1. **The browser is untrusted.** Anything enforced only in frontend JS (hidden buttons, `isAdmin` flags, client-generated IDs, client-filtered reads) can be bypassed with a 1-line `fetch()` or SDK call.
2. **Check all 5 rule verbs separately:** `get`, `list`, `create`, `update`, `delete`. A common bug is securing `update` while leaving `create` or `list` open, or allowing a user to overwrite `role`/`ownerId`/`createdAt` on `update`.
3. **Check `hasOnly` / field allowlists & immutability.** On `update`, verify forbidden fields cannot be added or mutated (`request.resource.data.diff(resource.data).affectedKeys().hasOnly([...])`).
4. **Check secret & PII leakage.** Look for API keys in tracked files, overly broad `list` queries exposing other users' emails/assignments (e.g., Secret Santa pairings!), and unsanitized HTML (`innerHTML`).

## Verification Checklist
- For every finding, prove the exact exploit path (`file:line`, hostile request payload, what succeeds that shouldn't).
- Separate confirmed exploitable vulnerabilities from defense-in-depth hardening suggestions.
