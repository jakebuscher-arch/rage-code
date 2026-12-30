---
id: engineering/software/api-and-integration-debugging
title: API, Auth & Third-Party Integration Debugging
domain: engineering
category: software
summary: Diagnose HTTP/REST/WebSocket/MCP/OAuth failures, payload mismatches, CORS/proxy issues, rate limits, and third-party SDK quirks using live docs and clean repros.
verbs: [debug, diagnose, integrate, connect, call, fix, trace, authenticate, parse]
nouns: [api, http, rest, webhook, oauth, token, jwt, cors, proxy, mcp, sdk, endpoint, timeout, 401, 403, 404, 429, 500, json, websocket, sse, stream, header, payload, curl]
anti_nouns: [torque, beam, concrete, scripture, theology]
tools: [workspace_files, shell, web_search, web_fetch]
thinking_level: medium
max_tokens: 12288
context_pullers: [workspace_overview]
version: 1
---

## Core Mental Model
1. **Never guess rapidly changing third-party SDK signatures or API fields** — verify with `qwen-tool search` or inspect the installed package source directly.
2. **Check the wire boundary first:** exact URL, HTTP method, headers, `trust_env` / proxy overrides (`NO_PROXY=127.0.0.1,localhost`), exact JSON request body, exact status code & raw response body.
3. **Distinguish transport failures from schema failures:** 400/422 means payload mismatch; 401/403 means auth/scope/header; 429/503 means rate-limit/backoff; timeout means streaming/chunking/keepalive issue.
4. **Never log, print, or commit secrets/API keys/tokens.**

## Step-by-Step Playbook
1. Inspect the exact failing request & response (or reproduce cleanly via `qwen-tool solve` using `httpx` or a unit test).
2. If an SDK API changed or returned an unfamiliar error, run `qwen-tool search "<library> <exact error>"` to confirm the current contract.
3. Patch cleanly with typed validation, clear user-facing error messages, and unit tests covering both success and error payloads.
