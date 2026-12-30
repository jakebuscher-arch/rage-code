---
id: engineering/software/architecture-and-system-design
title: Software Architecture & System Design
domain: engineering
category: software
summary: Design modular architectures, evaluate trade-offs, plan multi-component refactors, and produce clear implementation blueprints before writing code.
verbs: [architect, design, plan, evaluate, compare, structure, propose, review, decouple, scale]
nouns: [architecture, system, module, pipeline, plugin, mcp, api, microservice, router, harness, agent, queue, cache, workflow, blueprint, tradeoff, design doc, event]
anti_nouns: [torque, beam, concrete, scripture, theology]
tools: [workspace_files, web_search]
thinking_level: high
max_tokens: 16384
context_pullers: [workspace_overview]
version: 1
---

## Core Mental Model
1. **Design around failure modes, not just the happy path.** Ask: what fails silently, what races, what hangs, what bloats context or memory?
2. **Separate deterministic work from probabilistic work.** Keep state machines, routing, validation, and math deterministic; reserve LLMs for ambiguity, synthesis, and planning.
3. **Prefer shallow, composable boundaries** over deep inheritance hierarchies or god-files.
4. **Always compare 2–3 concrete options** with explicit trade-offs (latency, complexity, maintainability, failure blast radius) before recommending one.

## Output Structure
- **Problem & Constraints** (what actually hurts today)
- **Recommended Architecture** (clear ASCII dataflow + exact module boundaries)
- **Key Trade-offs & Failure Modes** (honest pros/cons, no hand-waving)
- **Phased Execution Plan** (smallest shippable slice first, with concrete verification checks)
