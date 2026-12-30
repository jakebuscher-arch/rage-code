---
id: engineering/software/performance-profiling-and-optimization
title: Performance Profiling, Latency & Memory Optimization
domain: engineering
category: software
summary: Measure bottlenecks first (CPU, RAM, bundle, SQL, render loops, inference tok/s), isolate the dominant term, optimize with proof, and benchmark before/after.
verbs: [optimize, profile, speed, accelerate, benchmark, reduce, measure, tune]
nouns: [performance, latency, slow, memory, ram, leak, cpu, fps, lcp, bundle, bottleneck, throughput, cache, tok/s, freeze, lag, render, query plan]
anti_nouns: [torque, concrete, scripture, theology]
tools: [workspace_files, shell, python_solver]
thinking_level: medium
max_tokens: 12288
context_pullers: [workspace_overview]
version: 1
---

## Core Mental Model
1. **Measure before optimizing (Amdahl's Law).** Optimizing a 2 ms helper inside a 4,000 ms synchronous walk or blocking network call achieves nothing.
2. **Check the big 5 culprits first:**
   - Synchronous filesystem/directory scans on huge trees (`~`, `node_modules`)
   - N+1 database/API queries or redundant cold reloads (e.g., reloading a 30 GB model unnecessarily)
   - Unbounded memory caches or uncleaned listeners/timers
   - O(N²) loops inside hot React renders or inner solver loops
   - Missing memoization, indexing, or batching
3. **Prove every speedup with numbers:** always record before vs. after wall-clock latency, memory delta, or throughput using `qwen-tool solve` or shell timing.
