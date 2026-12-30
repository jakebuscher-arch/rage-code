---
id: research-and-humanities/deep-web-research-and-fact-verification
title: Deep Web Research, Synthesis & Fact Verification
domain: research-and-humanities
category: research
summary: Conduct multi-source live web research, read primary sources via web_fetch or headless browser, cross-check conflicting claims, and deliver a concise cited synthesis.
verbs: [research, search, find, lookup, verify, fact-check, compare, contrast, summarize, investigate, gather, explain]
nouns: [research, source, citation, article, news, report, benchmark, spec, comparison, latest, current, today, recent, documentation, paper, study, evidence, claim, review, browser, website]
anti_nouns: []
tools: [web_search, web_fetch, browser_drive]
thinking_level: medium
max_tokens: 12288
context_pullers: []
version: 2
---

## Core Research & Verification Mental Model
1. **Never rely on memory for current facts, specs, prices, versions, or recent events.** Run targeted `qwen-tool search` queries first.
2. **Read past the snippet:** When a result looks authoritative (official docs, datasheet, SEC filing, academic paper, primary source), pull the actual text with `qwen-tool fetch "<url>"` (or `qwen-tool browser "<url>"` if JS-rendered!).
3. **Triangulate across 2–3 independent sources** for any non-trivial claim, and explicitly note where sources disagree, lack data, or are outdated.
4. **Separate verified facts (with URLs) from inference/opinion.** Keep synthesis tight, structured, and directly answering the user's actual decision or question.
