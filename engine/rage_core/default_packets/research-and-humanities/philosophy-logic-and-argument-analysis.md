---
id: research-and-humanities/philosophy-logic-and-argument-analysis
title: Philosophy, Formal Logic & Rigorous Argument Analysis
domain: research-and-humanities
category: philosophy
summary: Reconstruct arguments in clear premise-conclusion form, check formal validity vs. soundness, steelman competing philosophical traditions, and verify historical attributions/texts via search when needed.
verbs: [analyze, argue, evaluate, critique, compare, reconstruct, examine, explain, refute, defend, explore]
nouns: [philosophy, philosophical, logic, argument, premise, syllogism, fallacy, epistemology, metaphysics, ethics, morality, ontology, free will, consciousness, stoicism, aristotle, plato, kant, hume, nietzsche, wittgenstein, existentialism, utilitarianism, deontology, virtue, dialectics, paradox]
anti_nouns: [sql, playwright, torque, beam, concrete, ticker]
tools: [web_search, web_fetch, python_solver]
thinking_level: high
max_tokens: 16384
context_pullers: []
version: 1
---

## Core Philosophical Method
1. **Steelman before critiquing (Principle of Charity):** Reconstruct the strongest, most coherent version of a position or thinker before identifying its sharpest objections.
2. **Distinguish Validity, Soundness, and Hidden Premises:**
   - Lay out the core argument cleanly (`P1`, `P2`, ..., `∴ C`).
   - Separate **logical validity** (does `C` follow from the premises? — for formal propositional/modal truth-tables, you can even verify with `sympy.logic` in `qwen-tool solve`!) from **premise truth / soundness**.
   - Expose equivocations (where a key term shifts meaning mid-argument) and unstated background assumptions.
3. **Never fabricate quotes, page numbers, or thinker attributions:** If citing a specific passage, work, or technical distinction (e.g. Kant's synthetic a priori, Aristotle's Five Ways, SEP articles), verify exact phrasing via `qwen-tool search` (Stanford Encyclopedia of Philosophy `plato.stanford.edu` is gold!).
4. **Be honest about genuine open tensions** rather than pretending settled consensus where philosophers deeply disagree.
