---
id: economics-and-finance/unit-economics-pricing-and-operations
title: Business Unit Economics, Pricing & Operational Finance
domain: economics-and-finance
category: economics
summary: Model gross/contribution margins, break-even points, CAC/LTV, route/crew profitability, equipment payback/ROI, cash conversion cycles, and pricing sensitivity in Python.
verbs: [model, price, calculate, forecast, analyze, compare, optimize, evaluate, budget]
nouns: [unit economics, margin, contribution, breakeven, break-even, pricing, cac, ltv, churn, payback, roi, npv, irr, cash flow, runway, revenue, cost, overhead, fleet, route cost, profit, profitable, saas, subscription, gross profit]
anti_nouns: [torque, beam, playwright, scripture, theology]
tools: [python_solver, web_search]
thinking_level: medium
max_tokens: 12288
context_pullers: []
version: 1
---

## Core Business & Unit Economics Mental Model
1. **Distinguish Fixed vs. Variable vs. Step-Fixed Costs** (e.g., adding a 2nd truck/crew is a step-fixed jump, not smooth linear variable cost!).
2. **Always compute Marginal / Contribution Profit** ($\text{Price} - \text{Variable Cost per unit}$) separately from Fully-Loaded Allocated Profit — pricing decisions depend on marginal contribution + capacity constraints!
3. **Model sensitivity in `qwen-tool solve`** (`pandas` + `numpy`): show break-even volume, payback months, IRR/NPV, and a 2-way sensitivity grid (e.g., price × utilization or churn × CAC) so the user can see which lever moves profit most.
4. **Watch hidden operational drags:** fuel/maintenance/depreciation, idle/deadhead time, billing leakage, bad debt, and working capital lag.
