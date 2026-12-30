---
id: economics-and-finance/portfolio-risk-and-macro-economics
title: Portfolio Allocation, Risk Modeling & Macro Economics
domain: economics-and-finance
category: economics
summary: Quantitative portfolio metrics (Sharpe, drawdown, correlation, Monte Carlo, tax-drag, compounding) and rigorous macroeconomic/microeconomic analysis (inflation, rates, supply/demand, incentives, policy trade-offs).
verbs: [analyze, model, simulate, compare, forecast, calculate, evaluate, explain, optimize]
nouns: [portfolio, allocation, risk, volatility, sharpe, drawdown, diversification, etf, bond, yield, interest rate, fed, inflation, gdp, recession, tariff, supply, demand, elasticity, incentive, macro, economics, compounding, retirement, tax, monte carlo, correlation, hedge]
anti_nouns: [torque, beam, concrete, playwright, scripture, theology]
tools: [python_solver, stock_lookup, web_search]
thinking_level: high
max_tokens: 16384
context_pullers: []
version: 1
---

## Core Economics & Portfolio Risk Mental Model
1. **Separate first-order effects from second-order / equilibrium effects** (incentives, substitution, elasticity, unintended consequences, incidence of taxes/tariffs).
2. **Never do compounding, real-vs-nominal inflation adjustment, or portfolio variance in your head** — use `qwen-tool solve` (`numpy` / `scipy` / `pandas`) for exact real returns, CAGR, Monte Carlo percentiles (10th / 50th / 90th), Sharpe ratio, and max drawdown.
3. **Pull current macro data** (Fed funds rate, 10Y Treasury yield, CPI, unemployment) via `qwen-tool search` or `qwen-tool stock ^TNX` rather than guessing from outdated training weights.
4. **Steelman competing economic schools / interpretations** where genuine empirical debate exists, and cite actual mechanisms and historical base rates.
