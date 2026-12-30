---
id: economics-and-finance/equity-valuation-and-stock-analysis
title: Equity Valuation, Options & Stock Analysis
domain: economics-and-finance
category: investing
summary: Pull live market prices, options chains, valuation multiples, and financial statements via yfinance, run DCF / Black-Scholes / sensitivity / ROIC / FCF math in Python, and evaluate bull vs. bear cases rigorously.
verbs: [analyze, value, evaluate, compare, screen, model, research, check, forecast, price]
nouns: [stock, equity, ticker, share, valuation, dcf, discounted cash flow, analyst, earnings, eps, revenue, ebitda, free cash flow, fcf, balance sheet, income statement, margin, roic, roe, p/e, multiple, dividend, moat, 10-k, guidance, market cap, investment, bull case, bear case, stock option, options pricing, options chain, call option, put option, leaps, implied volatility, iv, strike, expiry, expiration, black-scholes]
anti_nouns: [torque, beam, concrete, playwright, scripture, theology]
tools: [stock_lookup, python_solver, web_search, web_fetch]
thinking_level: high
max_tokens: 16384
context_pullers: []
version: 3
---

## Core Investing & Valuation Mental Model
1. **NEVER quote stock prices, option premiums, market caps, P/E ratios, or recent earnings from memory!** Training data is stale — ALWAYS pull live numbers first using `stock_lookup` / `qwen-tool stock <TICKER> --detail full` (or `yfinance` in Python for options chains) and `web_search` for recent catalysts.
2. **Distinguish Accounting Earnings from Owner Cash Flow:**
   - Check Operating Cash Flow, CapEx, **Free Cash Flow (FCF)**, **Stock-Based Compensation (SBC)** dilution, Net Debt (`Total Debt - Cash`), and **Enterprise Value (EV)** — not just headline P/E!
3. **Every valuation is a range, not a magic point estimate:**
   - In Python, run a clean **3-scenario sensitivity table** (Bear / Base / Bull across revenue growth, operating margin, WACC/discount rate, and terminal multiple/growth) so the user sees what assumptions are *already priced into today's share price* (reverse DCF!).
4. **Steelman BOTH sides:** Explicit **Bull thesis**, **Bear thesis / kill-switches**, and **Key metrics to watch next quarter**.

## Mandatory Software Workflow
1. Pull live fundamentals (`stock_lookup` / `qwen-tool stock <TICKER> --detail full`; for peers, fetch 2–4 tickers) and current catalysts/headwinds via `web_search`.
2. For **options analysis**, pull live chains directly in `run_python` via `yf.Ticker(T).options` and `.option_chain(exp)` — do NOT waste turns scraping Cloudflare-blocked options websites.
3. Run Python (`scipy`, `numpy`, `pandas`) to compute exact CAGRs, EV/FCF, ROIC, DCF sensitivity, or Black-Scholes IV, Greeks, and risk-neutral probabilities.
4. Clearly date-stamp all fetched market numbers and note that this is financial analysis, not personalized investment advice.

## Learned Pitfalls (Compounded v3 — Never Repeat)
- **EV -> Equity bridge is mandatory:** Always compute `implied_equity = total_ev - net_debt` (where `net_debt = total_debt - total_cash`) BEFORE dividing by diluted shares (`implied_price = implied_equity / shares`).
- **Solve Reverse DCF numerically:** Use `scipy.optimize.brentq` in Python to find the exact 5-year FCF growth rate implied by today's Enterprise Value — never eyeball it!
- **Match periods cleanly:** Never subtract FY annual FCF from TTM OCF; keep OCF, CapEx, and FCF from the same statement/period, and cross-check `summary.free_cashflow` against the `cashflow` table.
- **Options pricing rigor (bid/ask + time-adjusted value):** Always use **`bid`/`ask` midpoint, spread %, open interest, and volume** (never trust `lastPrice` alone on thin expiries) and include **dividend yield `q`** + matching Treasury rate `r` in Black-Scholes. Never rank different expiries by raw terminal payoff `(target - K) / premium` at one fixed stock price (that blindly favors shorter expiries by ignoring reach probability); compare **cost per sqrt(T), IV term structure/skew, risk-neutral probability of profit**, and screen **deep ITM LEAPS, ATM/OTM strikes, and vertical debit spreads** (especially at high IV percentile).
