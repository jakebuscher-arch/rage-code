"""Deterministic Local & Online Software Toolbelt (`rage-tools`) for RAGE Code.

Arms local Qwen models with:
- `packet`: route, tree, search, load (with deterministic workspace context pullers)
- `solve`: local Python scientific sandbox (`pint`, `sympy`, `scipy`, `numpy`, `pandas`, `duckdb`)
- `search`: live web search (DuckDuckGo `ddgs`, plus Brave/Tavily if API keys are set)
- `fetch`: clean readable web page + table extractor (`httpx` + `beautifulsoup4`/`lxml`)
- `stock`: real-time market quote, valuation multiples & financial statements (`yfinance`)
- `browser`: headless Chromium automation via Playwright for JS-heavy web apps & online tools
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

from .packets import (
    browse_packet_tree,
    hydrate_packets,
    route_packets,
    search_packets,
)

VENV_PYTHON = str(Path(__file__).resolve().parent.parent / ".venv" / "bin" / "python")


def run_python_solver(
    code: str,
    timeout_sec: int = 30,
    *,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
    policy_mode: str = "workspace_write",
) -> dict[str, Any]:
    """Execute a Python scientific/engineering script inside the pre-armed `.venv`."""
    prelude = (
        "import math, statistics, json\n"
        "import numpy as np\n"
        "import sympy as sp\n"
        "import scipy\n"
        "from scipy import optimize, integrate, stats\n"
        "import pandas as pd\n"
        "import duckdb\n"
        "import networkx as nx\n"
        "from anastruct import SystemElements\n"
        "import pint\n"
        "ureg = pint.UnitRegistry()\n"
        "Q_ = ureg.Quantity\n"
        "def verify(cond, label=''):\n"
        "    ok = bool(cond)\n"
        "    print(f'[{\"PASS\" if ok else \"FAIL\"}] {label}' if label else f'[{\"PASS\" if ok else \"FAIL\"}]')\n"
        "    return ok\n"
    )
    full_code = prelude + "\n" + code
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(full_code)
        script_path = tf.name
    try:
        from .shell_sandbox import sandbox_exec_argv

        py = VENV_PYTHON if Path(VENV_PYTHON).exists() else sys.executable
        raw_argv = [py, script_path]
        boxed = sandbox_exec_argv(cwd or str(Path.home()), raw_argv, policy_mode)
        proc = subprocess.run(
            boxed or raw_argv,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        return {
            "ok": proc.returncode == 0,
            "exit_code": proc.returncode,
            "stdout": proc.stdout[:12000],
            "stderr": proc.stderr[:4000],
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "exit_code": 124, "stdout": "", "stderr": f"Timed out after {timeout_sec}s"}
    finally:
        try:
            os.unlink(script_path)
        except OSError:
            pass


def run_web_search(
    query: str,
    max_results: int = 5,
    *,
    fetch_top: bool = False,
    top_max_chars: int = 3000,
) -> dict[str, Any]:
    """Run live web search using Brave if configured, otherwise zero-key DuckDuckGo (`ddgs`)."""
    import httpx

    def _maybe_attach_top(payload: dict[str, Any]) -> dict[str, Any]:
        if not fetch_top or not payload.get("ok"):
            return payload
        for item in payload.get("results") or []:
            u = str(item.get("url") or "")
            if u.startswith(("http://", "https://")) and not u.lower().split("?", 1)[0].endswith(".pdf"):
                fetched = run_web_fetch(u, max_chars=top_max_chars, timeout_sec=8.0)
                if fetched.get("ok"):
                    payload["top_page"] = fetched
                    break
        return payload

    from .autotuner import get_brave_api_key

    brave_key = get_brave_api_key()
    if brave_key:
        try:
            resp = httpx.get(
                "https://api.search.brave.com/res/v1/web/search",
                params={"q": query, "count": max_results},
                headers={"X-Subscription-Token": brave_key, "Accept": "application/json"},
                timeout=10.0,
            )
            if resp.status_code == 200:
                items = resp.json().get("web", {}).get("results", [])
                return _maybe_attach_top(
                    {
                        "ok": True,
                        "provider": "brave",
                        "query": query,
                        "results": [
                            {
                                "title": r.get("title", ""),
                                "url": r.get("url", ""),
                                "snippet": r.get("description", ""),
                            }
                            for r in items[:max_results]
                        ],
                    }
                )
        except Exception:
            pass

    try:
        from ddgs import DDGS

        def _query_ddgs(q_text: str) -> list[dict[str, Any]]:
            with DDGS(timeout=8) as ddgs:
                return list(ddgs.text(q_text, max_results=max_results * 2, backend="auto"))

        raw = []
        used_query = query
        try:
            raw = _query_ddgs(query)
        except Exception:
            raw = []
        # Auto-fallback: if a long 6+ word query yields 0 results, retry with core 5 keywords
        if not raw:
            words = [w for w in re.findall(r"[A-Za-z0-9.#/-]+", query) if len(w) > 1]
            if len(words) > 5:
                used_query = " ".join(words[:5])
                try:
                    raw = _query_ddgs(used_query)
                except Exception:
                    raw = []
        clean_results = []
        fallback_results = []
        for r in raw:
            url = r.get("href") or r.get("url") or ""
            item = {
                "title": r.get("title", ""),
                "url": url,
                "snippet": r.get("body") or r.get("snippet") or "",
            }
            if url.startswith("http://") or url.startswith("https://"):
                clean_results.append(item)
            else:
                fallback_results.append(item)
        results = (clean_results + fallback_results)[:max_results]
        return _maybe_attach_top(
            {
                "ok": bool(results),
                "provider": "ddgs",
                "query": used_query,
                "results": results,
            }
        )
    except Exception as exc:
        return {"ok": False, "provider": "ddgs", "query": query, "error": str(exc), "results": []}


def format_search_compact(res: dict[str, Any]) -> str:
    """Compact low-token digest of web_search output (~60% smaller than pretty JSON)."""
    if not res.get("ok"):
        return f"Search failed for '{res.get('query', '')}': {res.get('error', 'no results')}"
    lines = [f"Search ({res.get('provider', 'web')}): {res.get('query', '')}"]
    for i, r in enumerate(res.get("results") or [], 1):
        title = str(r.get("title") or "").strip()
        snippet = re.sub(r"<[^>]+>", "", str(r.get("snippet") or ""))
        snippet = re.sub(r"\s+", " ", snippet).strip()[:240]
        url = str(r.get("url") or "").strip()
        url_tag = f" [{url}]" if url.startswith(("http://", "https://")) else ""
        lines.append(f"{i}. {title} — {snippet}{url_tag}")
    top_page = res.get("top_page")
    if isinstance(top_page, dict) and top_page.get("ok"):
        lines.append(f"\n--- Top Page: {top_page.get('title', '')} ({top_page.get('url', '')}) ---")
        lines.append(str(top_page.get("content") or ""))
    return "\n".join(lines)


def _fetch_via_jina_reader(url: str, max_chars: int = 6000, timeout_sec: float = 15.0) -> dict[str, Any]:
    """Zero-key Jina Reader (r.jina.ai) fallback: converts PDFs & JS-heavy doc sites into clean Markdown."""
    import httpx

    try:
        j_url = f"https://r.jina.ai/{url}"
        resp = httpx.get(
            j_url,
            headers={
                "Accept": "text/plain",
                "User-Agent": "RageCode/1.0",
            },
            follow_redirects=True,
            timeout=timeout_sec,
        )
        resp.raise_for_status()
        text = resp.text.strip()
        if not text:
            return {"ok": False, "url": url, "error": "Empty Jina Reader response"}
        return {
            "ok": True,
            "url": url,
            "title": "",
            "content": text[:max_chars],
            "truncated": len(text) > max_chars,
            "via": "jina_reader",
        }
    except Exception as exc:
        return {"ok": False, "url": url, "error": str(exc)}


def run_web_fetch(url: str, max_chars: int = 6000, timeout_sec: float = 15.0) -> dict[str, Any]:
    """Fetch a URL and extract clean readable text; auto-falls back to Jina Reader for PDFs & JS SPAs."""
    import httpx
    from bs4 import BeautifulSoup

    # PDFs: go straight to Jina Reader so tables/text extract cleanly instead of binary garbage
    if url.lower().split("?", 1)[0].endswith(".pdf"):
        jres = _fetch_via_jina_reader(url, max_chars=max_chars, timeout_sec=timeout_sec)
        if jres.get("ok"):
            return jres
        return {"ok": False, "url": url, "error": f"PDF extraction failed ({jres.get('error')}); pick an HTML page."}

    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
        }
        resp = httpx.get(url, headers=headers, follow_redirects=True, timeout=timeout_sec)
        resp.raise_for_status()
        ctype = (resp.headers.get("content-type") or "").lower()
        if "application/pdf" in ctype or resp.content[:5] == b"%PDF-":
            jres = _fetch_via_jina_reader(str(resp.url), max_chars=max_chars, timeout_sec=timeout_sec)
            if jres.get("ok"):
                return jres
            return {"ok": False, "url": str(resp.url), "error": "Binary PDF response; pick an HTML page."}
        if any(bad in ctype for bad in ("application/octet-stream", "image/", "audio/", "video/", "application/zip")):
            return {"ok": False, "url": str(resp.url), "error": f"Non-HTML binary content ({ctype}); pick an HTML page."}
        soup = BeautifulSoup(resp.text, "lxml")
        for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "aside"]):
            tag.decompose()
        title = (soup.title.string or "").strip() if soup.title and soup.title.string else ""
        text = soup.get_text("\n", strip=True)
        text = re.sub(r"\n{3,}", "\n\n", text)
        # If JS-rendered SPA yielded thin empty shell (<250 chars), fall back to Jina Reader
        if len(text) < 250:
            jres = _fetch_via_jina_reader(str(resp.url), max_chars=max_chars, timeout_sec=timeout_sec)
            if jres.get("ok") and len(str(jres.get("content") or "")) > len(text):
                jres["title"] = title or jres.get("title", "")
                return jres
        return {
            "ok": True,
            "url": str(resp.url),
            "title": title,
            "content": text[:max_chars],
            "truncated": len(text) > max_chars,
        }
    except Exception as exc:
        # Fallback to Jina Reader on 403/401/JS-blocked sites
        jres = _fetch_via_jina_reader(url, max_chars=max_chars, timeout_sec=timeout_sec)
        if jres.get("ok"):
            return jres
        return {"ok": False, "url": url, "error": str(exc)}


def run_stock_lookup(ticker: str, detail: str = "summary") -> dict[str, Any]:
    """Fetch live quote, valuation ratios, and financial statements via yfinance."""
    import yfinance as yf

    sym = ticker.strip().upper()
    try:
        t = yf.Ticker(sym)
        info = t.info or {}
        summary = {
            "ticker": sym,
            "name": info.get("longName") or info.get("shortName"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "currency": info.get("currency"),
            "price": info.get("currentPrice") or info.get("regularMarketPrice"),
            "previous_close": info.get("previousClose"),
            "market_cap": info.get("marketCap"),
            "enterprise_value": info.get("enterpriseValue"),
            "trailing_pe": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "peg_ratio": info.get("pegRatio"),
            "price_to_book": info.get("priceToBook"),
            "price_to_sales": info.get("priceToSalesTrailing12Months"),
            "ev_to_ebitda": info.get("enterpriseToEbitda"),
            "ev_to_revenue": info.get("enterpriseToRevenue"),
            "gross_margins": info.get("grossMargins"),
            "operating_margins": info.get("operatingMargins"),
            "profit_margins": info.get("profitMargins"),
            "roe": info.get("returnOnEquity"),
            "roa": info.get("returnOnAssets"),
            "revenue_growth": info.get("revenueGrowth"),
            "earnings_growth": info.get("earningsGrowth"),
            "total_cash": info.get("totalCash"),
            "total_debt": info.get("totalDebt"),
            "debt_to_equity": info.get("debtToEquity"),
            "free_cashflow": info.get("freeCashflow"),
            "operating_cashflow": info.get("operatingCashflow"),
            "dividend_yield": info.get("dividendYield"),
            "beta": info.get("beta"),
            "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
            "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
            "target_mean_price": info.get("targetMeanPrice"),
            "recommendation": info.get("recommendationKey"),
        }
        out: dict[str, Any] = {"ok": True, "summary": summary}

        if detail in ("full", "financials"):
            def _df_compact(df: Any) -> dict[str, Any]:
                if df is None or getattr(df, "empty", True):
                    return {}
                cols = list(df.columns[:4])
                res: dict[str, Any] = {}
                for idx in df.index[:20]:
                    row = {}
                    for c in cols:
                        val = df.loc[idx, c]
                        if val == val:  # not NaN
                            row[str(c)[:10]] = float(val) if isinstance(val, (int, float)) else str(val)
                    if row:
                        res[str(idx)] = row
                return res

            out["income_stmt"] = _df_compact(t.income_stmt)
            out["balance_sheet"] = _df_compact(t.balance_sheet)
            out["cashflow"] = _df_compact(t.cashflow)
        return out
    except Exception as exc:
        return {"ok": False, "ticker": sym, "error": str(exc)}


def _find_cached_chromium() -> str | None:
    """Locate any cached Playwright Chromium / headless-shell executable on macOS/Linux."""
    roots = [
        Path.home() / "Library" / "Caches" / "ms-playwright",
        Path.home() / ".cache" / "ms-playwright",
    ]
    candidates: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for pat in ("**/chrome-headless-shell", "**/Chromium", "**/chrome"):
            for p in root.glob(pat):
                if p.is_file() and os.access(p, os.X_OK):
                    candidates.append(p)
    if not candidates:
        return None
    # Prefer the newest revision directory (highest numeric suffix)
    candidates.sort(key=lambda p: str(p), reverse=True)
    return str(candidates[0])


def run_browser_action(
    url: str,
    *,
    js: str | None = None,
    click: str | None = None,
    fills: list[str] | None = None,
    wait_ms: int = 1200,
    screenshot: str | None = None,
    max_chars: int = 6000,
) -> dict[str, Any]:
    """Drive real headless Chromium via Playwright for JS-rendered pages & online tools."""
    from playwright.sync_api import sync_playwright

    try:
        with sync_playwright() as p:
            try:
                browser = p.chromium.launch(headless=True)
            except Exception:
                exe = _find_cached_chromium()
                if not exe:
                    raise
                browser = p.chromium.launch(headless=True, executable_path=exe)
            context = browser.new_context(viewport={"width": 1280, "height": 900})
            page = context.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=25000)
            if wait_ms > 0:
                page.wait_for_timeout(wait_ms)
            for item in fills or []:
                if "=" in item:
                    sel, val = item.split("=", 1)
                    page.locator(sel).first.fill(val)
            if click:
                page.locator(click).first.click()
                page.wait_for_timeout(800)
            js_result = None
            if js:
                js_result = page.evaluate(js)
            if screenshot:
                Path(screenshot).parent.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=screenshot, full_page=False)
            title = page.title()
            final_url = page.url
            text = page.evaluate("() => document.body ? document.body.innerText : ''") or ""
            browser.close()
        return {
            "ok": True,
            "url": final_url,
            "title": title,
            "js_result": js_result,
            "screenshot": screenshot,
            "text": text[:max_chars],
        }
    except Exception as exc:
        return {"ok": False, "url": url, "error": str(exc), "trace": traceback.format_exc()[-1000:]}


_SEC_TICKER_CACHE: dict[str, tuple[str, str]] | None = None
_SEC_HEADERS = {"User-Agent": "RageCode ResearchTool", "Accept": "application/json"}


def run_sec_edgar(ticker: str) -> dict[str, Any]:
    """Zero-key SEC EDGAR lookup: recent 10-K/10-Q filings + 4-year XBRL financial facts."""
    global _SEC_TICKER_CACHE
    import httpx

    sym = ticker.strip().upper()
    try:
        if _SEC_TICKER_CACHE is None:
            r = httpx.get("https://www.sec.gov/files/company_tickers.json", headers=_SEC_HEADERS, timeout=12.0)
            r.raise_for_status()
            raw = r.json()
            _SEC_TICKER_CACHE = {
                str(v.get("ticker", "")).upper(): (str(v.get("cik_str", "")).zfill(10), str(v.get("title", "")))
                for v in raw.values()
                if isinstance(v, dict)
            }
        entry = _SEC_TICKER_CACHE.get(sym)
        if not entry:
            return {"ok": False, "ticker": sym, "error": f"Ticker '{sym}' not found in SEC EDGAR."}
        cik, company_name = entry

        sub_r = httpx.get(f"https://data.sec.gov/submissions/CIK{cik}.json", headers=_SEC_HEADERS, timeout=12.0)
        sub_r.raise_for_status()
        sub = sub_r.json()
        rec = (sub.get("filings") or {}).get("recent") or {}
        forms = rec.get("form") or []
        dates = rec.get("filingDate") or []
        accs = rec.get("accessionNumber") or []
        docs = rec.get("primaryDocument") or []
        recent_filings: list[dict[str, str]] = []
        cik_int = str(int(cik))
        for f, d, a, doc in zip(forms, dates, accs, docs):
            if f in ("10-K", "10-Q", "8-K", "DEF 14A"):
                acc_clean = a.replace("-", "")
                recent_filings.append(
                    {
                        "form": f,
                        "date": d,
                        "url": f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_clean}/{doc}",
                    }
                )
                if len(recent_filings) >= 8:
                    break

        facts_r = httpx.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json", headers=_SEC_HEADERS, timeout=15.0)
        us_gaap = (facts_r.json().get("facts") or {}).get("us-gaap") or {} if facts_r.status_code == 200 else {}

        def _extract_annual(tags: list[str], unit: str = "USD") -> dict[str, float]:
            for tag in tags:
                units = (us_gaap.get(tag) or {}).get("units") or {}
                rows = units.get(unit) or []
                by_fy: dict[str, float] = {}
                for row in rows:
                    if row.get("form") == "10-K" and row.get("fy") and row.get("val") is not None:
                        fp = str(row.get("fp") or "")
                        if fp in ("FY", ""):
                            by_fy[str(row["fy"])] = float(row["val"])
                if by_fy:
                    top_years = sorted(by_fy.keys())[-4:]
                    return {y: by_fy[y] for y in top_years}
            return {}

        xbrl = {
            "revenue": _extract_annual(["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"]),
            "operating_income": _extract_annual(["OperatingIncomeLoss"]),
            "net_income": _extract_annual(["NetIncomeLoss"]),
            "operating_cash_flow": _extract_annual(["NetCashProvidedByUsedInOperatingActivities"]),
            "capex": _extract_annual(["PaymentsToAcquirePropertyPlantAndEquipment"]),
            "cash_and_equivalents": _extract_annual(["CashAndCashEquivalentsAtCarryingValue"]),
            "long_term_debt": _extract_annual(["LongTermDebtNoncurrent", "LongTermDebt"]),
            "shares_diluted": _extract_annual(["WeightedAverageNumberOfDilutedSharesOutstanding"], unit="shares"),
        }
        return {
            "ok": True,
            "ticker": sym,
            "cik": cik,
            "company": company_name,
            "recent_filings": recent_filings,
            "annual_xbrl_10k": {k: v for k, v in xbrl.items() if v},
        }
    except Exception as exc:
        return {"ok": False, "ticker": sym, "error": str(exc)}


def run_academic_search(query: str, max_results: int = 5) -> dict[str, Any]:
    """Zero-key OpenAlex scholarly search: peer-reviewed papers, DOIs, citations, abstracts."""
    import httpx

    try:
        resp = httpx.get(
            "https://api.openalex.org/works",
            params={"search": query, "per-page": min(max(1, max_results), 8), "sort": "relevance_score:desc"},
            headers={"User-Agent": "RageCode/1.0"},
            timeout=12.0,
        )
        resp.raise_for_status()
        items = resp.json().get("results") or []
        papers: list[dict[str, Any]] = []
        for w in items:
            # Reconstruct abstract from OpenAlex inverted index
            inv = w.get("abstract_inverted_index") or {}
            abstract = ""
            if isinstance(inv, dict) and inv:
                pos_words: list[tuple[int, str]] = []
                for word, positions in inv.items():
                    for pos in positions:
                        pos_words.append((pos, word))
                pos_words.sort(key=lambda x: x[0])
                abstract = " ".join(wd for _, wd in pos_words)[:420]
            authors = [
                (a.get("author") or {}).get("display_name", "")
                for a in (w.get("authorships") or [])[:3]
            ]
            venue = ((w.get("primary_location") or {}).get("source") or {}).get("display_name", "")
            papers.append(
                {
                    "title": w.get("title") or "",
                    "year": w.get("publication_year"),
                    "cited_by": w.get("cited_by_count", 0),
                    "authors": [a for a in authors if a],
                    "venue": venue,
                    "doi": w.get("doi") or "",
                    "abstract": abstract,
                }
            )
        return {"ok": bool(papers), "query": query, "papers": papers}
    except Exception as exc:
        return {"ok": False, "query": query, "error": str(exc), "papers": []}


def run_wolfram_alpha(query: str) -> dict[str, Any]:
    """Query Wolfram Alpha's official LLM API (falls back to Short Answers API) for exact math/physics/constants."""
    import httpx
    from .autotuner import get_wolfram_app_id

    app_id = get_wolfram_app_id()
    if not app_id:
        return {
            "ok": False,
            "error": "No wolfram_app_id configured yet in ~/.config/rage-code/config.json.",
        }
    try:
        headers = {"User-Agent": "Mozilla/5.0 RageCode/1.0"}

        def _call_llm_api(q_text: str) -> httpx.Response:
            return httpx.get(
                "https://api.wolframalpha.com/v1/llm-api",
                params={"input": q_text, "appid": app_id, "maxchars": 4000},
                headers=headers,
                timeout=15.0,
            )

        # 1. Prefer Wolfram Alpha's official LLM API (concise, agent-ready plain text)
        resp = _call_llm_api(query)
        # Auto-recover from HTTP 501 using Wolfram's own suggested re-query ("You could instead try: ...")
        if resp.status_code == 501:
            m_try = re.search(r"You could instead try:\s*(.+?)(?:\n|$)", resp.text)
            if m_try:
                suggestion = m_try.group(1).strip().strip(".,")
                if suggestion and suggestion.lower() != query.lower():
                    resp = _call_llm_api(suggestion)
        if resp.status_code == 200 and resp.text.strip():
            return {"ok": True, "provider": "wolfram_llm_api", "query": query, "result": resp.text.strip()[:4000]}
        # 2. Fallback to Short Answers API
        resp2 = httpx.get(
            "https://api.wolframalpha.com/v1/result",
            params={"i": query, "appid": app_id},
            headers=headers,
            timeout=12.0,
        )
        if resp2.status_code == 200 and resp2.text.strip():
            return {"ok": True, "provider": "wolfram_short_api", "query": query, "result": resp2.text.strip()}
        return {"ok": False, "query": query, "error": f"Wolfram HTTP {resp.status_code}: {resp.text[:300]}"}
    except Exception as exc:
        return {"ok": False, "query": query, "error": str(exc)}


def run_fred_lookup(series_or_query: str, limit: int = 8) -> dict[str, Any]:
    """Query Federal Reserve Economic Data (FRED) for macro rates/CPI/GDP/yields."""
    import httpx
    from .autotuner import get_fred_api_key

    api_key = get_fred_api_key()
    if not api_key:
        return {
            "ok": False,
            "error": "No fred_api_key configured yet in ~/.config/rage-code/config.json.",
        }
    q = series_or_query.strip()
    is_series_id = bool(re.fullmatch(r"[A-Z0-9_]{2,20}", q))
    try:
        series_id = q
        series_title = q
        if not is_series_id:
            sr = httpx.get(
                "https://api.stlouisfed.org/fred/series/search",
                params={"search_text": q, "api_key": api_key, "file_type": "json", "limit": 5},
                timeout=12.0,
            )
            sr.raise_for_status()
            matches = sr.json().get("seriess") or []
            if not matches:
                return {"ok": False, "query": q, "error": f"No FRED series matched '{q}'."}
            series_id = matches[0]["id"]
            series_title = matches[0].get("title") or series_id

        obs_r = httpx.get(
            "https://api.stlouisfed.org/fred/series/observations",
            params={
                "series_id": series_id,
                "api_key": api_key,
                "file_type": "json",
                "sort_order": "desc",
                "limit": min(max(1, limit), 24),
            },
            timeout=12.0,
        )
        obs_r.raise_for_status()
        obs = [
            {"date": o.get("date"), "value": o.get("value")}
            for o in (obs_r.json().get("observations") or [])
            if o.get("value") not in (None, ".")
        ]
        return {"ok": True, "series_id": series_id, "title": series_title, "latest_observations": obs}
    except Exception as exc:
        return {"ok": False, "query": q, "error": str(exc)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rage-tools", description="RAGE Code Deterministic Toolbelt")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # packet
    p_pkt = sub.add_parser("packet", help="Route, browse, search, or load archetype packets")
    pkt_sub = p_pkt.add_subparsers(dest="pkt_cmd", required=True)

    p_route = pkt_sub.add_parser("route", help="Deterministically route a prompt to top packet matches")
    p_route.add_argument("prompt", nargs="+")
    p_route.add_argument("--workspace", default="")
    p_route.add_argument("--top-k", type=int, default=3)

    p_tree = pkt_sub.add_parser("tree", help="Browse the hierarchical packet tree")
    p_tree.add_argument("prefix", nargs="?", default="")

    p_psearch = pkt_sub.add_parser("search", help="Search all packets by topic/keyword")
    p_psearch.add_argument("query", nargs="+")
    p_psearch.add_argument("--limit", type=int, default=8)

    p_load = pkt_sub.add_parser("load", help="Hydrate one or more packets + workspace context pullers")
    p_load.add_argument("ids", nargs="+")
    p_load.add_argument("--workspace", default="")

    # solve
    p_solve = sub.add_parser("solve", help="Run Python with pint, sympy, scipy, numpy, pandas, duckdb")
    p_solve.add_argument("-c", "--code", default="")
    p_solve.add_argument("-f", "--file", default="")
    p_solve.add_argument("--timeout", type=int, default=30)

    # search
    p_search = sub.add_parser("search", help="Live web search")
    p_search.add_argument("query", nargs="+")
    p_search.add_argument("--max", type=int, default=6)

    # fetch
    p_fetch = sub.add_parser("fetch", help="Fetch and extract readable text from a URL")
    p_fetch.add_argument("url")
    p_fetch.add_argument("--max-chars", type=int, default=6000)

    # stock
    p_stock = sub.add_parser("stock", help="Live stock quote, valuation ratios & financials (yfinance)")
    p_stock.add_argument("ticker")
    p_stock.add_argument("--detail", choices=["summary", "full", "financials"], default="summary")

    # browser
    p_browser = sub.add_parser("browser", help="Drive headless Chromium via Playwright")
    p_browser.add_argument("url")
    p_browser.add_argument("--js", default=None)
    p_browser.add_argument("--click", default=None)
    p_browser.add_argument("--fill", action="append", default=[])
    p_browser.add_argument("--wait-ms", type=int, default=1200)
    p_browser.add_argument("--screenshot", default=None)
    p_browser.add_argument("--max-chars", type=int, default=6000)

    args = parser.parse_args(argv)

    if args.cmd == "packet":
        if args.pkt_cmd == "route":
            res = route_packets(" ".join(args.prompt), workspace=args.workspace or None, top_k=args.top_k)
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0
        if args.pkt_cmd == "tree":
            print(browse_packet_tree(args.prefix))
            return 0
        if args.pkt_cmd == "search":
            res = search_packets(" ".join(args.query), limit=args.limit)
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0
        if args.pkt_cmd == "load":
            res = hydrate_packets(args.ids, workspace=args.workspace or None)
            # Pretty readable Markdown output so Qwen consumes it with minimal tokens
            for pkt in res["loaded"]:
                print(f"=== PACKET: {pkt['id']} (v{pkt['version']}) — {pkt['title']} ===")
                print(f"Recommended tools: {', '.join(pkt.get('tools') or [])} | Thinking: {pkt.get('thinking_level')}")
                print()
                print(pkt["body"])
                print()
            if res["pulled_context"]:
                print("=== DETERMINISTICALLY PULLED WORKSPACE CONTEXT ===")
                for k, v in res["pulled_context"].items():
                    print(f"\n[{k}]\n{v}")
            if res["missing"]:
                print(f"\n[Missing packets: {', '.join(res['missing'])} — run `rage-tools packet tree` to see valid IDs]")
            return 0 if res["loaded"] else 1

    if args.cmd == "solve":
        if args.file:
            code = Path(args.file).read_text(encoding="utf-8")
        elif args.code:
            code = args.code
        else:
            code = sys.stdin.read()
        res = run_python_solver(code, timeout_sec=args.timeout)
        if res["stdout"]:
            print(res["stdout"], end="" if res["stdout"].endswith("\n") else "\n")
        if res["stderr"]:
            print("STDERR:\n" + res["stderr"], file=sys.stderr)
        return 0 if res["ok"] else 1

    if args.cmd == "search":
        res = run_web_search(" ".join(args.query), max_results=args.max)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("ok") else 1

    if args.cmd == "fetch":
        res = run_web_fetch(args.url, max_chars=args.max_chars)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("ok") else 1

    if args.cmd == "stock":
        res = run_stock_lookup(args.ticker, detail=args.detail)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("ok") else 1

    if args.cmd == "browser":
        res = run_browser_action(
            args.url,
            js=args.js,
            click=args.click,
            fills=args.fill,
            wait_ms=args.wait_ms,
            screenshot=args.screenshot,
            max_chars=args.max_chars,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("ok") else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
