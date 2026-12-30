"""Persistent Per-Session Playwright Browser & Professional Document Reader.

Tools for:
- Agentic SaaS & Browser QA workflows (AutomationBench-AA v1.5 / LiveBench Browser Use):
  persistent Chromium session across turns, ref-numbered interactive DOM elements,
  click/fill/press/select/scroll/eval actions, console/page-error capture, IndexedDB &
  localStorage inspection, and compressed vision screenshots for multimodal models.
- Professional Document Reasoning (GDP.pdf v1.1 / AA-Briefcase v1.1):
  clean page-numbered PDF text + optional page image rendering (`pymupdf`/`pypdf`),
  Word (`.docx`) paragraphs & tables, and Excel (`.xlsx`) sheets.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any

from .local_tools import _find_cached_chromium

# JavaScript injected on snapshot/goto/act to tag visible interactive elements with stable
# `data-studio-ref` attributes so the model can act cleanly by ref number or CSS selector.
_SNAPSHOT_JS = r"""
() => {
  const prev = document.querySelectorAll('[data-studio-ref]');
  for (const el of prev) el.removeAttribute('data-studio-ref');

  const isVisible = (el) => {
    const r = el.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) return false;
    const cs = window.getComputedStyle(el);
    return cs.display !== 'none' && cs.visibility !== 'hidden' && cs.opacity !== '0';
  };

  const candidates = Array.from(document.querySelectorAll(
    'button, a[href], input, select, textarea, [role="button"], [role="tab"], [role="menuitem"], [role="checkbox"], [role="switch"], [contenteditable="true"]'
  ));

  const elements = [];
  let ref = 1;
  for (const el of candidates) {
    if (!isVisible(el)) continue;
    if (elements.length >= 50) break;
    el.setAttribute('data-studio-ref', String(ref));
    const tag = el.tagName.toLowerCase();
    const role = el.getAttribute('role') || '';
    const aria = el.getAttribute('aria-label') || '';
    const text = (el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim().slice(0, 90);
    const placeholder = el.getAttribute('placeholder') || '';
    const type = el.getAttribute('type') || '';
    const id = el.id || '';
    const disabled = Boolean(el.disabled || el.getAttribute('aria-disabled') === 'true');
    const item = { ref, tag };
    if (id) item.id = id;
    if (role) item.role = role;
    if (type) item.type = type;
    if (text) item.text = text;
    if (aria && aria !== text) item.aria = aria.slice(0, 80);
    if (placeholder) item.placeholder = placeholder.slice(0, 60);
    if (tag === 'input' || tag === 'textarea' || tag === 'select') {
      const val = type === 'password' ? (el.value ? '***' : '') : String(el.value || '').slice(0, 60);
      if (val) item.value = val;
    }
    if (disabled) item.disabled = true;
    elements.push(item);
    ref += 1;
  }

  const headings = Array.from(document.querySelectorAll('h1, h2, h3, [role="heading"]'))
    .filter(isVisible)
    .slice(0, 12)
    .map(h => (h.innerText || '').replace(/\s+/g, ' ').trim().slice(0, 100))
    .filter(Boolean);

  const visibleText = (document.body ? document.body.innerText : '')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
    .slice(0, 2600);

  let lsKeys = [];
  try { lsKeys = Object.keys(window.localStorage || {}).slice(0, 25); } catch {}

  return {
    url: window.location.href,
    title: document.title || '',
    headings,
    interactive_elements: elements,
    visible_text: visibleText,
    local_storage_keys: lsKeys,
  };
}
"""


def _bytes_to_data_url(img_bytes: bytes, mime: str = "image/jpeg") -> str:
    b64 = base64.b64encode(img_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


class PersistentBrowserSession:
    """Lazy, per-turn headless Chromium session for interactive SaaS/UI QA."""

    def __init__(self) -> None:
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self.console_errors: list[str] = []
        self.page_errors: list[str] = []
        self.failed_requests: list[str] = []

    async def _ensure_page(self) -> Any:
        if self._page is not None:
            return self._page
        from playwright.async_api import async_playwright

        self._pw = await async_playwright().start()
        launch_kwargs: dict[str, Any] = {"headless": True}
        cached = _find_cached_chromium()
        if cached:
            launch_kwargs["executable_path"] = cached
        self._browser = await self._pw.chromium.launch(**launch_kwargs)
        self._context = await self._browser.new_context(
            viewport={"width": 1280, "height": 840},
            permissions=["geolocation"],
            service_workers="block",
        )
        self._page = await self._context.new_page()
        self._page.on(
            "console",
            lambda msg: self.console_errors.append(f"[{msg.type}] {msg.text[:240]}")
            if msg.type in ("error", "warning")
            else None,
        )
        self._page.on(
            "pageerror",
            lambda exc: self.page_errors.append(str(exc)[:300]),
        )
        self._page.on(
            "response",
            lambda resp: self.failed_requests.append(
                f"{resp.request.method} {resp.url[:180]} -> HTTP {resp.status}"
            )
            if resp.status >= 400 and not resp.url.endswith("/favicon.ico")
            else None,
        )
        self._page.on(
            "requestfailed",
            lambda req: self.failed_requests.append(
                f"{req.method} {req.url[:180]} -> FAILED ({req.failure or 'network error'})"
            )
            if not req.url.endswith("/favicon.ico")
            else None,
        )
        return self._page

    async def _capture_state(self, *, include_screenshot: bool = False, full_page: bool = False) -> tuple[dict[str, Any], str | None]:
        page = await self._ensure_page()
        snap = await page.evaluate(_SNAPSHOT_JS)
        # Keep rolling error lists compact
        snap["console_errors"] = self.console_errors[-15:]
        snap["page_errors"] = self.page_errors[-15:]
        if self.failed_requests:
            snap["failed_requests"] = self.failed_requests[-15:]
        img_url: str | None = None
        if include_screenshot:
            jpg = await page.screenshot(full_page=full_page, type="jpeg", quality=75)
            img_url = _bytes_to_data_url(jpg, "image/jpeg")
            snap["screenshot_attached"] = True
        return snap, img_url

    async def goto(self, url: str, wait_until: str = "domcontentloaded", include_screenshot: bool = False) -> tuple[bool, str, str | None]:
        try:
            page = await self._ensure_page()
            wu = wait_until if wait_until in ("domcontentloaded", "load", "networkidle", "commit") else "domcontentloaded"
            await page.goto(url, wait_until=wu, timeout=25000)
            await page.wait_for_timeout(450)
            snap, img_url = await self._capture_state(include_screenshot=include_screenshot)
            return True, json.dumps(snap, indent=2, ensure_ascii=False)[:10000], img_url
        except Exception as exc:
            return False, f"browser_goto failed ({url}): {exc}", None

    async def _run_one_action(
        self,
        page: Any,
        act_name: str,
        *,
        ref: int | None = None,
        selector: str | None = None,
        value: str | None = None,
        js: str | None = None,
        wait_ms: int = 400,
    ) -> Any:
        target_sel = f'[data-studio-ref="{int(ref)}"]' if ref is not None else (selector or "").strip()
        eval_out: Any = None
        if act_name == "click":
            if not target_sel:
                raise ValueError("click requires `ref` or `selector`.")
            await page.locator(target_sel).first.click(timeout=10000)
        elif act_name in ("fill", "type"):
            if not target_sel:
                raise ValueError(f"{act_name} requires `ref` or `selector`.")
            loc = page.locator(target_sel).first
            if act_name == "fill":
                await loc.fill(str(value or ""), timeout=10000)
            else:
                await loc.type(str(value or ""), timeout=10000)
        elif act_name == "press":
            key = str(value or "Enter")
            if target_sel:
                await page.locator(target_sel).first.press(key, timeout=10000)
            else:
                await page.keyboard.press(key)
        elif act_name == "select":
            if not target_sel:
                raise ValueError("select requires `ref` or `selector`.")
            await page.locator(target_sel).first.select_option(str(value or ""), timeout=10000)
        elif act_name == "check":
            if not target_sel:
                raise ValueError("check requires `ref` or `selector`.")
            await page.locator(target_sel).first.check(timeout=10000)
        elif act_name == "hover":
            if not target_sel:
                raise ValueError("hover requires `ref` or `selector`.")
            await page.locator(target_sel).first.hover(timeout=10000)
        elif act_name == "scroll":
            dy = int(value) if (value and str(value).lstrip("-").isdigit()) else 600
            await page.evaluate(f"window.scrollBy(0, {dy})")
        elif act_name == "wait":
            await page.wait_for_timeout(min(max(100, int(wait_ms or 500)), 8000))
        elif act_name == "back":
            await page.go_back(timeout=10000)
        elif act_name == "reload":
            await page.reload(wait_until="domcontentloaded", timeout=15000)
        elif act_name == "eval":
            if not js:
                raise ValueError("eval requires `js`.")
            eval_out = await page.evaluate(js)
        else:
            raise ValueError(
                f"Unknown browser_act action: '{act_name}'. Use click/fill/type/press/select/check/hover/scroll/wait/back/reload/eval."
            )
        return eval_out

    async def _error_with_fresh_refs(self, msg: str) -> str:
        """Self-healing error: attach fresh interactive_elements so stale refs recover in 1 turn."""
        try:
            snap, _ = await self._capture_state(include_screenshot=False)
            els = (snap.get("interactive_elements") or [])[:25]
            return f"{msg}\nCurrent URL: {snap.get('url', '')}\nRefreshed interactive_elements: {json.dumps(els, ensure_ascii=False)[:3000]}"
        except Exception:
            return msg

    async def act(
        self,
        action: str = "",
        *,
        ref: int | None = None,
        selector: str | None = None,
        value: str | None = None,
        js: str | None = None,
        wait_ms: int = 400,
        include_screenshot: bool = False,
        actions: list[dict[str, Any]] | None = None,
    ) -> tuple[bool, str, str | None]:
        if self._page is None:
            return False, "No active browser page yet. Call `browser_goto(url)` first.", None
        page = self._page

        steps: list[dict[str, Any]] = []
        if actions and isinstance(actions, list):
            steps = [s for s in actions[:12] if isinstance(s, dict)]
        elif action:
            steps = [
                {
                    "action": action,
                    "ref": ref,
                    "selector": selector,
                    "value": value,
                    "js": js,
                    "wait_ms": wait_ms,
                }
            ]
        if not steps:
            return False, "browser_act requires `action` or a non-empty `actions` list.", None

        eval_outputs: list[Any] = []
        completed = 0
        for idx, step in enumerate(steps):
            act_name = str(step.get("action") or "").strip().lower()
            s_ref_raw = step.get("ref")
            s_ref = int(s_ref_raw) if s_ref_raw is not None and str(s_ref_raw).isdigit() else None
            s_sel = str(step.get("selector") or "") or None
            s_val = str(step.get("value")) if step.get("value") is not None else None
            s_js = str(step.get("js") or "") or None
            is_last = idx == len(steps) - 1
            s_wait = int(step.get("wait_ms") if step.get("wait_ms") is not None else (wait_ms if is_last else 120))
            try:
                ev = await self._run_one_action(
                    page,
                    act_name,
                    ref=s_ref,
                    selector=s_sel,
                    value=s_val,
                    js=s_js,
                    wait_ms=s_wait,
                )
                if ev is not None:
                    eval_outputs.append(ev)
                completed += 1
                if act_name != "wait":
                    await page.wait_for_timeout(min(max(50, s_wait), 5000))
            except Exception as exc:
                err_txt = await self._error_with_fresh_refs(
                    f"browser_act failed at step {idx + 1}/{len(steps)} ({act_name}, {completed} completed): {exc}"
                )
                return False, err_txt, None

        try:
            snap, img_url = await self._capture_state(include_screenshot=include_screenshot)
            if len(steps) > 1:
                snap["actions_completed"] = completed
            if eval_outputs:
                snap["eval_result"] = eval_outputs[-1] if len(eval_outputs) == 1 else eval_outputs
            return True, json.dumps(snap, indent=2, ensure_ascii=False)[:10000], img_url
        except Exception as exc:
            return False, f"browser_act post-capture failed: {exc}", None

    async def snapshot(self, *, include_screenshot: bool = False, full_page: bool = False) -> tuple[bool, str, str | None]:
        if self._page is None:
            return False, "No active browser page yet. Call `browser_goto(url)` first.", None
        try:
            snap, img_url = await self._capture_state(include_screenshot=include_screenshot, full_page=full_page)
            # Also report IndexedDB database names when supported (useful for offline-first SaaS apps)
            try:
                idb_names = await self._page.evaluate(
                    "async () => indexedDB.databases ? (await indexedDB.databases()).map(d => d.name).filter(Boolean) : []"
                )
                snap["indexeddb_databases"] = idb_names
            except Exception:
                pass
            return True, json.dumps(snap, indent=2, ensure_ascii=False)[:10000], img_url
        except Exception as exc:
            return False, f"browser_snapshot failed: {exc}", None

    async def aclose(self) -> None:
        for obj, meth in ((self._context, "close"), (self._browser, "close"), (self._pw, "stop")):
            if obj is not None:
                try:
                    await getattr(obj, meth)()
                except Exception:
                    pass
        self._page = None
        self._context = None
        self._browser = None
        self._pw = None


def read_document_file(
    path_str: str,
    *,
    workspace: str | None = None,
    pages: str | None = None,
    render_page: int | None = None,
    render_pages: list[int] | None = None,
    max_chars: int = 11000,
) -> tuple[bool, str, str | list[str] | None]:
    """Read a professional document (`.pdf`, `.docx`, `.xlsx`, `.csv`) cleanly.

    For PDFs, supports page ranges like `'1-5'` or `'2,4'` AND optional `render_page`
    or `render_pages` (up to 3 pages per call) to attach compressed JPEG images.
    """
    p = Path(path_str).expanduser()
    if not p.is_absolute() and workspace:
        p = (Path(workspace).expanduser().resolve() / p).resolve()
    else:
        p = p.resolve()
    if not p.is_file():
        return False, f"Document not found: {path_str}", None

    ext = p.suffix.lower()
    if ext == ".pdf":
        try:
            import pymupdf

            doc = pymupdf.open(str(p))
            total_pages = len(doc)
            page_nums: list[int] = []
            if pages:
                for part in str(pages).split(","):
                    part = part.strip()
                    if "-" in part:
                        a, b = part.split("-", 1)
                        lo, hi = max(1, int(a)), min(total_pages, int(b))
                        page_nums.extend(range(lo, hi + 1))
                    elif part.isdigit():
                        n = int(part)
                        if 1 <= n <= total_pages:
                            page_nums.append(n)
            if not page_nums:
                page_nums = list(range(1, min(total_pages, 12) + 1))

            chunks = [f"=== PDF: {p.name} ({total_pages} pages; showing {page_nums}) ==="]
            low_text_pages: list[int] = []
            for pn in page_nums:
                txt = doc[pn - 1].get_text("text").strip()
                if len(txt) < 25:
                    low_text_pages.append(pn)
                    chunks.append(
                        f"\n--- Page {pn} ---\n{txt or '(no selectable text)'}\n"
                        f"[Hint: Page {pn} has little/no selectable text (likely scanned/image/stamp) — pass render_pages=[{pn}] to inspect visually.]"
                    )
                else:
                    chunks.append(f"\n--- Page {pn} ---\n{txt}")

            req_renders: list[int] = []
            if render_pages and isinstance(render_pages, list):
                for rp in render_pages:
                    if str(rp).isdigit() and 1 <= int(rp) <= total_pages and int(rp) not in req_renders:
                        req_renders.append(int(rp))
            if render_page is not None and 1 <= int(render_page) <= total_pages and int(render_page) not in req_renders:
                req_renders.insert(0, int(render_page))
            req_renders = req_renders[:3]

            rendered_urls: list[str] = []
            for rp in req_renders:
                pix = doc[rp - 1].get_pixmap(dpi=130)
                rendered_urls.append(_bytes_to_data_url(pix.tobytes("jpeg", jpg_quality=75), "image/jpeg"))
                chunks.append(f"\n[Rendered image attached for Page {rp}]")

            if (render_page is not None or render_pages) and not rendered_urls:
                chunks.append(f"\n[Hint: requested render page out of range — valid pages are 1..{total_pages}]")

            doc.close()
            img_out: str | list[str] | None = (
                None if not rendered_urls else (rendered_urls[0] if len(rendered_urls) == 1 else rendered_urls)
            )
            return True, "\n".join(chunks)[:max_chars], img_out
        except Exception as exc:
            return False, f"PDF read error ({p.name}): {exc}", None

    if ext == ".docx":
        try:
            import docx

            d = docx.Document(str(p))
            out = [f"=== DOCX: {p.name} ==="]
            for para in d.paragraphs:
                t = para.text.strip()
                if t:
                    out.append(t)
            for ti, tbl in enumerate(d.tables[:15], 1):
                out.append(f"\n--- Table {ti} ---")
                for row in tbl.rows[:40]:
                    out.append(" | ".join(c.text.strip().replace("\n", " ") for c in row.cells))
            return True, "\n".join(out)[:max_chars], None
        except Exception as exc:
            return False, f"DOCX read error ({p.name}): {exc}", None

    if ext in (".xlsx", ".xlsm"):
        try:
            import openpyxl

            wb = openpyxl.load_workbook(str(p), data_only=True, read_only=True)
            out = [f"=== XLSX: {p.name} (sheets: {', '.join(wb.sheetnames)}) ==="]
            for sname in wb.sheetnames[:8]:
                ws = wb[sname]
                out.append(f"\n--- Sheet: {sname} ---")
                row_count = 0
                for row in ws.iter_rows(values_only=True):
                    if not any(v is not None for v in row):
                        continue
                    vals = ["" if v is None else str(v)[:80] for v in row[:20]]
                    out.append(" | ".join(vals))
                    row_count += 1
                    if row_count >= 50:
                        out.append("... (truncated at 50 non-empty rows)")
                        break
            wb.close()
            return True, "\n".join(out)[:max_chars], None
        except Exception as exc:
            return False, f"XLSX read error ({p.name}): {exc}", None

    return False, f"Unsupported document format '{ext}'. Supported: .pdf, .docx, .xlsx (use read_file for text/csv).", None
