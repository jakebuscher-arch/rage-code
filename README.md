# RAGE Code

An experimental, lightweight coding-agent harness and empirical lab handoff by **Jake Buscher**. Apache-2.0 licensed — use it, fork it, steal any piece that helps, just keep attribution in `NOTICE`.

> **Honest framing:** This is a low-effort, low-scale side project — not an official benchmark submission and not a commercial product. See [`FINDINGS.md`](FINDINGS.md) for the AI-compiled lab notes covering what worked, what backfired, our multivariate regression leads, and open avenues to test next.

## Three Ways to Run It

1. **Fast (`--mode fast`)** — Single-shot harness tuned for **Muse Ember 1.1** (`high`) with automatic per-model profiles (`auto_profile` for Ember, DeepSeek, Mistral, or any OpenRouter model), **machine hardware/resource scanning** (`hw_match` / `hw_cmake`), `smart_read`, batched image eviction, and an SSE repetition-loop guard.
2. **Auto Cascade (`--mode auto`)** — Concurrent Routing Cascade on local copy-on-write clones (APFS on macOS, `--reflink=auto` on Linux; zero Docker required):
   - Starts **Ember 1.1** at `t = 0s` alongside a ~0.8s conservative **Mistral 5 Nano** classifier.
   - Tiny surface edits (`obviously_tiny=True`, `<60s`, `<=15` steps, `<2` errors, `<=3` files) fast-exit solo with zero forced tests and zero judge cost.
   - Larger tasks launch a diverse second writer concurrently (**Mistral 5 Nano** for `code_swe` / `frontend_ui` / `business_ops` / `default`; **DeepSeek V4.1 Flash** on ZDR `river`/`deepinfra/fp8` for `systems_tb`).
   - Identical diffs skip judging. Otherwise a read-only 2-phase judge (**Mistral 5 Flash**, or **DeepSeek** for `systems_tb`) checks diffs and shared blind spots with proof-gated `NEITHER`.
   - On proven `NEITHER`, runs **at most 1** emergency Writer C (`patch_closest` for large diffs `>10KB` or `>4` source files, else `fresh_writer`). `--frontier-rescue` swaps Writer C to Opus 5.6 only when `NEITHER` is proven.
   - If all 3 fail proven checks, the original folder stays **untouched** and the closest copy path is preserved.
   - `--private` (or `RAGE_PRIVATE_ONLY=1`) locks strictly to approved ZDR hosts in `APPROVED_OPENROUTER_HOSTS`.
3. **Local Model + External API Connectors (`rage-local-model` & `rage-tools`)** — Run local LM Studio models with pluggable deterministic tools. Giving small local models direct access to live APIs (**Brave Search** / DuckDuckGo, **Wolfram Alpha**, **OpenAlex**, **FRED**, **SEC EDGAR**, **yfinance**, **web fetch**, **Playwright**, and a **sandboxed scientific Python solver**) noticeably improves both accuracy and speed.

## Quickstart (macOS / Linux / WSL)

```bash
git clone https://github.com/jakebuscher-arch/rage-code.git
cd rage-code
./install.sh                  # Core harness (Fast, Auto Cascade, Deep)
# Optional: ./install.sh --local-tools --claude
./rage --set-key              # Saves OpenRouter key to ~/.config/rage-code/config.json
./rage --check                # Verifies sandbox + key (free)
```

### Everyday Commands

```bash
# 1. Fast single-shot (Ember 1.1 default; preserves hardware scanner + auto_profile)
./rage /path/to/repo "Fix the failing parser edge case and run tests. Do not commit." --mode fast

# 2. Auto Concurrent Routing Cascade (ZDR hosts; fast-exit on tiny edits)
./rage /path/to/repo "Fix the bug in src/router.ts and verify." --mode auto

# 3. Auto + frontier rescue (Opus 5.6 only if both W1 and W2 fail a proven check)
./rage /path/to/repo "Refactor scheduler without breaking existing API." --mode auto --frontier-rescue

# 4. Read-only review or multi-run Ember tier
./rage /path/to/repo "Audit auth flow for race conditions" --mode fast --read-only
./rage /path/to/repo "Tricky change" --mode deep

# 5. Local LM Studio model + external API connectors
./rage-local-model --workspace /path/to/repo
./rage-tools search "python asyncio cancel scope"     # Brave if key set, else DuckDuckGo
./rage-tools fetch "https://example.com"
./rage-tools stock AAPL
# Python API helpers in rage_core.local_tools also cover Wolfram Alpha, OpenAlex, FRED, and SEC EDGAR.
```

Optional API keys for `rage-tools` go in `~/.config/rage-code/config.json`: `brave_api_key`, `wolfram_app_id`, `fred_api_key` (DuckDuckGo, OpenAlex, SEC EDGAR, and yfinance work with zero keys).

## Safety Notes

- Commands run inside macOS `sandbox-exec` or Linux `bubblewrap` (`bwrap`). Writes stay inside the target folder (or its isolated clone in `--mode auto` / `deep`).
- The sandbox does **not** block outbound internet access or hide `.env` files inside the target folder. Review diffs and run project tests before committing.
- Never use `--mode auto`, `deep`, `max`, or `ragemax` for tasks with external side effects (live DBs, deploys, emails).

## License

Apache License 2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
