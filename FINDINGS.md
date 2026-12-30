# RAGE Code — Lab Notes, Regression Leads & Handoff

> **AI-compiled summary:** This document was drafted with AI assistance directly from Jake Buscher's experiment logs and review sessions (Claude and Gemini). This is a small, low-scale side project — **not** an official benchmark submission. Treat every number as preliminary lab notes and a handoff of ideas to test, refute, or build on.

---

## 1. Preliminary Headline Results (with Honest Caveats)

- **Daily tiny fast-exit (`--mode auto`):** Trivial 1-line typo smoke test exited solo via Ember in **`5.4s`, 3 steps, `$0.000262`** (skipped W2 and judge).
- **Real TypeScript/React app cascade test (58-file Vitest suite, blind replay):**
  - Writer A (`Ember 1.1`): `142.8s`, `56` steps, `$0.0252` (promoted non-today drafts too loosely).
  - Writer B (`Mistral 5 Nano`): `268.2s`, `61` steps, `$0.0716` (slower and `2.8×` pricier than Ember on TS/React; left a 1-tick async stale-ID race).
  - Judge (`Mistral 5 Flash`): `220.3s`, `27` steps, `$0.0751` — wrote a live Node audit script, caught **both** issues, and triggered `patch_closest`.
  - Writer C (`DeepSeek V4.1 Flash`, ZDR `river`/`deepinfra/fp8`): `182.5s`, `34` steps, `$0.0196` — fixed both issues cleanly.
  - Final Judge (`Mistral 5 Flash`): `62.8s` — picked `C` (`tsc` clean, `546/546` unit tests passing). Total: `12.7 min`, `$0.20`.
- **Single-model `v3.8` (`auto_profile`) ablations:**
  - **Ember 1.1 (`high`) unseen Python holdout (6 repos):** faster on `6/6` repos vs base (`-18%` median wall, `-37%` max context, `-26%` cost).
  - **Mistral 5 Nano (`ergo` profile):** `14/14` across our unseen + flippable Python repos (`92s` median wall, `-18.2%` cost).
  - **DeepSeek V4.1 Flash (`high`, `deepinfra/fp8`):** Strict paired audit across 14 runs tied old vs new **`7–7`** at `~14%` faster and `~15%` cheaper. On a separate 8-task stress subset of Harness Leaderboard questions, reruns flipped `5/8 → 7/8` (caveat: mixing reruns with older runs overstates headline scores — rely on the paired comparison!).
- **Differential judge calibration:**
  - 64 saved pairs (23 questions): `high` judge was **`77%` right** vs `max` **`80%` right** at `1.8×` longer runtime.
  - Upgraded `deep_v2` read-only judge (source-first diff, `chmod -R a-w`, `PYTHONDONTWRITEBYTECODE=1`): median wall dropped **`919s → 222s`** (`4.1×` faster).
- **Honest caveats:**
  - Small sample sizes everywhere; variance is huge on pass/fail coding benchmarks.
  - Docker benchmark wall times on Apple Silicon include heavy x86 emulation overhead (60–70% of wall time on some tasks).
  - Frontier models (e.g., Opus 5.6) still solve more of the hardest novel problems; `--frontier-rescue` exists for that reason.
  - One earlier benchmark run looked up public copies online — always scan transcripts when quoting any benchmark number.

---

## 2. How to Do Harness Research Faster (Scientific Lessons)

Two lessons saved us far more time and money than any single prompt tweak:

1. **Watch the mechanism, not just pass/fail statistics.**
   - Pass/fail on a 20-task panel is noisy: even a real `+10 pt` lift only shows `+3` tasks ~41% of the time, and zero lift shows `+3` tasks ~15% of the time.
   - Deterministic harness features don't need 50 trials to check whether they work. Inspect the logs directly:
     - `smart_read` cut giant un-ranged reads `5 → 0` and `read_file` tokens `-21%`.
     - `fail_note` fired **`0` times** across 12 runs → drop immediately.
     - `no_echo_reasoning` caused immediate turn-by-turn amnesia (`3.6–8.0×` thinking tokens) on the very first 2 tasks → kill early.
     - Our SSE repetition-loop guard caught a real `1.53M`-char runaway loop at char `14,000` (`0.9%` of the waste).
   - Save expensive multi-run statistical tests strictly for noisy model behavior and final end-to-end validation.

2. **Use multivariate regression to generate leads, then validate on held-out data — don't worship p-values.**
   - When scanning dozens or hundreds of harness variables at once (prompts, tools, truncation, thinking effort, timeouts), strict multiple-comparison corrections push p-value thresholds so low that real effects vanish — while uncorrected p-values drown you in false positives.
   - Practical workflow: run multivariate regression / mining on a **discovery slice** of the data to surface plausible leads, keep a **sealed holdout slice** completely untouched, and test the best leads individually (or stacked) **once** on the holdout.

---

## 3. Multivariate Regression & Leaderboard Mining Leads (117K Runs, 25 Harnesses)

From our blind analysis of public Harness Leaderboard logs (117K runs, 25 harnesses, 7,985 matched same-harness/model/task pairs with 20% of tasks sealed and opened once):

- **Prompt length:** Each doubling of prompt length correlated with **`-1.4 pts` accuracy** (`0.5–2.3`, tools held constant).
- **Prompt wording groups:** Once length was held constant, **no wording category** ("keep going", "verify", "be brief", "small changes", tone) proved out for accuracy, speed, or tokens. (Association ≠ causation; shorter prompts beat bloated ones.)
- **Tool count & types:** Tool count had **no link to accuracy** (`+0.3 pts` per doubling, `-0.7` to `+1.2`). `shell`/`edit`/`read` accounted for **`92%`** of calls; subagents appeared in only `1.4%`. Harnesses offering background-job tools used `~41%` more tokens even on runs that never used them (marker of a heavier harness, not the tool itself).
- **Matched pass/fail mining (27 behaviors, sealed 20% holdout):**
  - Only *"winning runs finish before the time limit"* confirmed clearly.
  - None of the 27 behaviors proved out alone. All 27 **stacked** picked the winner **`53.2%`** on the sealed holdout (corrected `p = 0.07` — suggestive, not confirmed).
  - Best single lean: **model writes its own check** (`+5` to `+7 pts`).
  - A 595-term all-factor equation predicted nothing on unseen harnesses (textbook overfitting).
- **Multi-model & diversity ceilings (perfect picker):**
  - Second try by a **different, similarly strong model:** **`+18.7 pts`** (repo tasks) / **`+14.6 pts`** (Terminal-Bench 2.1).
  - Second try by the **same model:** **`+15.3 pts`** / **`+12.0 pts`**.
  - A `5–20 pt` weaker second model adds no more than a rerun; `>20 pts` weaker is worse.
  - Harness diversity alone adds only **`+1.2 pts`** (`0.9–1.4`) at equal strength.
- **Can runtime/tokens predict single-run failure?** No — AUC **`0.42–0.50`** on our single runs (59% of failures finished *faster* than median).

---

## 4. What We're Pretty Sure Works

- **Get out of the model's way — remove arbitrary timeouts and hard caps.** Our `v3.4.1` 120s kill wrapper terminated healthy long jobs (including a model's own `timeout 1200 ... | tee log`), directly costing passes.
- **Machine hardware/resource scanning (`hw_match` / `hw_cmake`):** Detect actual CPU/RAM limits and match parallelism cleanly.
- **Per-model behavioral profiles (`auto_profile`):** Behavioral switches are *not* universal. `edit_echo` and `search_short` cut Ember cost `-37%` and max context `-27%`, yet *hurt* DeepSeek (`+59%` median wall, failed tools `4 → 9`).
- **Focused ergonomics:** `smart_read` (head + structural outline + tail on giant un-ranged reads), `collapse_cr` (strip `\r` progress bar spam), `normalize_tool_args` (accept common aliases from other harnesses).
- **Batched image eviction:** Past 2 MB of screenshots, swap older images for filenames (re-openable): **`203s → 69s`** on a 24-image sequence at identical accuracy/cost.
- **SSE streaming repetition-loop guard:** Zero cap on genuine reasoning; aborts identical repeating blocks (`120+` chars × `8`) and retries cleanly.
- **Provider cache-rate routing (ZDR):** Pinning DeepSeek ZDR to `river` → `deepinfra/fp8` instead of default `Wafer` cut cache-read rates **`4.3×–7.5×`**.
- **Read-only differential judge + `patch_closest` vs `fresh_writer`:** When both writers fail a large working diff (`>10KB` or `>4` src files), patching the closest attempt was **`7.1×` faster and `10.8×` cheaper** than starting blank-slate (`158s / $0.009` vs `1,122s / $0.099` on `sqlfmt`).
- **External API connectors for local models (`rage-tools`):** Arming smaller local models with deterministic live APIs (**Brave Search**, **Wolfram Alpha**, **OpenAlex**, **FRED**, **SEC EDGAR**, **yfinance**, sandboxed scientific Python) raises both accuracy and speed vs making them guess or scrape manually.

---

## 5. False Starts & What Didn't Work

- **Dropping reasoning replay (`no_echo_reasoning`):** Returned HTTP 200 and kept `90%+` KV cache, yet caused severe turn-by-turn amnesia (`2.2–3.3×` slower, `3.6–8.0×` more thinking tokens) on *both* DeepSeek and Ember.
- **Arbitrary shell timeouts & step caps:** Repeatedly bit us on real builds/training runs without meaningful upside.
- **Merging/splicing two candidate patches:** Across 22 merges, only `2` beat the better input build while **`7` got worse** (13 tied). Picking whole candidates beats splicing.
- **Using a fast writer (Ember) as judge:** Scored **`1/4 (25%)`** on hard split pairs vs `4/4` for DeepSeek/Mistral 5 Flash (`13.2` avg steps — too shallow).
- **Generic self-check / `fail_note` / predict-first nudges:** `fail_note` never fired on real runs; Haiku predict-first (`18+18` runs) showed zero lift.
- **Early-stopping on a self-written test suite:** In 8 test-first trials, 5 answers scored 100% on the agent's own pre-written suite — and **`3` of those `5` failed the real grader**.
- **Relying on wall time or tokens to trigger retries:** Single-run failures were often *faster* than passes (`AUC 0.42–0.50`).

---

## 6. What We're Still Unsure About

- **`NEITHER` zeal / hyper-literal judging:** On our real TypeScript/React test, Mistral 5 Flash took the casual word *"today's"* literally and rejected both a `2999-01-01` draft and the test fixture's `2026-12-18` date. Calibration over 20–30+ real `routing_log.jsonl` runs is still needed.
- **Language-specific writer routing:** Mistral 5 Nano crushed Python repos (`92s` median), yet ran slower and `2.8×` pricier than Ember on TypeScript/React.
- **`frontend_ui` and `business_ops` routes:** Very few empirical reps compared with Python SWE and systems tasks.
- **`max` / `ragemax` tiers:** Defined, untested on real tasks.

---

## 7. Open Avenues to Explore (Steal These Ideas!)

- **Active / meta-harness self-configuration:** Let the model inspect the task and toggle its own switches, image resolution, context strategy, and tool profile mid-run.
- **Plugging frontier models into targeted slots:** Keep cheap fast models for 90% of turns; invoke frontier models only on proven `NEITHER`, hard planning, or verification.
- **Self-honing router from `routing_log.jsonl`:** Adapt W1/W2/judge choices per domain (and language!) from real outcomes.
- **Cutting serial turn count on DeepSeek:** `FreeHand`-style single-bash tool + `prime-agent`-style persistent REPL/Python session to attack the ~2× thinking-time gap on multi-step SWE tasks.
- **Overlapping / streaming judge:** Let the judge start auditing W1 as soon as W1 finishes instead of waiting idly for a slower W2.
- **Tuning cascade knobs:** `NEITHER` proof threshold, `patch_closest` byte/file cutoffs, live churn escalation thresholds, and `deepseek-harness`-style advisory `[3, 5, 8]` repeat-tool reminders (skipping job polling).
- **Broader API connectors for local models:** More zero-key/low-cost deterministic tool plugins (`rage-tools` pattern).
