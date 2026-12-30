---
name: rage-code
description: Run RAGE Code (Fast single-shot, Auto Concurrent Routing Cascade, or Deep) on a local folder.
---

# RAGE Code

Works in one local folder using copy-on-write clones (no Docker required), sandboxed commands, and optional ZDR multi-model routing.

```bash
RAGE_FOLDER/rage "<absolute folder>" "<what to do>" --mode auto
```

- `--mode fast`: single-shot Muse Ember 1.1 (`high`) with hardware scanner, `auto_profile`, `smart_read`, and loop guard.
- `--mode auto`: Concurrent Routing Cascade (`t=0` Ember + 0.8s classifier + tiny fast-exit + diverse W2 + read-only judge + 1-shot W3 on proven `NEITHER`; leaves folder untouched on `ALL_FAILED`).
- `--frontier-rescue`: with `--mode auto`, uses Opus 5.6 for W3 only if `NEITHER` is proven.
- `--mode deep`: two Ember runs in separate copies + high judge.
- `--read-only`: look and report; folder cannot be changed.
- `--private`: enforce `RAGE_PRIVATE_ONLY=1` (`APPROVED_OPENROUTER_HOSTS` only).
- Local model + API tools: `RAGE_FOLDER/rage-local-model` and `RAGE_FOLDER/rage-tools` (`packet`, `solve`, `search`, `fetch`, `stock`, `browser`; plus Python helpers for Wolfram Alpha, OpenAlex, FRED, and SEC EDGAR).

Always tell the agent: "Do not commit, push, deploy, or touch any live service or database."
Never run parallel modes (`auto`, `deep`, `max`, `ragemax`) on tasks with external side effects.
