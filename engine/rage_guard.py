"""Failure guards. Each acts once, when Ember says it is done, and only reports facts. Ember decides.

guard_recheck : shows the request again and asks for a last item-by-item look. One extra step.
guard_tests   : while Ember works, a second Ember that never sees the work writes a test from the request alone, in a copy
                of the untouched folder. At the end the harness runs it. All pass: finish at once. Any fail: Ember sees them.
"""
import asyncio, json, os, shlex, time
from pathlib import Path

import rage_switches as RS

WRITER = """You are in {copy}, a copy of a project taken before someone started on the request below. They are doing the work in the real folder; you write the test that will show whether they did it.

Write {check}, a shell script that is run from the real project folder when the work is finished. It may use other files you put in {dir}. Rules:
- One check for each thing the request states, using concrete inputs, including the edge cases its wording covers. Work out each expected result from the request alone.
- Test only what the request states. Where it leaves a choice open, accept every reasonable choice.
- Run every check even when an earlier one fails. For each failure print the words of the request it comes from, the input, the expected result and the actual result. Print nothing for a pass. Exit 0 only when all pass.
- Use paths relative to the folder it is run from. Change nothing in that folder, and finish within a minute.
Do not do the work yourself, and touch nothing outside {copy} and {dir}. Run the script here once: it should run cleanly and fail only where the work is not done yet.

THE REQUEST:
{task}"""

FAILED = """A separate test, written from your request alone by someone who has not seen your work, does not pass:

{out}

It is in {check} (run it from this folder). It can be wrong. Compare each point with the request: fix what is really missing, ignore what the request does not ask for, then finish."""

LOOSE = """A quick search of the input files found these loose ends. It only compares names, so some or all of them may not matter.

{items}

For each one, decide from the request whether it should change the result. If it should, fix that and nothing else. If it should not, leave your work exactly as it is. If nothing needs to change, reply OK and your last message stands."""

SMALL = """Try the finished work on data small enough to check by hand. This is for work that takes in data and has to be right on data you have not seen. If yours does not, reply OK and your last message stands.

1. In {dir}/small, make an input shaped like the real one, with 3 to 6 records. Change the values and the order, and include a case for each rule in the request that the real data may never trigger.
2. Before running anything, work out the right result for each record from the request, by hand, and write it down.
3. Run the finished work on it and compare.

Where they differ, either the work or your hand result is wrong, and the request decides which. Fix only what is wrong, and leave the real inputs and outputs correct. If everything matches, reply OK and your last message stands."""

PROVE = """Someone says the request below is finished. You are in a copy of their finished folder, so you can run anything here. Find where the work does not do what the request says. If the request points to documents (a policy, a spec, a schema), read them all first: their rules count as part of the request.

Report a problem only when you can prove it. For each one write {dir}/proof/1.json, 2.json and so on:
{{"quote": "the exact words it breaks, copied letter for letter from the request or from a document the request tells you to follow", "command": "a shell command, run from this folder, that exits 0 when those words are met and 1 when they are not", "shows": "the input, the result the words require, and the result you got"}}

- The command must run the work itself on a concrete input, finish within a minute and leave the folder as it was. Put longer checks in {dir}/proof and call them from the command.
- The required result must follow from the quoted words alone. If the request leaves it open, or its example does not cover your case, it is not a problem. Neither are style, wording, documentation or extra features.
- Try what the words cover and people forget: empty, zero, negative, very large, duplicated, out of order, wrong type, and every variant the request names.
- Do not fix anything. Finding nothing is a good result: write no file and stop.

THE REQUEST:
{task}"""

PROVED = """A second engineer tested the finished work. Each point below has a check that fails here, and the words it comes from.

{items}

They may still be reading the request wrong. For each one, first decide whether the quoted words really require that result. If they do, fix that and run the check again. If they do not settle it, keep your version. Change nothing else. If nothing needs to change, reply OK and your last message stands."""

RECHECK = """Before you finish, here is the request again:

{task}

Compare each thing it asks for with what is there now. Run something for any point you have not seen work. Fix what is missing, then finish."""


class CopyEnv:
    """The same environment, but every command starts in the copy."""

    def __init__(self, env, copy):
        self._e, self._c = env, copy

    async def exec(self, cmd, timeout_sec=None, **k):
        return await self._e.exec(f"cd {shlex.quote(self._c)} && {cmd}", timeout_sec=timeout_sec, **k)

    def __getattr__(self, k):
        return getattr(self._e, k)


class Guard:
    def __init__(self, agent, task, env, logs):
        self.agent, self.task, self.env, self.logs = agent, task, env, Path(str(logs))
        self.asked, self.job, self.t0, self.log = False, None, time.time(), {}
        self.dir = f"{RS.SCRATCH}/guard_{os.urandom(3).hex()}"
        self.copy, self.check = self.dir + "/copy", self.dir + "/check.sh"
        self.queue, self.final, self.calls, self.found = [k for k in ("loose_ends", "small_case", "proof") if k in RS.ON], None, None, None

    async def _loose(self, mode, **more):
        """Run rage_loose.py beside the project. Returns its output, or "" when Python is missing or anything goes wrong."""
        import rage_agent as A
        try:
            if mode == "list":
                await self.env.exec(f"mkdir -p {self.dir}", timeout_sec=None)
                pwd = ((await self.env.exec("pwd", timeout_sec=None)).stdout or "").strip()
                self.roots = [pwd] if RS.LOCAL else [pwd] + [r for r in A.extract_instruction_roots(self.task, pwd) if r != pwd]
                await A._write_container_bytes(self.env, self.dir + "/loose.py", (Path(__file__).parent / "rage_loose.py").read_bytes())
            await A._write_container_bytes(self.env, self.dir + "/spec.json", json.dumps({"roots": self.roots, "before": self.dir + "/before.json", **more}).encode())
            r = await self.env.exec(f"python3 -I {self.dir}/loose.py {mode} {self.dir}/spec.json", timeout_sec=None)
            return (r.stdout or "").strip()
        except Exception as e:
            self.log["loose_error"] = repr(e)[:300]
            return ""

    def _written(self):
        """Everything Ember wrote or ran, in full, from the saved replies (old steps may have left the conversation)."""
        out = []
        try:
            for l in (self.logs / "replies.jsonl").read_text().splitlines():
                for c in json.loads(l).get("tool_calls") or []:
                    try:
                        out += [str(v) for v in json.loads(c["function"]["arguments"]).values()]
                    except Exception:
                        out.append(str(c["function"].get("arguments")))
        except OSError:
            pass
        return "\n".join(out)

    async def _source(self, quote):
        """Where the quoted words come from: the request, or a document that was already there when Ember started. None if nowhere."""
        import rage_agent as A
        flat = lambda x: " ".join(str(x).split()).strip(" .\"'").lower()
        parts = [flat(y) for y in quote.replace("\u2026", "...").split("...") if flat(y)]
        if len(flat(quote)) < 8:
            return None
        if all(y in flat(self.task) for y in parts):
            return "The request"
        d, roots = self.dir, " ".join(shlex.quote(r) for r in getattr(self, "doc_roots", ["."]))
        await self.env.exec(f"mkdir -p {d}/q && rm -f {d}/q/*", timeout_sec=None)
        for i, y in enumerate(parts):
            await A._write_container_bytes(self.env, f"{d}/q/{i}", y.encode())
        r = await self.env.exec(f"find {roots} -type d \\( -name .git -o -name node_modules -o -name .venv \\) -prune -o -type f \\( " + " -o ".join(f"-iname '*.{x}'" for x in ("md", "markdown", "txt", "rst", "adoc", "html")) + f" \\) ! -newer {d}/start -print 2>/dev/null | while IFS= read -r f; do "
                                f"tr -s '[:space:]' ' ' < \"$f\" | tr A-Z a-z > {d}/doc; ok=1; for q in {d}/q/*; do grep -qF -f \"$q\" {d}/doc || {{ ok=0; break; }}; done; [ $ok = 1 ] && {{ echo \"$f\"; break; }}; done", timeout_sec=None)
        return (r.stdout or "").strip().split("\n")[0] or None

    async def _prove(self):
        """Another model tests the finished work in a copy. Only complaints that quote the request, or a document it came with, and have a check that fails twice, get through."""
        from harbor.models.agent.context import AgentContext
        import rage_agent as A
        d, t, sh = self.dir, time.time(), lambda c: self.env.exec(c, timeout_sec=None)
        r = await sh(f"mkdir -p {d}/proof && s=$(du -sk . 2>/dev/null | cut -f1) && [ \"$s\" -lt 500000 ] && cp -a . {d}/look && cp -a . {d}/clean && echo copied")
        if "copied" not in (r.stdout or ""):
            return None
        logs = self.logs / "proof"; logs.mkdir(parents=True, exist_ok=True)
        ctx, a = AgentContext(), type(self.agent)(logs_dir=logs, model_name=os.environ.get("RAGE_PROOF_MODEL") or self.agent._model_key)
        a._is_guard = True
        await a.run(PROVE.format(dir=d, task=self.task), CopyEnv(self.env, d + "/look"), ctx)
        P = self.log["proof"] = {"sec": round(time.time() - t, 1), "cost": ctx.cost_usd, "model": a._model_key, "kept": [], "dropped": []}
        r = await sh(f"for f in {d}/proof/*.json; do [ -f $f ] && cat $f && echo && echo __NEXT__; done")
        for raw in (r.stdout or "").split("__NEXT__"):
            if not raw.strip():
                continue
            try:
                x = json.loads(raw); q, c = str(x["quote"]), str(x["command"])
            except Exception:
                P["dropped"].append({"why": "unreadable", "raw": raw[:300]}); continue
            src = await self._source(q)
            if not src:
                P["dropped"].append({"why": "quote is not in the request or any document it came with", **x}); continue
            await A._write_container_bytes(self.env, d + "/cmd.sh", c.encode())
            got = []
            for _ in range(2):
                r2 = await sh(f"cd {d}/clean && T=$(command -v timeout >/dev/null && echo 'timeout 90'); PYTHONDONTWRITEBYTECODE=1 $T sh {d}/cmd.sh > {d}/out 2>&1; rc=$?; tail -c 1200 {d}/out; echo; echo __RC__$rc")
                body, _, rc = (r2.stdout or "").rpartition("__RC__"); got.append((rc.strip(), body.strip()))
            if all(g[0] == "1" for g in got):
                P["kept"].append({**x, "source": src, "out": got[-1][1]})
            else:
                P["dropped"].append({"why": f"check did not fail twice: {[g[0] for g in got]}", **x})
        P["total_sec"] = round(time.time() - t, 1)
        if not P["kept"]:
            return None
        return PROVED.format(items="\n\n".join(f"{i}. {x['source']} says: \"{x['quote']}\"\n   {x.get('shows', '')}\n   Check: {x['command'][:1500]}\n   Output: {x['out'][:600]}" for i, x in enumerate(P["kept"][:6], 1)))

    async def _note(self, k):
        if k == "proof":
            try:
                return await self._prove()
            except Exception as e:
                self.log["proof_error"] = repr(e)[:300]
                return None
        if self.found is None:
            try:
                self.found = json.loads((await self._loose("scan", written=self._written(), task=self.task)) or "{}")
            except ValueError:
                self.found = {}
            self.log["loose"] = self.found
        f = self.found
        if k == "loose_ends":
            L = [f"- `{x['name']}` in {x['file']} (for example {x['value']}): you used {x['of'] - x['unused']} of the {x['of']} names in that file, but this one is nowhere in your work." for x in f.get("setting", [])]
            L += [f"- {', '.join(x['missing'])} ({x['column']} in {x['from']}): not in {x['in']}, which has the other {x['have']}." for x in f.get("item", [])]
            L += [f"- {x['file']}: never opened, though the files beside it were." for x in f.get("file", [])]
            return LOOSE.format(items="\n".join(L[:12])) if L else None
        return SMALL.format(dir=self.dir) if f.get("code") else None

    async def start(self):
        """Take the copy before Ember's first change, then write the test beside it."""
        if "proof" in RS.ON:
            import rage_agent as A
            pwd = ((await self.env.exec(f"mkdir -p {self.dir} && : > {self.dir}/start; pwd", timeout_sec=None)).stdout or "").strip() or "."
            self.doc_roots = [pwd] if RS.LOCAL else [pwd] + [r for r in A.extract_instruction_roots(self.task, pwd) if r != pwd]
        if self.queue and await self._loose("list") != "ok":
            self.queue = [k for k in self.queue if k == "proof"]
        if "guard_tests" not in RS.ON:
            return
        r = await self.env.exec(f"mkdir -p {self.dir}/copy && s=$(du -sk . 2>/dev/null | cut -f1) && [ \"$s\" -lt 500000 ] && cp -a . {self.copy}/ && echo copied", timeout_sec=None)
        if "copied" in (r.stdout or ""):
            self.job = asyncio.create_task(self._write())

    async def _write(self):
        from harbor.models.agent.context import AgentContext
        logs = self.logs / "guard"
        logs.mkdir(parents=True, exist_ok=True)
        ctx, t = AgentContext(), time.time()
        a = type(self.agent)(logs_dir=logs, model_name=self.agent._model_key)
        a._is_guard = True
        await a.run(WRITER.format(copy=self.copy, check=self.check, dir=self.dir, task=self.task), CopyEnv(self.env, self.copy), ctx)
        m = ctx.metadata or {}
        self.log.update(writer_sec=round(time.time() - t, 1), writer_cost=ctx.cost_usd, writer_steps=m.get("rounds"))

    async def _run_check(self):
        r = await self.env.exec(f"[ -f {self.check} ] || {{ echo __RC__none; exit 0; }}; PYTHONDONTWRITEBYTECODE=1 sh -c 'if head -1 {self.check} | grep -q bash; then exec bash {self.check}; else exec sh {self.check}; fi' > {self.dir}/out 2>&1; rc=$?; tail -c 6000 {self.dir}/out; echo; echo __RC__$rc", timeout_sec=None)
        body, _, rc = (r.stdout or "").rpartition("__RC__")
        return rc.strip(), body.strip()

    async def _keep_before(self):
        """Test runs only (RAGE_KEEP_BEFORE=1): save the work as it was when the guard spoke, so both states can be graded."""
        if os.environ.get("RAGE_KEEP_BEFORE", "1") != "1" or (self.logs / "before.tar.gz").exists():
            return
        import base64
        r = await self.env.exec("pwd; tar czf - . 2>/dev/null | head -c 60000000 | base64", timeout_sec=None)
        cwd, _, b = (r.stdout or "").partition("\n")
        (self.logs / "before.tar.gz").write_bytes(base64.b64decode(b))
        self.log["cwd"] = cwd.strip()

    async def before_finish(self, content="", calls=0):
        """Called each time Ember says it is done. Returns a message to act on, or None to finish."""
        t = time.time()
        try:
            if self.calls is None or calls != self.calls:
                self.final = content  # new work since the last note, so this is the answer; otherwise the earlier one stands
            self.calls = calls
            self.log.setdefault("ember_done_sec", round(t - self.t0, 1))
            while self.queue:
                k = self.queue.pop(0); note = await self._note(k)
                if note:
                    self.log.setdefault("notes", []).append({"kind": k, "calls_before": calls, "sec": round(time.time() - self.t0, 1), "text": note})
                    await self._keep_before()
                    return note
            if self.asked:
                if self.log.get("rc") not in (None, "0", "none"):
                    self.log["rc_after"], self.log["out_after"] = await self._run_check()
                return None
            self.asked = True
            if self.job:
                try:
                    await self.job
                except Exception as e:
                    self.log["writer_error"] = repr(e)[:300]
                self.log["waited_sec"] = round(time.time() - t, 1)
                self.log["rc"], self.log["out"] = await self._run_check()
                if self.log["rc"] not in ("0", "none"):
                    await self._keep_before()
                    return FAILED.format(out=self.log["out"], check=self.check)
            if "guard_recheck" in RS.ON:
                await self._keep_before()
                return RECHECK.format(task=self.task)
            return None
        finally:
            self.log["calls_at_end"], self.log["end_sec"] = calls, round(time.time() - self.t0, 1)
            (self.logs / "guard.json").write_text(json.dumps(self.log, indent=1, default=str))
