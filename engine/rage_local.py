"""Run the same RAGE engine directly in a folder on this computer, no container.

  python rage_local.py <folder> "<what to do>" [--mode fast|deep|max|ragemax] [--think LEVEL] [--logs DIR]

Fast (the default) is one run on high. Deep, Max and RAGEMAX do the job several times at once and a judge picks one
(see rage_tiers.py). --think changes how hard the runs think.

Every command runs through the sandbox in rage_core/shell_sandbox.py: writes under the home folder stay
inside the project, credential folders cannot be read, and API keys are removed from the environment.
"""
import argparse, asyncio, json, os, subprocess, sys, time, types, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
DEFAULT = "one_trip,first_look,min_prompt,brief,hw_match,hw_note,hw_note2,hw_cmake,hw_log,idle_back,net_wait,job_stop,pic_once,auto_profile"
from rage_tiers import TIERS, run_tier  # noqa: E402
from rage_cascade_local import run_cascade_local  # noqa: E402

NO_BOX = "The safety sandbox is not available, so nothing was run. On Linux or WSL install it with: sudo apt install bubblewrap. Then run: rage --check"
NO_BOX_MORE = "\nInside a throwaway container, where it cannot work, add --no-sandbox. Commands can then change anything your user can."


class LocalEnv:
    """The one thing the engine needs: run a command, return exit code and output."""

    def __init__(self, folder, policy="workspace_write"):
        from rage_core.shell_sandbox import sandbox_argv, sandbox_status
        from rage_core.v2_fast_runner import _scrubbed_shell_env
        self.folder = str(Path(folder).expanduser().resolve())
        self.scratch = os.environ.setdefault("RAGE_SCRATCH", f"/tmp/rage_{uuid.uuid4().hex[:8]}")
        self.argv = lambda c: sandbox_argv(self.folder, c, policy) or ["/bin/sh", "-c", c]
        self.env = _scrubbed_shell_env()
        self.sandbox = sandbox_status(self.folder, policy)
        self.session_id = self.scratch
        if sys.platform == "darwin":
            watch_jobs(self.scratch)

    async def exec(self, cmd, timeout_sec=None, **_):
        cmd = cmd.replace("/tmp/v3_scratch", self.scratch)
        p = await asyncio.create_subprocess_exec(*self.argv(cmd), cwd=self.folder if os.path.isdir(self.folder) else None, env=self.env, stdin=asyncio.subprocess.DEVNULL,
                                                 stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            o, e = await asyncio.wait_for(p.communicate(), timeout_sec)
        except asyncio.TimeoutError:
            p.kill()
            await p.communicate()
            return types.SimpleNamespace(return_code=124, stdout="", stderr="timed out")
        f = lambda b: b.decode("utf-8", "replace")
        return types.SimpleNamespace(return_code=p.returncode, stdout=f(o), stderr=f(e))


def job_load(ps_text, pids):
    """Processor time (and whether something is sleeping on purpose) for each job and everything it started."""
    kids, info = {}, {}
    for line in ps_text.splitlines():
        f = line.split(None, 3)
        if len(f) < 4 or not f[0].isdigit():
            continue
        t = 0.0
        for part in f[2].replace("-", ":").split(":"):
            t = t * 60 + float(part)
        kids.setdefault(int(f[1]), []).append(int(f[0]))
        info[int(f[0])] = (t, os.path.basename(f[3].strip()) == "sleep")
    out = {}
    for pid in pids:
        todo, seen, cpu, nap = [pid], set(), 0.0, False
        while todo:
            q = todo.pop()
            if q in seen or q not in info:
                continue
            seen.add(q); cpu += info[q][0]; nap |= info[q][1]; todo += kids.get(q, [])
        if seen:
            out[pid] = "sleep" if nap else str(round(cpu, 1))
    return out


def net_jobs(ps_text, lsof_text, pids):
    """The jobs that hold an open connection to another machine, themselves or through anything they started."""
    par, far, cur = {}, set(), None
    for line in ps_text.splitlines():
        f = line.split(None, 2)
        if len(f) >= 2 and f[0].isdigit():
            par[int(f[0])] = int(f[1])
    for l in lsof_text.splitlines():
        if l.startswith("p"):
            cur = int(l[1:])
        elif l.startswith("n") and "->" in l and not l.split("->")[1].startswith(("127.", "[::1]", "[::ffff:127.")):
            far.add(cur)
    out = set()
    for q in far:
        for _ in range(200):
            if q in pids:
                out.add(q); break
            q = par.get(q)
            if not q:
                break
    return out


def watch_jobs(scratch):
    """macOS blocks `ps` inside the sandbox, so record our own jobs' processor time from outside it."""
    import glob, subprocess, threading, time

    def loop():
        while True:
            try:
                jobs = {}
                for p in glob.glob(scratch + "/*.pid"):
                    if not os.path.exists(p[:-4] + ".rc"):
                        t = open(p).read().strip()
                        if t.isdigit():
                            jobs[int(t)] = p[:-4]
                if jobs:
                    ps = subprocess.run(["/bin/ps", "-axo", "pid=,ppid=,time=,comm="], capture_output=True, text=True).stdout
                    for pid, sig in job_load(ps, jobs).items():
                        with open(jobs[pid] + ".sig", "w") as f:
                            f.write(sig)
                    lsof = subprocess.run(["/usr/sbin/lsof", "-nP", "-iTCP", "-sTCP:ESTABLISHED,SYN_SENT", "-Fpn"], capture_output=True, text=True).stdout
                    busy = net_jobs(ps, lsof, list(jobs))
                    for pid, base in jobs.items():
                        with open(base + ".net", "w") as f:
                            f.write("waiting" if pid in busy else "")
            except Exception:
                pass
            time.sleep(3)

    threading.Thread(target=loop, daemon=True).start()


class DockerEnv(LocalEnv):
    """Same engine against a running container: folder given as docker:<container>:<path>."""

    def __init__(self, spec):
        _, self.c, self.folder = spec.split(":", 2)
        self.scratch = os.environ.setdefault("RAGE_SCRATCH", "/tmp/v3_scratch")
        self.argv = lambda c: ["docker", "exec", "-w", self.folder, self.c, "sh", "-c", c]
        self.env, self.sandbox, self.session_id = dict(os.environ), "container", self.c


def last_words(logs):
    """What the model said at the end, from its last saved reply."""
    try:
        o = json.loads((Path(logs) / "replies.jsonl").read_text().strip().split("\n")[-1])
    except (OSError, ValueError):
        return None
    todo = [o]
    while todo:
        x = todo.pop(0)
        if isinstance(x, dict):
            if x.get("role") == "assistant" and isinstance(x.get("content"), str):
                return x["content"].strip() or None
            todo += x.values()
        elif isinstance(x, list):
            todo += x
    return None


def report(out, folder, logs):
    """The end of a run in plain words, for a person or another agent."""
    ok = out["stopped"] == "completed"
    r = ["" if ok else f"NOT FINISHED: {out['stopped']}. {out['error'] or ''}", out["answer"] or "(no closing message)", "",
         *([out["why"], ""] if out.get("why") else []),
         f"{out['mode']} mode, thinking {out['effort']}{', judge ' + out['judge'] if out.get('judge') else ''}, {out['sec'] / 60:.1f} min, {out['steps']} steps, ${out['cost_usd'] or 0:.3f}. Logs: {logs}"]
    g = subprocess.run(["git", "-C", folder, "status", "--short"], capture_output=True, text=True)
    if g.returncode == 0:
        r += ["Uncommitted files in the folder now (some may be from before this run):", g.stdout.rstrip() or "  none"]
    return "\n".join(r).strip()


async def run(folder, task, logs, no_sandbox=False, model="openrouter:meta/muse-ember-1.1", mode="fast", read_only=False, think=None):
    effort = think or TIERS[mode][0][0]
    env = DockerEnv(folder) if folder.startswith("docker:") else LocalEnv(folder, "qa_readonly" if read_only else "autonomous" if no_sandbox else "workspace_write")
    os.environ.setdefault("RAGE_SWITCHES", DEFAULT)
    if not folder.startswith("docker:"):
        os.environ["RAGE_LOCAL"] = env.folder
    import rage_agent as A
    from rage_base import AgentContext
    if env.sandbox.startswith("OFF"):
        raise SystemExit(NO_BOX + ("" if read_only else NO_BOX_MORE))
    ctx, t = AgentContext(), time.time()
    agent = A.RageCodeAgent(logs_dir=Path(logs), model_name=model, reasoning_effort=effort)
    await agent.setup(env)
    await agent.run(task, env, ctx)
    m = ctx.metadata or {}
    out = {"mode": mode, "effort": effort, "sec": round(time.time() - t, 1), "cost_usd": ctx.cost_usd, "steps": m.get("rounds"), "stopped": m.get("stopped_reason"),
           "timing": m.get("timing"), "sandbox": env.sandbox, "switches": m.get("switches"), "error": m.get("fatal_error")}
    g = Path(logs) / "guard.json"
    if g.exists():
        out["guard"] = json.loads(g.read_text())
        out["cost_usd"] = (out["cost_usd"] or 0) + (out["guard"].get("writer_cost") or 0)
    out["answer"] = last_words(logs)
    (Path(logs) / "result.json").write_text(json.dumps(out, indent=1, default=str))
    return out


if __name__ == "__main__":
    import rage_setup
    if rage_setup.handled(sys.argv[1:]):
        raise SystemExit
    a = argparse.ArgumentParser(prog="rage")
    a.add_argument("folder"); a.add_argument("task", help="what to do; use - to read it from standard input")
    a.add_argument("--logs", default=None); a.add_argument("--mode", choices=[*TIERS, "auto"], default="fast"); a.add_argument("--think", choices=["low", "medium", "high", "xhigh", "max"])
    a.add_argument("--judge", choices=["low", "medium", "high", "xhigh", "max"], help="how hard the judge thinks")
    a.add_argument("--model", default="openrouter:meta/muse-ember-1.1", help="model key for single-run mode")
    a.add_argument("--frontier-rescue", action="store_true", help="in --mode auto, use Opus 5.6 for Writer #3 only when NEITHER is proven")
    a.add_argument("--private", action="store_true", help="enforce RAGE_PRIVATE_ONLY=1 (approved private hosts only)")
    a.add_argument("--no-sandbox", action="store_true", help="for a throwaway container only")
    a.add_argument("--read-only", action="store_true", help="look and report; the folder cannot be changed"); a.add_argument("--json", action="store_true")
    x = a.parse_args()
    if x.private:
        os.environ["RAGE_PRIVATE_ONLY"] = "1"
    task = sys.stdin.read() if x.task == "-" else x.task
    if not task.strip():
        a.error("the task is empty")
    if not x.folder.startswith("docker:") and not Path(x.folder).expanduser().is_dir():
        a.error(f"no such folder: {x.folder}")
    logs = x.logs or f"{os.environ.get('RAGE_LOGS') or '/tmp/rage_logs'}/{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    Path(logs).mkdir(parents=True, exist_ok=True)
    if x.mode == "auto":
        if x.folder.startswith("docker:"):
            a.error("auto mode only works on a local folder")
        out = asyncio.run(run_cascade_local(x.folder, task, logs, read_only=x.read_only, think=x.think, judge_think=x.judge, frontier_rescue=x.frontier_rescue))
    else:
        many = len(TIERS[x.mode][0]) > 1
        if many and x.folder.startswith("docker:"):
            a.error("only fast mode works on a container")
        out = asyncio.run(run_tier(x.folder, task, logs, x.mode, x.read_only, x.think, x.judge) if many else run(x.folder, task, logs, model=x.model, mode=x.mode, read_only=x.read_only, think=x.think, no_sandbox=x.no_sandbox))
    print(json.dumps(out, default=str) if x.json else report(out, str(Path(x.folder).expanduser()), logs))
    sys.exit(0 if out["stopped"] == "completed" else 1)
