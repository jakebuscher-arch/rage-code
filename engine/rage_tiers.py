"""Deep, Max and RAGEMAX: do the same job several times at once, then let a judge pick one.

Each run works in its own copy of the folder and can only write there. The judge can read every copy and change none.
It only picks; nothing is merged. The real folder is touched once, at the end, with the winner's changes.
"""
import asyncio, filecmp, json, os, re, shutil, subprocess, sys, time, uuid
from pathlib import Path

# mode: (thinking level of each run, thinking level of the judge)
TIERS = {
    "fast": (("high",), None),
    "deep": (("high",) * 2, "high"),
    "max": (("high",) * 3, "max"),       # not tested yet
    "ragemax": (("max",) * 4, "max"),    # not tested yet
}
NOISE = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".DS_Store"}
SHARED = ("\n\n({n} separate copies of this job are running at the same time on this computer and share its processors and memory. "
          "If you start a server, use a free port, and stop only what you started.)")
ASK = """{n} people each did the request below, separately. Their finished copies of the project folder are:
{where}
The original, untouched project is the current folder. The files each version changed are listed in {lists}.
{answers}
Decide which version does what the request says. Look at where they differ, and settle each difference from the words of the request and by running things, not by which one looks nicer. Style, extra features and anything the request does not ask for do not count.

Do not fix, merge or change any version. Use copies in /tmp if you need to run something. End your last message with one line: PICK: {letters}

THE REQUEST:
{task}"""


def copy_tree(src, dst):
    """A full copy that shares disk space with the original where the disk allows it."""
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    how = ["cp", "-Rcp"] if sys.platform == "darwin" else ["cp", "-a", "--reflink=auto"]
    r = subprocess.run([*how, str(src), str(dst)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"could not copy the folder: {r.stderr.strip()[:300]}")


def scan(root):
    """Every file, link and folder under root."""
    out, root = {}, str(root)
    for d, dirs, files in os.walk(root):
        for n in dirs + files:
            p = os.path.join(d, n)
            s = os.lstat(p)
            kind = "link" if os.path.islink(p) else "dir" if n in dirs else "file"
            out[os.path.relpath(p, root)] = (kind, s.st_mode, s.st_size, s.st_mtime_ns, os.readlink(p) if kind == "link" else None)
    return out


def same(a, b, rel, x, y):
    if x is None or y is None:
        return x is y
    if x[0] != y[0]:
        return False
    if x[0] == "link":
        return x[4] == y[4]
    if x[1] != y[1]:
        return False
    if x[0] == "dir":
        return True
    return x[2] == y[2] and (x[3] == y[3] or filecmp.cmp(os.path.join(a, rel), os.path.join(b, rel), shallow=False))


def changes(start, end):
    """Paths that differ between two folders: added, changed or removed."""
    a, b = scan(start), scan(end)
    return sorted(p for p in a.keys() | b.keys() if not same(start, end, p, a.get(p), b.get(p)))


def real(paths):
    return [p for p in paths if not NOISE & set(p.split(os.sep))]


def apply(start, winner, folder, keep):
    """Put the winner's changes into the real folder. Anything replaced or removed is kept in `keep` first.

    Returns the paths that someone else changed meanwhile. If there are any, nothing is written.
    """
    start, winner, folder, keep = map(str, (start, winner, folder, keep))
    todo = changes(start, winner)
    a, w, f = scan(start), scan(winner), scan(folder)
    clash = [p for p in todo if not same(start, folder, p, a.get(p), f.get(p)) and not same(winner, folder, p, w.get(p), f.get(p))]
    if real(clash) or any(p.split(os.sep)[0] == ".git" for p in clash if not p.endswith("index")):
        return clash
    for p in todo:
        old = os.path.join(folder, p)
        if p in f and f[p][0] != "dir":
            os.makedirs(os.path.dirname(os.path.join(keep, p)), exist_ok=True)
            shutil.copy2(old, os.path.join(keep, p), follow_symlinks=False)
    for p in sorted(todo, reverse=True):   # removals first, deepest first
        old = os.path.join(folder, p)
        if p in f and (p not in w or w[p][0] != f[p][0]):
            if f[p][0] != "dir":
                os.unlink(old)
            elif not os.listdir(old):
                os.rmdir(old)
    for p in todo:                         # then folders before the files in them
        if p not in w:
            continue
        new, old = os.path.join(winner, p), os.path.join(folder, p)
        if w[p][0] == "dir":
            os.makedirs(old, exist_ok=True)
            shutil.copymode(new, old)
        else:
            tmp = old + ".rage-new"
            shutil.copy2(new, tmp, follow_symlinks=False)
            os.replace(tmp, old)
    return []


def read_pick(text, letters):
    m = re.findall(r"PICK:\W*([A-Z])\b", text or "")
    return m[-1] if m and m[-1] in letters else None


async def one_run(folder, task, logs, level, read_only=False, hide=None, model=None, no_sandbox=False):
    """One ordinary run in its own process. Returns its result, or what went wrong."""
    Path(logs).mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "RAGE_SCRATCH": f"/tmp/rage_{uuid.uuid4().hex[:8]}", "RAGE_TRY": "1"}
    if hide:
        env["V3_SANDBOX_DENY_READ"] = ":".join(filter(None, [env.get("V3_SANDBOX_DENY_READ"), str(hide)]))
    cmd = [sys.executable, str(Path(__file__).with_name("rage_local.py")), str(folder), "-", "--json", "--think", level, "--logs", str(logs)]
    if no_sandbox:
        cmd.append("--no-sandbox")
    if model:
        cmd += ["--model", str(model)]
    p = await asyncio.create_subprocess_exec(*cmd, *(["--read-only"] if read_only else []), env=env, stdin=asyncio.subprocess.PIPE,
                                             stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        _, err = await p.communicate(task.encode())
    finally:
        if p.returncode is None:
            p.terminate()
    try:
        return json.loads((Path(logs) / "result.json").read_text())
    except (OSError, ValueError):
        return {"stopped": "crashed", "error": err.decode("utf-8", "replace")[-500:], "cost_usd": 0, "steps": 0, "sec": 0, "answer": None}


async def run_tier(folder, task, logs, mode, read_only=False, think=None, judge=None, go=one_run, home=None):
    levels, judge_level = TIERS[mode]
    levels, judge_level = [think or l for l in levels], judge or judge_level
    folder, logs, t = Path(folder).expanduser().resolve(), Path(logs), time.time()
    base = Path(home or os.environ.get("RAGE_TRIES") or Path.home() / ".rage-code" / "tries").resolve()
    box, letters = base / uuid.uuid4().hex[:8], [chr(65 + i) for i in range(len(levels))]
    place = {l: box / l / folder.name for l in letters}
    start = box / "start" / folder.name
    copy_tree(folder, start)
    for p in place.values():
        copy_tree(start, p)
    note = SHARED.format(n=len(levels))
    done = await asyncio.gather(*(go(place[l], task.replace(str(folder), str(place[l])) + note, logs / f"run-{l}", lv, read_only, hide=base)
                                  for l, lv in zip(letters, levels)))
    runs, t_runs = dict(zip(letters, done)), time.time()
    good = [l for l in letters if runs[l]["stopped"] == "completed"]
    diff = {l: changes(start, place[l]) for l in letters}
    out = {"mode": mode, "effort": "+".join(levels), "judge": None, "pick": None, "why": "", "error": None, "copies": None}
    cost = sum(r.get("cost_usd") or 0 for r in done)
    if not good:
        out.update(stopped="no run finished", why="No run finished, so the folder was left as it was.", error="; ".join(str(r["error"] or r["stopped"]) for r in done))
    elif len(good) == 1:
        out.update(pick=good[0], why="Only one run finished, so there was nothing to judge.")
    elif any(real(diff[l]) for l in good) and all(not real(changes(place[good[0]], place[l])) for l in good[1:]):
        out.update(pick=good[0], why="The finished runs made the same changes, so no judge was needed.")
    else:
        for l in good:
            (box / f"changed-{l}.txt").write_text("\n".join(real(diff[l])) or "(no files changed)")
        answers = ""
        if any(not real(diff[l]) for l in good):
            for l in good:
                (box / f"answer-{l}.md").write_text(runs[l]["answer"] or "(no closing message)")
            answers = "What each person reported back is in " + ", ".join(str(box / f"answer-{l}.md") for l in good) + ".\n"
        ask = ASK.format(n=len(good), where="\n".join(f"  {l}: {place[l]}" for l in good), lists=", ".join(str(box / f"changed-{l}.txt") for l in good),
                         answers=answers, letters=" or PICK: ".join(good), task=task)
        v = await go(folder, ask, logs / "judge", judge_level, True)
        cost += v.get("cost_usd") or 0
        pick = read_pick(v["answer"], good) if v["stopped"] == "completed" else None
        out.update(judge=judge_level, pick=pick or good[0], judge_sec=v["sec"],
                   why=f"The judge picked run {pick}." if pick else f"The judge gave no pick, so this is simply the first finished run ({good[0]}).")
    if out["pick"]:
        w = runs[out["pick"]]
        out.update(stopped="completed", answer=w["answer"])
        clash = [] if read_only else apply(start, place[out["pick"]], folder, logs / "before")
        if clash:
            out.update(stopped="folder changed meanwhile", copies=str(place[out["pick"]]),
                       error=f"These files changed in the real folder during the run, so nothing was written: {', '.join(clash[:10])}. The finished work is in {place[out['pick']]}.")
    else:
        out["answer"] = None
    for l in letters:    # keep what every run changed, for a look later
        for p in real(diff[l]):
            q = place[l] / p
            if q.is_file() and not q.is_symlink():
                (logs / f"run-{l}" / "changed" / p).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(q, logs / f"run-{l}" / "changed" / p)
    if not out["copies"]:
        shutil.rmtree(box, ignore_errors=True)
    out.update(sec=round(time.time() - t, 1), runs_sec=round(t_runs - t, 1), cost_usd=cost, steps=sum(r.get("steps") or 0 for r in done),
               runs={l: {k: runs[l].get(k) for k in ("stopped", "sec", "steps", "cost_usd", "error")} for l in letters})
    (logs / "result.json").write_text(json.dumps(out, indent=1, default=str))
    return out
