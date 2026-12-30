"""Failed-test reminder. Remembers tests that failed in Ember's own runs and were never seen passing after that.
Only failures that could be Ember's: not ones already there before its first change, there without its change (git stash), or
from a package that is not installed.

When Ember says it is done, it hears about them once, as a fact. It decides what to do. Silent when a later run passed them,
when the final answer already names them, or when the test file is gone (Ember's own scratch tests).
"""
import re, shlex

FAIL = {
    "pytest": r"^(?:FAILED|ERROR) (\S+\.py(?:::.+?)?)(?: - .*)?$",
    "unittest": r"^(?:FAIL|ERROR): (\w+ \([\w.]+\))",
    "go": r"^\s*--- FAIL: (\S+)",
    "cargo": r"^test (\S+)(?: - should panic)? \.\.\. FAILED",
    "tap": r"^\s*not ok \d+ -? ?(.+?)(?: # (?!TODO|SKIP).*)?$",
    "jest": r"^\s*● (.+ › .+?)$",
    "vitest": r"^\s*(?:FAIL|×)\s+(\S+\.\w+ > .+?)(?: \d+ms)?$",
}
PASS = {
    "pytest": r"^(?:PASSED (\S+::.+?)|(\S+::.+?) PASSED\b.*)$",
    "go": r"^\s*--- PASS: (\S+)",
    "cargo": r"^test (\S+)(?: - should panic)? \.\.\. ok",
    "tap": r"^\s*ok \d+ -? ?(.+?)$",
}
DONE = {  # the line a runner prints when it has finished
    "pytest": r"^=*\s*(?:\d+ \w+, )*\d+ (?:passed|failed|errors?|skipped|deselected|xfailed|xpassed|warnings?)\b.* in [\d.]+s",
    "unittest": r"^Ran \d+ tests? in ",
    "go": r"^(?:ok|FAIL|PASS)\b",
    "cargo": r"^test result: ",
    "tap": r"^(?:# (?:fail|pass) \d+|\d+\.\.\d+)",
    "jest": r"^Tests:\s+",
    "vitest": r"^\s*Tests\s+\d+ ",
}
LEFT_OUT = re.compile(r"--deselect|--ignore|--skip|-skip\b|testPathIgnorePatterns|--exclude|--test-skip-pattern")
ONLY_READS = re.compile(r"^\s*(?:cat|grep|rg|sed|head|tail|less|awk|git)\b")
CHANGES = re.compile(r"\bsed -i|\bgit (?:apply|checkout|stash pop)|\bpatch\b|write_text|open\([^)]*['\"][wa]|(?<![\d&])>>? ?(?!/dev/|/tmp/|&)[\w./]", re.M)
WITHOUT = re.compile(r"git stash(?! pop| apply| drop| list)|git worktree add|git checkout HEAD~|git archive")
TOLD = re.compile(r"pre-?existing|already fail|unrelated|(?:fail|broken?)\w* before (?:my|the|this)", re.I)
F = re.M


class Failed:
    def __init__(self):
        self.open, self.jobs = {}, {}  # test -> {kind, steps, out}, job id -> the command that started it
        self.changed, self.old = False, set()  # has Ember changed anything yet; tests that fail without its change

    def saw(self, step, cmd, out):
        """One finished command."""
        for j in re.findall(r"STILL RUNNING\. Job (\w+)", out):
            self.jobs[j] = cmd
        late = next((c for j, c in self.jobs.items() if j in cmd), None)
        if late is None and all(ONLY_READS.search(c) for c in re.split(r"&&|;|\n", cmd) if c.strip() and not c.strip().startswith("cd ")):
            return
        cmd = late or cmd
        self.changed = self.changed or bool(CHANGES.search(cmd))
        missing = re.search(r"No module named|command not found|Could not import|ImportError while", out)
        for k, end in DONE.items():
            if not re.search(end, out, F):
                continue
            bad = {m.strip() for m in re.findall(FAIL[k], out, F)}
            good = {(m if isinstance(m, str) else m[0] or m[1]).strip() for m in re.findall(PASS[k], out, F)} if k in PASS else set()
            if not self.changed or WITHOUT.search(cmd):
                self.old |= bad
                for t in bad:
                    self.open.pop(t, None)
                continue
            bad_new = {t for t in bad - self.old if not (missing and k == "pytest" and "::" not in t)}
            for t in list(self.open):
                x = self.open[t]
                if x["kind"] != k or t in bad:
                    continue
                if t in good or self._covered(k, t, cmd, out, bad):
                    del self.open[t]
                elif LEFT_OUT.search(cmd) and self._short(t) in cmd:
                    x["out"].append(step)
            for t in bad_new:
                self.open.setdefault(t, {"kind": k, "steps": [], "out": []})["steps"].append(step)

    @staticmethod
    def _short(t):
        t = t.split(" (")[0]
        return re.split(r"::| › | > ", t)[-1].split("[")[0].strip()

    def _covered(self, kind, t, cmd, out, bad):
        """Did this run include the test, so that not failing means it passed?"""
        if LEFT_OUT.search(cmd) and self._short(t) in cmd:
            return False
        if kind != "pytest":
            return True
        count = lambda w: sum(int(n) for n in re.findall(rf"(\d+) {w}", " ".join(m.group(0) for m in re.finditer(DONE["pytest"], out, F))))
        if not count("passed") or count("failed") + count("errors?") > len(bad) or (bad and re.search(r"\s(?:-x|--maxfail|--exitfirst)\b", cmd)):
            return False
        try:
            words = shlex.split(cmd, comments=True)
        except ValueError:
            words = cmd.split()
        if any(w in ("-k", "--lf", "--last-failed", "--ignore", "--deselect") or w.startswith(("-k=", "--ignore=", "--deselect=")) for w in words):
            words_out = [w for i, w in enumerate(words) if w.startswith(("--ignore=", "--deselect=")) or (i and words[i - 1] in ("--ignore", "--deselect"))]
            if "-k" in words or any(w.startswith("-k=") for w in words) or any(self._same(t.split("::")[0], w.split("=")[-1].split("::")[0]) and "::" not in w for w in words_out):
                return False
        spots = [w for i, w in enumerate(words) if (".py" in w or "/" in w.strip("/") or w.rstrip("/") in ("tests", "test", "testing")) and not w.startswith("-") and words[i - 1] not in ("cd", ">", "2>", "--ignore", "--deselect", "-c", "-o")
                 and not re.search(r"python[\d.]*$|pytest$|^/dev/|\.log$|\.txt$|^2?>|\.venv", w)]
        return not spots or any(self._in(t, s) for s in spots)

    @staticmethod
    def _same(a, b):
        a, b = a.strip("./"), b.strip("./")
        return a == b or a.endswith("/" + b) or b.endswith("/" + a) or a.startswith(b + "/") or ("/" + b + "/") in ("/" + a)

    def _in(self, t, spot):
        f, _, rest = spot.partition("::")
        return self._same(t.split("::")[0], f) and (not rest or t.partition("::")[2].startswith(rest))

    async def note(self, env, answer):
        """The reminder, or None."""
        if TOLD.search(answer):
            return None
        left = {t: x for t, x in self.open.items() if self._short(t) not in answer}
        files = {t: t.split("::")[0].rsplit("/", 1)[-1] for t, x in left.items() if x["kind"] == "pytest"}
        if files:
            names = " -o ".join(f"-name {shlex.quote(f)}" for f in sorted(set(files.values())))
            r = await env.exec(f"find . -type f \\( {names} \\) -not -path '*/node_modules/*' 2>/dev/null", timeout_sec=None)
            here = {l.rsplit("/", 1)[-1] for l in (r.stdout or "").split("\n")}
            left = {t: x for t, x in left.items() if t not in files or files[t] in here}
        if not left:
            return None
        s = lambda n: ("step " if len(n) == 1 else "steps ") + ", ".join(map(str, n))
        L = [f"- {t}: failed at {s(x['steps'])}" + (f", then left out of the run at {s(x['out'])}" if x["out"] else "") for t, x in left.items()]
        return ("From your own test runs: " + ("this test" if len(L) == 1 else "these tests") + " failed, and no later run showed " + ("it" if len(L) == 1 else "them") + " passing.\n\n" + "\n".join(L) +
                "\n\nIf your work caused it, fix it. If it has nothing to do with your work, or you think the test is wrong, leave it and say so in your final answer, with the test's name.")
