"""Search switches. All off = v3.6.0 behaviour. Set with RAGE_SWITCHES="name,name"."""
import copy, os, re

NAMES = ["cap_out", "wait30", "batch_clear", "search_short", "four_tools", "short_desc", "simple_shell", "edit_echo",
         "batch_nudge", "par_shell", "overview", "no_footer", "min_prompt", "brief", "configure", "one_trip"]
WORDS = {
    "w_think": "Think only as much as the step needs.",
    "w_quiet": "Write no commentary between calls.",
    "w_end": "End with at most three sentences.",
    "w_big": "Use as few steps as you can. Do a whole piece of work in each step.",
    "w_once": "Check the finished work once against the task, then stop.",
    "w_simple": "Write the simplest code that fully does the job.",
    "w_known": "Do not re-read or re-check what you have already seen.",
    "w_plain": "Be brief."
}
NAMES += list(WORDS)
NAMES += ['first_look', 'env_facts', 'brief7', 'hw_match', 'hw_note', 'hw_log', 'hw_foot', 'idle_back', 'hw_note2', 'hw_cmake', 'job_stop', 'fail_note', 'guard_tests', 'guard_recheck', 'loose_ends', 'small_case', 'proof', 'pic_once', 'net_wait', 'no_echo_reasoning', 'smart_read', 'auto_profile']
ON = {s for s in os.environ.get("RAGE_SWITCHES", "").split(",") if s}
_bad = ON - set(NAMES)
if _bad:
    raise RuntimeError(f"unknown switches: {_bad}")

# Stage 1 empirically tuned model-family profiles (activated when "auto_profile" is in switches):
#   KEEP-BOTH:     smart_read (novel head+outline+tail on un-ranged giant reads),
#                  par_shell + batch_nudge + short_desc (Ember 6/6 -21% cost; DeepSeek 6/6 -24% wall, -19% steps, -13% cost)
#   KEEP-EMBER:    cap_out + edit_echo + search_short (Ember 6/6 -37% cost, -27% max ctx; hurt DeepSeek in Stage 1)
#   KEEP-DEEPSEEK: cap_out only (oppi-style head/tail+hints+collapse_cr spill-to-file; edit_echo & search_short kept OFF)
#   DROPPED:       no_echo_reasoning (amnesia on BOTH models), fail_note (0 real fires, hurt speed/score)
PROFILE_KEEP_BOTH = {"smart_read", "par_shell", "batch_nudge", "short_desc"}
PROFILE_EMBER_ONLY = {"cap_out", "edit_echo", "search_short"}
PROFILE_DEEPSEEK_ONLY = {"cap_out"}
PROFILE_MISTRAL_ONLY = {"cap_out", "edit_echo", "search_short"}
PROFILE_DEFAULT_EXTRA = {"cap_out"}


def detect_profile(model_name):
    m = str(model_name or "").lower()
    if "ember" in m:
        return "ember"
    if "deepseek" in m:
        return "deepseek"
    if "mistral" in m:
        return "mistral"
    return "default"


def effective_switches(model_name, base_switches=None):
    """Resolve `auto_profile` into the empirically tuned switch set for `model_name`."""
    sw = set(ON if base_switches is None else base_switches)
    if "auto_profile" not in sw:
        return sw, "manual"
    sw.discard("auto_profile")
    # Never auto-enable disproved switches
    sw.discard("no_echo_reasoning")
    sw.discard("fail_note")
    prof = detect_profile(model_name)
    sw |= PROFILE_KEEP_BOTH
    if prof == "ember":
        sw |= PROFILE_EMBER_ONLY
    elif prof == "deepseek":
        sw |= PROFILE_DEEPSEEK_ONLY
    elif prof == "mistral":
        sw |= PROFILE_MISTRAL_ONLY
    else:
        sw |= PROFILE_DEFAULT_EXTRA
    return sw, prof


def set_active(switches):
    """Swap active switch set in-place and return the previous set for restoration."""
    prev = set(ON)
    ON.clear()
    ON.update(switches)
    return prev


_COMMON_PATH_ALIASES = ("file_path", "filePath", "filename", "file", "absolute_path")


def normalize_tool_args(name, args):
    """Accept common argument aliases from other coding harnesses (oppi-style) without hiding errors."""
    if not isinstance(args, dict):
        return args
    out = dict(args)
    alias_map = {}
    if name in ("read_file", "write_file", "edit_file"):
        for k in _COMMON_PATH_ALIASES:
            alias_map[k] = "path"
    if name == "read_file":
        alias_map.update({"offset": "start_line"})
    elif name == "run_shell":
        alias_map.update({"cmd": "command", "script": "command", "timeout": "wait_sec", "timeout_seconds": "wait_sec", "timeoutSeconds": "wait_sec", "timeout_sec": "wait_sec"})
    elif name == "edit_file":
        alias_map.update({"old_string": "target", "old_str": "target", "oldText": "target", "new_string": "replacement", "new_str": "replacement", "newText": "replacement"})
        if isinstance(out.get("edits"), list):
            new_edits = []
            for e in out["edits"]:
                if isinstance(e, dict):
                    ec = dict(e)
                    for src, dst in (("old_string", "target"), ("old_str", "target"), ("oldText", "target"), ("old", "target"), ("new_string", "replacement"), ("new_str", "replacement"), ("newText", "replacement"), ("new", "replacement")):
                        if src in ec and dst not in ec:
                            ec[dst] = ec.pop(src)
                    new_edits.append(ec)
                else:
                    new_edits.append(e)
            out["edits"] = new_edits
    elif name == "write_file":
        alias_map.update({"contents": "content", "text": "content", "data": "content"})
    for src, dst in alias_map.items():
        if src in out and dst not in out:
            out[dst] = out.pop(src)
    return out

QUIET = "Write no commentary between calls. End with a short summary: what you did, and anything that is still wrong, unfinished or unchecked."
TELL_AFTER_SEC = float(os.environ.get("RAGE_TELL_AFTER_SEC") or 45)


def why_unreachable(raw):
    """One plain sentence about why the model did not answer, and whose problem it is."""
    t = str(raw or ""); low = t.lower(); m = re.search(r"HTTP (\d{3})", t); code = int(m[1]) if m else 0
    if "key limit" in low:
        return "Your OpenRouter key has reached its spending limit. Raise it on openrouter.ai, then start again."
    if code == 402:
        return "Your OpenRouter account is out of credit."
    if code == 401 or "api key not configured" in low:
        return "The OpenRouter key is missing or was refused."
    if code == 403 and "private-only" in low:
        return "Private-only is on, and this model is not on the private list."
    if any(w in low for w in ("certificate", "ssl", "no such file", "permission denied", "too many open files")):
        return "This computer has a problem, not the model: " + " ".join(t.split())[:200] + "."
    if code == 429:
        return "The model's host says it is too busy right now."
    if any(w in low for w in ("name or service", "nodename", "getaddrinfo", "network is unreachable", "no route", "connecterror", "connection refused", "connecttimeout")):
        return "This computer can't connect to it. Check the internet connection."
    if code >= 500:
        return f"The model's host is having trouble (error {code})."
    return " ".join(t.split())[:200] or "No reason was given."


CAP = 12_000
MAX_MIN = float(os.environ.get("RAGE_MAX_MIN") or 0)
CLEAR_AT_TOKENS = 40_000
CLEAR_KEEP_STEPS = 8

LOCAL = os.environ.get("RAGE_LOCAL", "")
SCRATCH = os.environ.get("RAGE_SCRATCH") or "/tmp/v3_scratch"  # each local run gets its own
MIN_PROMPT = (f"You are a coding agent working in the user's own project folder, {LOCAL}. Work only in that folder. Leave their unrelated changes alone. Nobody will answer questions. Finish the task."
              if LOCAL else "You are a coding agent in a Linux container. Nobody will answer questions. Finish the task.")

CONFIGURE_TOOL = {
    "type": "function",
    "function": {
        "name": "configure",
        "description": "Change how this harness works for you. Settings stick until you change them. Use it when a default does not suit the task.",
        "parameters": {
            "type": "object",
            "properties": {
                "shell_output_chars": {"type": "integer", "description": "Most characters of command output to show (start and end kept, full text saved). 0 = show everything."},
                "wait_sec": {"type": "integer", "description": "Default seconds to wait for a command before it carries on in the background."},
                "clear_old_after_tokens": {"type": "integer", "description": "When the conversation passes this size, move old steps to files. 0 = never."},
                "status_line": {"type": "boolean", "description": "Show size, room left and time under each result."},
            },
        },
    },
}

SHORT = {
    "run_shell": "Run a shell command. After `wait_sec` it keeps running in the background and you get its log paths.",
    "list_files": "List files with sizes.",
    "read_file": "Read a file (or part of it) or view an image.",
    "search_text": "Search files by regex.",
    "edit_file": "Replace exact text in a file, one or many `edits`.",
    "write_file": "Create or overwrite a file.",
    "set_aside": "Move old steps to files. No `step_numbers` = list steps and sizes.",
}


class Settings:
    """Per-run settings; `configure` changes them."""

    def __init__(self):
        self.shell_output_chars = CAP if "cap_out" in ON else 0
        self.wait_sec = 30 if "wait30" in ON else 120
        self.clear_old_after_tokens = CLEAR_AT_TOKENS if "batch_clear" in ON else 0
        self.status_line = "no_footer" not in ON
        self.log = []

    def apply(self, args):
        done = []
        for k in ("shell_output_chars", "wait_sec", "clear_old_after_tokens"):
            if args.get(k) is not None:
                v = max(0, int(args[k]))
                if k == "wait_sec":
                    v = max(1, v)
                setattr(self, k, v)
                done.append(f"{k}={v}")
        if args.get("status_line") is not None:
            self.status_line = bool(args["status_line"])
            done.append(f"status_line={self.status_line}")
        self.log.append(dict(args))
        now = f"shell_output_chars={self.shell_output_chars}, wait_sec={self.wait_sec}, clear_old_after_tokens={self.clear_old_after_tokens}, status_line={self.status_line}"
        return ("Set " + ", ".join(done) + ". " if done else "") + "Now: " + now


def tools(base):
    out = copy.deepcopy(base)
    if "four_tools" in ON:
        out = [t for t in out if t["function"]["name"] in ("run_shell", "read_file", "edit_file", "write_file")]
    for t in out:
        f = t["function"]
        if f["name"] == "run_shell":
            p = f["parameters"]["properties"]
            if "simple_shell" in ON:
                for k in ("when_wait_ends", "show_first", "show_last", "wait_until"):
                    p.pop(k, None)
                f["description"] = "Run a shell command inside the Linux container. Waits up to `wait_sec` (default 120s, no maximum). If it outlasts your wait it keeps running and you get its PID and log paths."
            if "wait30" in ON:
                p["wait_sec"]["default"] = 30
                f["description"] = f["description"].replace("default 120s", "default 30s")
            if "cap_out" in ON:
                f["description"] = f["description"].replace("Shows full output by default unless you pass `show_first` / `show_last` (character counts; full logs are always saved to disk).", "")
        if "short_desc" in ON and f["name"] in SHORT:
            f["description"] = SHORT[f["name"]]
            for v in f["parameters"]["properties"].values():
                v.pop("description", None)
        if f["name"] == "run_shell":
            if "cap_out" in ON:
                f["description"] = f["description"].strip() + f" Output over {CAP:,} characters shows its start and end; the full text is saved and the path is given."
            if "par_shell" in ON:
                f["description"] += " Commands sent together in one step run at the same time."
        if f["name"] == "search_text" and "search_short" in ON:
            f["description"] += " Shows the first 60 lines unless you pass `max_lines`, and says how many more there are."
    if "configure" in ON:
        out.append(copy.deepcopy(CONFIGURE_TOOL))
    return out


def prompt(base):
    p = base
    if "min_prompt" in ON:
        p = MIN_PROMPT
    else:
        if "cap_out" in ON:
            p = p.replace("- You see full output unless you ask for less.\n", "- Long output shows its start and end; the full text is saved to a file.\n")
        if "no_footer" in ON:
            p = p.replace("- Every result shows its size and how much room is left. Use set_aside", "- Use set_aside")
        if "four_tools" in ON:
            p = re.sub(r"[^\n]*set_aside[^\n]*\n", "", p)
        if "simple_shell" in ON:
            p = re.sub(r"[^\n]*wait_until[^\n]*\n", "", p)
    extra = []
    if "batch_nudge" in ON:
        extra.append("Send independent calls together in one step, and join related commands into one, instead of one small step at a time.")
    if "par_shell" in ON:
        extra.append("Commands sent together in one step run at the same time. Use && inside one command when order matters.")
    if "brief" in ON:
        extra.append("Think only as much as the step needs. " + QUIET)
    if "batch_clear" in ON:
        extra.append("Old steps are moved to files when the conversation gets long. Each leaves a path you can read again.")
    extra += [t for k, t in WORDS.items() if k in ON]
    if "brief7" in ON:
        extra.append("Be brief. Think only as much as the step needs. Write no commentary between calls. Use as few steps as you can and do a whole piece of work in each. Write the simplest code that fully does the job. Do not re-read or re-check what you have already seen. End with at most three sentences.")
    return p + ("\n\n" + "\n".join(extra) if extra else "")


def collapse_cr(text):
    """Keep what a terminal shows: text after the last carriage return on each line (progress bars)."""
    if "\r" not in text:
        return text
    out = []
    for line in text.replace("\r\n", "\n").split("\n"):
        if "\r" in line:
            parts = line.split("\r")
            kept = ""
            for p in reversed(parts):
                if p:
                    kept = p
                    break
            out.append(kept)
        else:
            out.append(line)
    return "\n".join(out)


def _count_lines(text):
    return 0 if not text else text.count("\n") + (0 if text.endswith("\n") else 1)


def head_tail(text, limit, full_path=None):
    """Start third and end two thirds, cut on line ends, with line range + retrieval hints (oppi-style)."""
    if not limit or len(text) <= limit:
        return text, False
    h, t = limit // 3, limit - limit // 3
    a, b = text[:h], text[-t:]
    nl_a = a.rfind("\n")
    if nl_a >= h // 2:
        a = a[: nl_a + 1]
    nl_b = b.find("\n")
    if 0 <= nl_b <= t // 2:
        b = b[nl_b + 1 :]
    total_lines = _count_lines(text)
    head_lines = _count_lines(a)
    tail_lines = _count_lines(b)
    first_omitted = head_lines + 1
    last_omitted = max(first_omitted, total_lines - tail_lines)
    omitted_chars = len(text) - len(a) - len(b)
    where = (
        f" Full output ({total_lines} lines): {full_path}. "
        f"Search with `grep -n PATTERN {full_path}` or view lines with `sed -n '{first_omitted},{last_omitted}p' {full_path}`."
        if full_path
        else ""
    )
    sep = "" if a.endswith("\n") or not a else "\n"
    return f"{a}{sep}[... {omitted_chars:,} chars omitted (lines {first_omitted}-{last_omitted} of {total_lines}).{where} ...]\n{b}", True


_OUTLINE_RE = re.compile(
    r"^\s*(?:(?:async\s+)?def\s+\w+|class\s+\w+|export\s+(?:default\s+)?(?:async\s+)?(?:function|class|const|interface|type)\s+\w+|"
    r"(?:async\s+)?function\s+\w+|(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+\w+|(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait|impl|type)\s+\w+|"
    r"(?:public|private|protected)?\s*(?:static\s+)?(?:interface|class|enum)\s+\w+|#{1,3}\s+\S)"
)


def smart_read_preview(path, lines, total_lines, raw_len, head_n=100, tail_n=50, max_outline=120):
    """For un-ranged giant reads: numbered head + structural outline of the middle + numbered tail."""
    head = [f"{i + 1}: {ln}" for i, ln in enumerate(lines[:head_n])]
    tail_start = max(head_n, total_lines - tail_n)
    mid_outline = []
    for i in range(head_n, tail_start):
        ln = lines[i]
        if _OUTLINE_RE.match(ln):
            mid_outline.append(f"  L{i + 1}: {ln.strip()[:120]}")
    omitted_outline = max(0, len(mid_outline) - max_outline)
    shown_outline = mid_outline[:max_outline]
    tail = [f"{i + 1}: {lines[i]}" for i in range(tail_start, total_lines)]
    parts = [
        f"[{path}: {total_lines} lines, {raw_len:,} chars — smart preview; call read_file with start_line/end_line to view any section in full]",
        *head,
        "",
        f"[--- omitted lines {head_n + 1}-{tail_start} ({tail_start - head_n} lines); structure outline ({len(mid_outline)} symbols) ---]",
    ]
    if shown_outline:
        parts.extend(shown_outline)
        if omitted_outline:
            parts.append(f"  ... ({omitted_outline} more symbols; use search_text or read_file with start_line/end_line)")
    else:
        parts.append("  (no top-level class/def/function/header symbols detected)")
    parts.append(f"[--- end outline; tail lines {tail_start + 1}-{total_lines} ---]")
    parts.extend(tail)
    return "\n".join(parts)


OVERVIEW_CMD = r"""pwd; ls -la; echo; echo '--- files, 3 levels ---'
find . -maxdepth 3 -not -path '*/.git/*' -not -path '*/node_modules/*' -type f -printf '%s\t%p\n' 2>/dev/null | sort -k2 | awk 'NR<=150{print} END{if(NR>150) print "... " NR-150 " more files"}'
echo; echo '--- small text files ---'; n=0
for f in $(find . -maxdepth 3 -not -path '*/.git/*' -not -path '*/node_modules/*' -type f -size -5k 2>/dev/null | sort | head -40); do
 if grep -qI . "$f" 2>/dev/null; then s=$(wc -c < "$f"); if [ $((n+s)) -le 12000 ]; then n=$((n+s)); echo "=== $f"; cat "$f"; echo; fi; fi; done"""


def changed_lines(pairs, limit=3000):
    """Compact unified diff of each edit (- old, + new), capped at `limit` chars (oppi-style)."""
    import difflib
    blocks = []
    for old_s, new_s in pairs:
        old_l = str(old_s or "").splitlines()
        new_l = str(new_s or "").splitlines()
        diff = list(difflib.unified_diff(old_l, new_l, lineterm="", n=1))
        if len(diff) > 2:
            blocks.append("\n".join(diff[2:]))
        else:
            blocks.append(f"+ {new_s}")
    s = "Changed lines (- old, + new):\n" + "\n---\n".join(blocks)
    return s if len(s) <= limit else s[:limit] + "\n[... diff truncated; read the file to see the rest]"


# A job can outlive its outer shell: its workers keep the same group number.
# Stopped processes can linger as dead entries (state Z) in containers; those do not count.
JOB_ALIVE = """{ if [ -r /proc/self/stat ]; then cat /proc/[0-9]*/stat 2>/dev/null | awk -v g="$p" '{i=$1; sub(/.*\\) /,""); split($0,f," "); if((f[3]==g||i==g)&&f[1]!="Z") r=1} END{exit !r}'; else kill -0 "-$p" 2>/dev/null || kill -0 "$p" 2>/dev/null; fi; }""" if "job_stop" in ON else '{ kill -0 "$p" 2>/dev/null; }'

PY_SETSID = "import os, sys; os.setsid(); os.execvp('sh', ['sh', sys.argv[1]])"


# ---- match work to the machine ----
# A container capped at 2 cores can still show 10. Math libraries then start 10 threads that fight over 2 cores.
# HW_FIND sets hw_n (cores we may really use) and hw_seen (cores programs think they have). Reads cgroup v2, then v1.
HW_FIND = r"""hw_seen=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || grep -c ^processor /proc/cpuinfo 2>/dev/null || echo 1)
hw_q=; hw_p=
[ -r /sys/fs/cgroup/cpu.max ] && read hw_q hw_p < /sys/fs/cgroup/cpu.max
[ -z "$hw_q" ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ] && { read hw_q < /sys/fs/cgroup/cpu/cpu.cfs_quota_us; read hw_p < /sys/fs/cgroup/cpu/cpu.cfs_period_us; }
case "$hw_q" in ''|max|-*) hw_n=$hw_seen;; *) hw_n=$(( (hw_q + hw_p - 1) / hw_p ));; esac
[ "$hw_n" -gt "$hw_seen" ] && hw_n=$hw_seen; [ "$hw_n" -lt 1 ] && hw_n=1
"""
HW_VARS = "OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS NUMBA_NUM_THREADS POLARS_MAX_THREADS LOKY_MAX_CPU_COUNT PYTHON_CPU_COUNT GOMAXPROCS"
# Only when the cap is below what programs see, and never over a value the task or Ember already set.
HW_SET = 'if [ "$hw_n" -lt "$hw_seen" ]; then for v in ' + HW_VARS + '; do eval "[ -n \\"\\${$v:-}\\" ] || export $v=$hw_n"; done; fi\n'
HW_STAT = r"""hw_stat() { hw_t=$(cut -d" " -f1 /proc/uptime 2>/dev/null || perl -MTime::HiRes=time -e 'printf "%.2f", time' 2>/dev/null || date +%s)
hw_c=$(awk '/^(usage_usec|nr_throttled|throttled_usec) /{printf "%s ",$2}' /sys/fs/cgroup/cpu.stat 2>/dev/null)
if [ -z "$hw_c" ]; then times > "$2.tm" 2>/dev/null; hw_c=$(awk 'NR==2{t=0; for(i=1;i<=2;i++){split($i,a,"m"); sub("s","",a[2]); t+=a[1]*60+a[2]}; printf "%.0f - -", t*1000000}' "$2.tm" 2>/dev/null); rm -f "$2.tm"; fi
echo "$1 $hw_t $hw_n $hw_seen ${hw_c:-- - -} $(cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo -)"; }
"""


def hw_before(j):
    s = HW_FIND if ON & {"hw_match", "hw_log", "hw_foot", "hw_cmake"} else ""
    if "hw_match" in ON:
        s += HW_SET
    if "hw_cmake" in ON:  # cmake --build uses one core under make; its generated files declare their order, so side by side is safe
        s += '[ -n "${CMAKE_BUILD_PARALLEL_LEVEL:-}" ] || export CMAKE_BUILD_PARALLEL_LEVEL=$hw_n\n'
    if ON & {"hw_log", "hw_foot"}:
        s += HW_STAT + f"hw_stat start {j} > {j}.hw\n"
    return s


def hw_after(j):
    return f"hw_stat end {j} >> {j}.hw\n" if ON & {"hw_log", "hw_foot"} else ""


_SET_TXT = "Thread counts are already set to $hw_n; use" if "hw_match" in ON else "Set thread counts to $hw_n, or"
HW_NOTE_CMD = HW_FIND + r"""hw_m=$(cat /sys/fs/cgroup/memory.max 2>/dev/null); case "$hw_m" in ''|max) hw_m=$(sysctl -n hw.memsize 2>/dev/null || awk '/MemTotal/{printf "%.0f", $2*1024}' /proc/meminfo 2>/dev/null);; esac
case "$hw_m" in ''|*[!0-9]*) hw_m="memory unknown";; *) hw_m="$((hw_m/1073741824)) GB memory";; esac
hw_g=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -4 | tr '\n' ';')
[ -z "$hw_g" ] && [ "$(uname -sm)" = "Darwin arm64" ] && hw_g="$(sysctl -n machdep.cpu.brand_string) (Metal)"
echo; echo "Machine: $hw_n CPU cores, $hw_m, GPU: ${hw_g:-none}."
if [ "$hw_n" -lt "$hw_seen" ]; then echo "Programs may report $hw_seen cores, but only $hw_n are usable. """ + _SET_TXT + r""" 1 thread each for jobs you run side by side, each writing to its own output file."
elif [ "$hw_n" -gt 3 ]; then echo "Many tools use one core unless told otherwise. Run slow, independent work side by side, up to $((hw_n*3/4)) at once, each writing to its own output file."; fi
true"""
HW_NOTE_1 = "Many tools use one core unless told otherwise. Run slow, independent work side by side, up to $((hw_n*3/4)) at once, each writing to its own output file."
HW_NOTE_2 = "Builds, tests and loops use one core unless told otherwise. From the first run, have them use up to $((hw_n*3/4)) at once (make -j, xargs -P, a process pool in a saved script, or the tool's own option), with each job writing to its own output file."
if "hw_note2" in ON:
    HW_NOTE_CMD = HW_NOTE_CMD.replace(HW_NOTE_1, HW_NOTE_2)


def parse_hw(text):
    """Turn a .hw file into plain numbers. cores_used near hw cores = limited by the processor; near 0 = waiting."""
    rows = {l.split()[0]: l.split()[1:] for l in (text or "").splitlines() if l.strip()}
    if "start" not in rows:
        return {}
    a, b = rows["start"], rows.get("end")
    f = lambda x: float(x) if x not in ("-", "") else None
    d = {"cores": int(a[1]), "cores_shown": int(a[2]), "start": f(a[0])}
    if b:
        sec = f(b[0]) - f(a[0])
        d["sec"] = round(sec, 3)
        if f(a[3]) is not None and f(b[3]) is not None:
            cpu = (f(b[3]) - f(a[3])) / 1e6
            d.update(cpu_sec=round(cpu, 3), cores_used=round(cpu / sec, 2) if sec > 0 else None,
                     held_back_sec=round((f(b[5]) - f(a[5])) / 1e6, 3) if f(a[5]) is not None else None)
        d["mem_peak_so_far_mb"] = round(f(b[6]) / 1048576) if f(b[6]) is not None else None
    return d


HW_LATE_CMD = 'for f in /tmp/v3_scratch/job_*.hw; do [ -f "$f" ] && { echo "== $f"; cat "$f"; }; done 2>/dev/null; true'


def log_late(logs_dir, text):
    """Commands that outlived their wait: record how long they really ran."""
    import json
    try:
        open_jobs = {r["job"] for r in map(json.loads, open(os.path.join(str(logs_dir), "commands.jsonl"))) if r.get("kind") == "command" and "sec" not in r}
    except (OSError, ValueError):
        return
    for part in (text or "").split("== ")[1:]:
        name, _, body = part.partition("\n")
        job = name.strip().rsplit("job_", 1)[-1][:-3]
        if job in open_jobs:
            h = parse_hw(body)
            log_cmd(logs_dir, kind="late_end", job=job, finished="sec" in h, **h)


def hw_foot(h, slow=10):
    """A plain fact after a slow command that left most of the machine idle. Nothing after quick ones."""
    if not h or not h.get("sec") or h["sec"] < slow or h.get("cores_used") is None or h["cores"] < 2:
        return ""
    u = h["cores_used"]
    return f"\n[took {h['sec']:.0f}s, used {u:.1f} of {h['cores']} cores]" if u < h["cores"] * 0.6 else ""


def log_cmd(logs_dir, **row):
    import json
    try:
        with open(os.path.join(str(logs_dir), "commands.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError:
        pass


# A command that uses no processor time and prints nothing for 20 s is probably stuck. Hand control back; it keeps running.
NET_FN = r"""net_wait() { pg=$(cat "$1.pid" 2>/dev/null); [ -n "$pg" ] || return 1
[ -r /proc/net/tcp ] || { grep -q . "$1.net" 2>/dev/null; return; }
ino=$(cat /proc/net/tcp /proc/net/tcp6 2>/dev/null | awk '($4=="01"||$4=="02") && $3 !~ /^(......7F|00000000000000000000000001000000|0000000000000000FFFF0000......7F):/ {print "socket:["$10"]"}')
[ -n "$ino" ] || return 1
for d in $(cat /proc/[0-9]*/stat 2>/dev/null | awk -v g="$pg" '{p=$1; n=$0; sub(/.*\) /,"",n); split(n,f," "); par[p]=f[2]; grp[p]=f[3]} END{for(p in par){q=p; k=0; while(q>1 && k++<200){if(q==g||grp[q]==g){print p; break} q=par[q]}}}'); do
ls -l /proc/$d/fd 2>/dev/null | grep -qF "$ino" && return 0; done; return 1; }
"""

IDLE_FN = r"""idle_sig() { pg=$(cat "$1.pid" 2>/dev/null); [ -n "$pg" ] || { echo "none $i"; return; }
if [ -r /proc/self/stat ]; then u=$(cat /proc/[0-9]*/stat 2>/dev/null | awk -v g="$pg" '{p=$1; n=$0; sub(/^[^(]*\(/,"",n); c=n; sub(/\).*/,"",c); sub(/.*\) /,"",n); split(n,f," "); par[p]=f[2]; grp[p]=f[3]; cpu[p]=f[12]+f[13]+f[14]+f[15]; nm[p]=c} END{for(p in par){q=p; k=0; while(q>1 && k++<200){if(q==g||grp[q]==g){s+=cpu[p]; if(nm[p]=="sleep") z=1; break} q=par[q]}} print z?"sleep":int(s/3)}')
else u=$(cat "$1.sig" 2>/dev/null); u=${u:-none $i}; fi
case "$u" in sleep) echo "sleep $i";; *) echo "$u $(cat "$1.out" "$1.err" 2>/dev/null | wc -c)";; esac; }
"""


def one_trip_script(cmd, d, job_id, wait_sec):
    """Same detached job as before (own session, same files), but written, started, waited on and read in one call."""
    import base64, shlex
    j = f"{d}/job_{job_id}"
    wrap = (
        "#!/bin/sh\n" f"echo $$ > {j}.pid\n" + hw_before(j) +
        "if command -v bash >/dev/null 2>&1; then\n" f"  bash {j}.sh </dev/null >{j}.out 2>{j}.err\n"
        "else\n" f"  sh {j}.sh </dev/null >{j}.out 2>{j}.err\n" "fi\n"
        "rc=$?\n" + hw_after(j) + f"printf '%s\\n' \"$rc\" > {j}.rc.tmp\n" f"mv {j}.rc.tmp {j}.rc\n"
    )
    b = lambda t: base64.b64encode(t.encode()).decode()
    n = max(1, int(wait_sec))
    idle = f"if [ $((i % 25)) -eq 0 ]; then now=$(idle_sig {j}); [ \"$now\" != \"$last\" ] && {{ last=$now; q=$(date +%s); }}; [ $(( $(date +%s) - q )) -ge 20 ] && {{ {'if net_wait ' + j + '; then q=$(date +%s); else : > ' + j + '.idle; break; fi' if 'net_wait' in ON else ': > ' + j + '.idle; break'}; }}; fi; " if "idle_back" in ON else ""
    return (
        f"mkdir -p {d} && printf %s {b(cmd)} | base64 -d > {j}.sh && printf %s {b(wrap)} | base64 -d > {j}.wrap.sh && : > {j}.out && : > {j}.err || exit 97\n"
        f"if command -v setsid >/dev/null 2>&1; then setsid sh {j}.wrap.sh </dev/null >/dev/null 2>&1 &\n"
        f"elif command -v python3 >/dev/null 2>&1; then python3 -c {shlex.quote(PY_SETSID)} {j}.wrap.sh </dev/null >/dev/null 2>&1 &\n"
        f"else nohup sh {j}.wrap.sh </dev/null >/dev/null 2>&1 & fi\n"
        + ((NET_FN if "net_wait" in ON else "") + IDLE_FN + "q=$(date +%s); last=\n" if "idle_back" in ON else "") +
        f"e=$(( $(date +%s) + {n} )); i=0\n"
        f"while [ ! -f {j}.rc ]; do i=$((i+1)); if [ $i -lt 40 ]; then sleep 0.03 2>/dev/null || sleep 1; else sleep 0.2 2>/dev/null || sleep 1; fi; [ $(date +%s) -ge $e ] && break; {idle}done\n"
        f"echo __ONE__; cat {j}.pid 2>/dev/null || echo; echo __RC__; cat {j}.rc 2>/dev/null; echo __OUT__; base64 < {j}.out; echo __ERR__; base64 < {j}.err; echo __HW__; cat {j}.hw 2>/dev/null; [ -f {j}.idle ] && [ ! -f {j}.rc ] && echo idle; echo __END__"
    )


def parse_one_trip(text):
    import base64
    m = re.search(r"__ONE__\n(.*?)\n?__RC__\n(.*?)__OUT__\n(.*?)__ERR__\n(.*?)__HW__\n(.*?)__END__", text or "", re.S)
    if not m:
        return None
    dec = lambda t: base64.b64decode("".join(t.split())).decode("utf-8", "replace")
    rc = m.group(2).strip()
    return {"pid": m.group(1).strip(), "rc": int(rc) if rc.lstrip("-").isdigit() else None, "out": dec(m.group(3)), "err": dec(m.group(4)), "hw": parse_hw(m.group(5)), "idle": bool(re.search(r"^idle$", m.group(5), re.M))}


# ---- fresh Ember on saved work. RAGE_AUDIT = "on" plus any of see,list,tests ----
AUDIT = {s for s in os.environ.get("RAGE_AUDIT", "").split(",") if s}


def audit_instruction(task):
    if not AUDIT:
        return task
    p = [
        "Another engineer worked on the task below and says it is finished. Their work is in this container. "
        "Find out whether every requirement is really met, and fix what is not.",
        "Evidence rule: only call something a problem if you can show both (1) the exact words of the task it breaks and "
        "(2) a command you ran with its real output proving it. If you cannot show both, leave that part alone. Keep everything that already works.",
    ]
    if "see" in AUDIT:
        p.append("Their full work history (thinking, commands, results) is in /tmp/first_history.txt.")
    if "list" in AUDIT:
        p.append("Start by writing every requirement to /tmp/requirements.md as a numbered list in the task's own words. Then check each one and note the result.")
    if "tests" in AUDIT:
        p.append("Before you rely on their tests, write your own from the task text in /tmp/fresh_tests, including unusual and bad input, and run them against the work.")
    p.append('At the end write /tmp/findings.json: a list of {"task_words", "command", "output", "fixed"} with one entry per real problem, or [] if there were none.')
    return "\n\n".join(p) + "\n\n=== THE TASK ===\n" + task


# ---- first look: what Ember does by itself at the start of nearly every task, done once by the harness ----
def named_paths(task):
    """File and folder names written in the task text, in order."""
    out = []
    for m in re.findall(r"[A-Za-z0-9_.~/-]*[A-Za-z0-9_-]+(?:/[A-Za-z0-9_.-]+)+/?|/[A-Za-z0-9_.-]+/?|\b[A-Za-z0-9_-]+\.[A-Za-z][A-Za-z0-9]{0,8}\b", task):
        m = m.rstrip("./") or m
        if m not in out and len(m) > 1:
            out.append(m)
    return out[:60]


def first_look_cmd(task, total=30000, per=8000):
    import shlex
    names = " ".join(shlex.quote(n) for n in named_paths(task))
    cmd = r"""
W=$(pwd); P="( -name .git -o -name node_modules -o -name __pycache__ -o -name .venv -o -name site-packages -o -name .next -o -name Pods -o -name .gradle ) -prune -o"
set -f
L=$(mktemp 2>/dev/null || echo /tmp/.fl$$); D=$L.d; A=$L.a; : > $L; : > $D; : > $A
[ "$W" != / ] && echo "$W" > $D
for n in __NAMES__; do
  if [ -f "$n" ]; then echo "$n" >> $L
  elif [ -d "$n" ]; then case "$n" in /|/usr*|/etc*|/bin*|/lib*|/proc*|/sys*|/dev*|/tmp|/var*|/opt|/home|/root) ;; "$W"*) ;; /*) echo "$n" >> $D;; esac
  else case "$n" in */*) ;; *) echo "?$n" >> $L;; esac; fi
done
echo "Working folder: $W"; for d in $(sort -u $D | head -6); do
  find "$d" -maxdepth 6 $P -type f -exec wc -c {} + 2>/dev/null | grep -v ' total$' | sort -k2 > $D.1; cat $D.1 >> $A
  c=$(wc -l < $D.1); echo; echo "--- files in $d ($c) ---"
  if [ "$c" -le 200 ]; then cat $D.1; else awk -v d="${d%/}/" '{f=$0; sub(/^ *[0-9]+ /,"",f); r=substr(f,length(d)+1); i=index(r,"/"); if(i) n[substr(r,1,i)]++; else o[r]=1} END{for(k in n) print d k " (" n[k] " files)"; for(k in o) print d k}' $D.1 | sort | head -80; fi
done
awk -v w="$W" -v per=__PER__ -v tot=__TOTAL__ '
 FNR==NR{x=$0; sub(/^ */,"",x); i=index(x," "); z=substr(x,i+1); if(!(z in size)){size[z]=substr(x,1,i-1)+0; all[++m]=z} next}
 {n=$0; if(substr(n,1,1)=="?"){n="/" substr(n,2); c=0; for(i=1;i<=m&&c<2;i++) if(substr(all[i],length(all[i])-length(n)+1)==n){want[++q]=all[i]; c++}}
  else {sub(/^\.\//,"",n); if(substr(n,1,1)!="/") n=w "/" n; want[++q]=n}}
 END{for(i=1;i<=m;i++) if(tolower(all[i]) ~ /\/readme[^\/]*$/) want[++q]=all[i]
  if(m<=200) for(i=1;i<=m;i++) if(size[all[i]]<9000) want[++q]=all[i]
  for(i=1;i<=q;i++){f=want[i]; if(f in done) continue; done[f]=1; if(size[f]>0||!(f in size)) print f}}' $A $L | grep -viE '(^|/)(\.env[^/]*|\.npmrc|\.netrc|\.pypirc|[^/]*(credential|secret|service-?account|id_rsa|id_ed25519)[^/]*|[^/]*\.(pem|key|p12|pfx|keystore|jks))$' | head -120 | tr '\n' '\0' | xargs -0 grep -Il . 2>/dev/null | tr '\n' '\0' | xargs -0 wc -c 2>/dev/null | grep -v ' total$' | awk -v per=__PER__ -v tot=__TOTAL__ '{x=$0; sub(/^ */,"",x); i=index(x," "); s=substr(x,1,i-1)+0; k=s>per?per:s; if(t+k<=tot){t+=k; print k, s, substr(x,i+1)}}' > $L.p
while read -r k s f; do if [ $k -lt $s ]; then echo; echo "=== $f (first $k of $s bytes)"; head -c $k "$f"; echo; else echo; echo "=== $f"; cat "$f"; fi; done < $L.p
rm -f $L $L.p $D $D.1 $A
"""
    return cmd.replace("__NAMES__", names or '""').replace("__PER__", str(per)).replace("__TOTAL__", str(total))


ENV_FACTS_CMD = r"""echo; echo '--- installed ---'; for c in python3 pip node npm go cargo rustc java gcc g++ make cmake git jq sqlite3 psql R ruby perl php curl rg; do command -v $c >/dev/null 2>&1 && printf '%s ' $c; done; echo; python3 --version 2>&1; node --version 2>/dev/null; (python3 -m pip list --format=freeze 2>/dev/null | head -60 | tr '\n' ' '); echo; q=$(cut -d' ' -f1 /sys/fs/cgroup/cpu.max 2>/dev/null); m=$(cat /sys/fs/cgroup/memory.max 2>/dev/null); case "$q" in ''|max) q=$(nproc 2>/dev/null);; *) q=$((q/100000));; esac; case "$m" in ''|max) m=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo);; *) m=$((m/1073741824));; esac; echo "cpus $q, memory ${m}GB" """


def orient_cmd(task):
    c = first_look_cmd(task) if "first_look" in ON else OVERVIEW_CMD if "overview" in ON else "pwd && ls -la"
    return c + ("\n" + ENV_FACTS_CMD if "env_facts" in ON else "") + ("\n" + HW_NOTE_CMD if "hw_note" in ON else "")
