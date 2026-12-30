"""rage --set-key   save the OpenRouter key (typed by the person, never shown)
rage --check     is everything ready? Costs nothing.
rage --version"""
import getpass, json, os, platform, subprocess, sys, tempfile
from pathlib import Path

VERSION = "3.8.0-public"


def set_key():
    from rage_core.autotuner import CONFIG_PATH, save_settings
    if not sys.stdin.isatty():
        raise SystemExit("Run this in your own terminal window, so the key is typed by you and not passed through a chat.")
    key = getpass.getpass("Paste your OpenRouter key (nothing will show), then press Enter: ").strip()
    if not key:
        raise SystemExit("No key given. Nothing was changed.")
    save_settings({"openrouter_api_key": key})
    print(f"Saved to {CONFIG_PATH}, readable only by you. Now run: rage --check")


def check():
    import httpx
    from rage_core.autotuner import get_openrouter_api_key
    from rage_core.proxy import OPENROUTER_BASE_URL
    from rage_core.shell_sandbox import sandbox_argv, sandbox_status
    bad = []

    def line(ok, what, fix=""):
        print(("ok    " if ok else "FIX   ") + what + ("" if ok or not fix else f"\n      {fix}"))
        if not ok:
            bad.append(what)

    line(True, f"RAGE Code {VERSION}, Python {platform.python_version()}, {platform.system()} {platform.machine()}")
    with tempfile.TemporaryDirectory(dir=Path.home()) as d:
        on = sandbox_status(d, "workspace_write") == "on"
        if on:
            put = lambda target, mode: subprocess.run(sandbox_argv(d, f"echo x > '{target}'", mode), capture_output=True).returncode == 0
            other = Path.home() / f".rage-check-{os.getpid()}"
            inside, outside, ro = put(d + "/a", "workspace_write"), put(other, "workspace_write"), put(d + "/b", "qa_readonly")
            other.unlink(missing_ok=True)
            line(inside and not outside and not ro, "safety sandbox: can write in the project, not elsewhere in the home folder, and not at all in read-only", f"inside={inside} outside={outside} read-only={ro}")
        else:
            line(False, "safety sandbox is not available", "Linux or WSL: sudo apt install bubblewrap (Fedora: dnf, Arch: pacman). See AGENTS.md if it is installed and still fails.")
    key = get_openrouter_api_key()
    if not key:
        line(False, "no OpenRouter key", "The person runs this in their own terminal: rage --set-key")
    else:
        try:
            r = httpx.get(OPENROUTER_BASE_URL + "/key", headers={"Authorization": f"Bearer {key}"}, timeout=20)
            left = (r.json().get("data") or {}).get("limit_remaining") if r.status_code == 200 else None
            line(r.status_code == 200, "OpenRouter key works" + (f", ${left:.2f} left on its limit" if isinstance(left, (int, float)) else "") if r.status_code == 200 else f"OpenRouter refused the key (error {r.status_code})", "Make a new key at openrouter.ai/keys, then: rage --set-key")
        except Exception as e:
            line(False, f"could not reach OpenRouter ({type(e).__name__})", "Check the internet connection.")
    print("info  optional API keys for rage-tools: brave_api_key, wolfram_app_id, fred_api_key in ~/.config/rage-code/config.json")
    print("\nReady." if not bad else "\nNot ready yet.")
    if bad:
        raise SystemExit(1)


def handled(args):
    if not args or args[0] not in ("--set-key", "--check", "--version"):
        return False
    {"--set-key": set_key, "--check": check, "--version": lambda: print("RAGE Code", VERSION)}[args[0]]()
    return True
