#!/bin/sh
# Sets up RAGE Code inside this folder. Needs no admin rights.
#   ./install.sh                install core harness (Fast, Auto Cascade, Deep)
#   ./install.sh --local-tools  also install optional local-model & API toolbelt deps
#   ./install.sh --claude       also install the Claude Code skill in ~/.claude/skills/rage-code
set -e
here=$(cd "$(dirname "$0")" && pwd); cd "$here"
case "$(uname -s)" in Darwin|Linux) ;; *) echo "On Windows, run this inside WSL."; exit 1;; esac
want_local=0
want_claude=0
for arg in "$@"; do
  case "$arg" in
    --local-tools) want_local=1 ;;
    --claude) want_claude=1 ;;
  esac
done
if [ ! -x .venv/bin/python ] || ! .venv/bin/python -c 'import fastapi, httpx, pydantic, uvicorn, yaml' 2>/dev/null; then
  rm -rf .venv
  if command -v uv >/dev/null 2>&1; then
    uv venv -q --python ">=3.11" .venv && uv pip install -q --python .venv/bin/python -r requirements.txt
  else
    py=
    for p in python3.14 python3.13 python3.12 python3.11 python3; do
      if command -v "$p" >/dev/null 2>&1 && "$p" -c 'import sys, venv, ensurepip; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then py="$p"; break; fi
    done
    [ -n "$py" ] || { echo "Python 3.11+ with venv is needed. Install uv (docs.astral.sh/uv) or python3-venv."; exit 1; }
    "$py" -m venv .venv && .venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.txt
  fi
fi
if [ "$want_local" -eq 1 ]; then
  if command -v uv >/dev/null 2>&1; then
    uv pip install -q --python .venv/bin/python -r requirements-local-tools.txt
  else
    .venv/bin/python -m pip install -q --disable-pip-version-check -r requirements-local-tools.txt
  fi
fi
chmod +x rage rage-local-model rage-tools
if [ "$want_claude" -eq 1 ]; then
  d="$HOME/.claude/skills/rage-code"; mkdir -p "$d"
  sed "s|RAGE_FOLDER|$here|g" skill/SKILL.md > "$d/SKILL.md"
  echo "Installed Claude Code skill at $d/SKILL.md"
fi
echo "Installed in $here"
./rage --check || true
