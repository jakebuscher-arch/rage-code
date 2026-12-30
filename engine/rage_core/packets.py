"""Hierarchical Archetype Packet Engine & Deterministic Verb+Noun Router.

Provides a fast (<2 ms) deterministic first-pass router that scores reusable
domain-archetype packets by action verbs, domain nouns, multi-word phrases,
and BM25-like term overlap — while keeping the full hierarchical packet tree
browsable and searchable so the local model can verify, combine multiple
packets, or reject a brittle deterministic match and navigate on its own.

Live packets live under `~/.config/rage-code/packets/` (seeded from
`rage_core/default_packets/` on first run so user/Neon edits persist).
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

LIVE_PACKETS_DIR = Path.home() / ".config" / "rage-code" / "packets"
LOCAL_SKILLS_DIR = Path.home() / ".config" / "rage-code" / "skills"
PLUGIN_SKILLS_ROOT = Path.home() / ".config" / "rage-code" / "plugins"
REPO_CARDS_DIR = Path.home() / ".config" / "rage-code" / "repos"
DEFAULT_PACKETS_DIR = Path(__file__).resolve().parent / "default_packets"
TELEMETRY_LOG_PATH = LIVE_PACKETS_DIR / "_telemetry.jsonl"
HISTORY_DIR = LIVE_PACKETS_DIR / "_history"

# Routine software packets that Qwen 4 already handles natively via core tools (read/search/edit/shell).
# Kept in the library for `browse_packets`, but NEVER auto-injected so specialist packets & Repo Cards stay sharp.
GENERAL_SOFTWARE_PACKETS: set[str] = {
    "engineering/software/bug-diagnosis-and-surgical-fix",
    "engineering/software/feature-design-and-incremental-implementation",
    "engineering/software/code-review-and-bug-hunting-audit",
    "engineering/software/frontend-state-ui-and-accessibility",
    "engineering/software/refactoring-and-test-hardening",
    "engineering/software/architecture-and-system-design",
    "engineering/software/build-tooling-ci-and-release-debugging",
}

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_+#.-]*")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
    "do", "does", "for", "from", "get", "give", "go", "going", "has", "have",
    "he", "her", "here", "him", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "just", "let", "like", "make", "me", "my", "no", "not", "of",
    "on", "one", "or", "our", "out", "put", "really", "say", "she", "should",
    "so", "some", "super", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "thing", "this", "to", "up", "us", "very",
    "want", "was", "we", "were", "what", "when", "where", "which", "who",
    "why", "will", "with", "would", "you", "your",
}

_PACKET_CACHE: tuple[float, list["Packet"]] | None = None


def _stem(token: str) -> str:
    """Lightweight deterministic stemmer (zero external deps, <1 µs/token)."""
    t = token.lower().strip("._-")
    if len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("ing") and len(t) > 5:
        base = t[:-3]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
            base = base[:-1]
        return base
    if t.endswith("ed") and len(t) > 4:
        base = t[:-2]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
            base = base[:-1]
        return base
    if t.endswith("es") and len(t) > 4 and t[-3] in "sxzho":
        return t[:-2]
    if t.endswith("s") and not t.endswith("ss") and len(t) > 3:
        return t[:-1]
    return t


def _tokenize(text: str) -> tuple[set[str], set[str]]:
    raw = {m.group(0).lower() for m in _TOKEN_RE.finditer(text.lower())}
    raw -= _STOPWORDS
    stemmed = {_stem(tok) for tok in raw}
    return raw, stemmed


@dataclass
class Packet:
    id: str
    title: str
    domain: str
    category: str
    summary: str
    verbs: list[str] = field(default_factory=list)
    nouns: list[str] = field(default_factory=list)
    anti_nouns: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    thinking_level: str = "low"
    max_tokens: int = 4096
    context_pullers: list[str] = field(default_factory=list)
    version: int = 1
    body: str = ""
    path: str = ""
    source: str = "packet"  # packet | local_skill | plugin_skill | workspace_skill
    skill_dir: str = ""

    def card(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "title": self.title,
            "domain": self.domain,
            "category": self.category,
            "summary": self.summary,
            "tools": self.tools,
            "thinking_level": self.thinking_level,
            "version": self.version,
            "source": self.source,
        }
        if extra:
            out.update(extra)
        return out


def ensure_packets_seeded(force_missing_only: bool = True) -> Path:
    """Seed `~/.config/rage-code/packets/` with default archetype packets."""
    LIVE_PACKETS_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    if not DEFAULT_PACKETS_DIR.is_dir():
        return LIVE_PACKETS_DIR

    for src in DEFAULT_PACKETS_DIR.rglob("*.md"):
        rel = src.relative_to(DEFAULT_PACKETS_DIR)
        dst = LIVE_PACKETS_DIR / rel
        if not dst.exists() or not force_missing_only:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    return LIVE_PACKETS_DIR


def invalidate_packet_cache() -> None:
    global _PACKET_CACHE
    _PACKET_CACHE = None


def _parse_packet_file(path: Path, root: Path) -> Packet | None:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return None
    if not raw.startswith("---"):
        return None
    parts = raw.split("---", 2)
    if len(parts) < 3:
        return None
    try:
        meta = yaml.safe_load(parts[1]) or {}
    except Exception:
        return None
    if not isinstance(meta, dict):
        return None

    rel_id = path.relative_to(root).with_suffix("").as_posix()
    pkt_id = str(meta.get("id") or rel_id).strip()
    segs = pkt_id.split("/")
    domain = str(meta.get("domain") or (segs[0] if len(segs) >= 1 else "general"))
    category = str(meta.get("category") or (segs[1] if len(segs) >= 2 else "general"))

    return Packet(
        id=pkt_id,
        title=str(meta.get("title") or path.stem.replace("-", " ").title()),
        domain=domain,
        category=category,
        summary=str(meta.get("summary") or "").strip(),
        verbs=[str(v).lower() for v in (meta.get("verbs") or [])],
        nouns=[str(n).lower() for n in (meta.get("nouns") or [])],
        anti_nouns=[str(n).lower() for n in (meta.get("anti_nouns") or [])],
        tools=[str(t) for t in (meta.get("tools") or [])],
        thinking_level=str(meta.get("thinking_level") or "low"),
        max_tokens=int(meta.get("max_tokens") or 4096),
        context_pullers=[str(c) for c in (meta.get("context_pullers") or [])],
        version=int(meta.get("version") or 1),
        body=parts[2].strip(),
        path=str(path),
    )


def _parse_standard_skill_md(path: Path, *, source: str, namespace: str) -> Packet | None:
    """Parse an open-standard `agentskills.io` SKILL.md file (Level-1 metadata + lazy Level-2 body)."""
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    meta: dict[str, Any] = {}
    body = raw.strip()
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) >= 3:
            try:
                parsed = yaml.safe_load(parts[1]) or {}
                if isinstance(parsed, dict):
                    meta = parsed
            except Exception:
                meta = {}
            body = parts[2].strip()

    skill_name = str(meta.get("name") or path.parent.name).strip()
    if not skill_name or skill_name in ("rage-code",):
        return None
    desc = str(meta.get("description") or meta.get("summary") or "").strip()
    if not desc:
        desc = f"Standard Agent Skill: {skill_name}"

    # Extract concise Level-1 noun triggers from skill name + description (never hardcode)
    name_words = [w for w in re.split(r"[^a-z0-9]+", skill_name.lower()) if len(w) >= 3]
    desc_raw, _ = _tokenize(desc[:350])
    # Keep only distinctive domain terms as nouns (avoid noisy generic words)
    generic_skip = {
        "use", "when", "user", "asks", "skill", "tool", "tools", "file", "files", "data",
        "code", "build", "create", "manage", "run", "test", "check", "help", "guide",
        "also", "don't", "dont", "trigger", "mentions", "official", "comprehensive",
        "provides", "instructions", "working", "using", "based", "related", "general",
        "app", "apps", "hosted", "hosting", "local", "server", "version", "latest",
        "project", "website", "site", "page", "deploy", "setup", "basics", "static",
        "device", "devices", "screen", "connect", "connected", "shared", "changes",
        "saved", "error", "errors", "status", "list", "view", "open", "start", "stop",
    }
    nouns = list(dict.fromkeys(name_words + [w for w in sorted(desc_raw) if len(w) >= 4 and w not in generic_skip]))[:18]

    # Note any Level-3 scripts/ or references/ files in the skill directory
    sdir = path.parent
    extras: list[str] = []
    for sub in ("scripts", "references", "assets"):
        sp = sdir / sub
        if sp.is_dir():
            items = sorted(p.name for p in sp.iterdir() if not p.name.startswith("."))[:8]
            if items:
                extras.append(f"{sub}/: {', '.join(items)}")
    if extras:
        body = body + "\n\n## Skill Resources (" + str(sdir) + ")\n- " + "\n- ".join(extras)

    try:
        ver_num = int(str(meta.get("version") or "1").split(".")[0])
    except Exception:
        ver_num = 1
    skill_id = f"skills/{namespace}/{skill_name}"
    return Packet(
        id=skill_id,
        title=skill_name.replace("-", " ").replace("_", " ").title(),
        domain="skills",
        category=namespace,
        summary=desc[:260],
        verbs=[str(v).lower() for v in (meta.get("verbs") or [])],
        nouns=nouns,
        anti_nouns=[],
        tools=[],
        thinking_level=str(meta.get("thinking_level") or "high"),
        max_tokens=24576,
        context_pullers=[],
        version=ver_num,
        body=body,
        path=str(path),
        source=source,
        skill_dir=str(sdir),
    )


def load_all_packets(force_reload: bool = False, workspace: str | None = None) -> list[Packet]:
    global _PACKET_CACHE
    ensure_packets_seeded(force_missing_only=True)
    LOCAL_SKILLS_DIR.mkdir(parents=True, exist_ok=True)
    now = time.time()
    if not force_reload and not workspace and _PACKET_CACHE and (now - _PACKET_CACHE[0]) < 30.0:
        return _PACKET_CACHE[1]

    packets: list[Packet] = []
    seen_ids: set[str] = set()

    # 1. Curated local specialist packets
    for md in sorted(LIVE_PACKETS_DIR.rglob("*.md")):
        if any(part.startswith("_") for part in md.relative_to(LIVE_PACKETS_DIR).parts):
            continue
        pkt = _parse_packet_file(md, LIVE_PACKETS_DIR)
        if pkt and pkt.id not in seen_ids:
            packets.append(pkt)
            seen_ids.add(pkt.id)

    # 2. Local self-evolving standard SKILL.md directories (~/.config/rage-code/skills/*/SKILL.md)
    for sk in sorted(LOCAL_SKILLS_DIR.rglob("SKILL.md")):
        if any(part.startswith("_") for part in sk.relative_to(LOCAL_SKILLS_DIR).parts):
            continue
        pkt = _parse_standard_skill_md(sk, source="local_skill", namespace="local")
        if pkt and pkt.id not in seen_ids:
            packets.append(pkt)
            seen_ids.add(pkt.id)

    # 3. Installed plugin SKILL.md library (Level-1 progressive disclosure, zero prompt bloat!)
    if PLUGIN_SKILLS_ROOT.is_dir():
        for plugin_dir in sorted(PLUGIN_SKILLS_ROOT.iterdir()):
            if not plugin_dir.is_dir() or plugin_dir.name == "rage-code":
                continue
            skills_root = plugin_dir / "skills"
            if not skills_root.is_dir():
                continue
            for sk in sorted(skills_root.rglob("SKILL.md")):
                pkt = _parse_standard_skill_md(sk, source="plugin_skill", namespace=plugin_dir.name)
                if pkt and pkt.id not in seen_ids:
                    packets.append(pkt)
                    seen_ids.add(pkt.id)

    if not workspace:
        _PACKET_CACHE = (now, packets)

    # 4. Optional workspace-local standard skills (.agents/skills or .claude/skills)
    if workspace:
        ws_root = Path(workspace).expanduser().resolve()
        ws_extra: list[Packet] = []
        for rel_dir in (".agents/skills", ".claude/skills", "skills"):
            sroot = ws_root / rel_dir
            if sroot.is_dir():
                for sk in sorted(sroot.rglob("SKILL.md")):
                    pkt = _parse_standard_skill_md(sk, source="workspace_skill", namespace="workspace")
                    if pkt and pkt.id not in seen_ids:
                        ws_extra.append(pkt)
                        seen_ids.add(pkt.id)
        return packets + ws_extra

    return packets


def get_packet_by_id(packet_id: str) -> Packet | None:
    target = packet_id.strip().strip("/").removesuffix(".md")
    for pkt in load_all_packets():
        if pkt.id == target or pkt.id.endswith("/" + target):
            return pkt
    return None


def _term_matches(term: str, lower_text: str, raw_tokens: set[str], stem_tokens: set[str]) -> bool:
    t = term.lower().strip()
    if not t:
        return False
    if " " in t or "-" in t:
        if t in lower_text or t.replace("-", " ") in lower_text:
            return True
    if t in raw_tokens:
        return True
    return _stem(t) in stem_tokens


def route_packets(
    prompt: str,
    workspace: str | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Deterministic Verb+Noun + BM25 pre-router (<2 ms).

    Returns top-k compact candidate cards PLUS a compact hierarchical overview
    of all domains/categories so the model can easily override or combine packets.
    """
    t0 = time.perf_counter()
    packets = load_all_packets(workspace=workspace)
    lower_text = prompt.lower()
    raw_tokens, stem_tokens = _tokenize(prompt)

    # Light document frequency for summary/title TF-IDF bonus
    doc_freq: dict[str, int] = {}
    pkt_doc_stems: list[set[str]] = []
    for p in packets:
        _, st = _tokenize(f"{p.title} {p.summary} {' '.join(p.nouns)}")
        pkt_doc_stems.append(st)
        for s in st:
            doc_freq[s] = doc_freq.get(s, 0) + 1
    n_docs = max(len(packets), 1)

    # Detect whether workspace looks like a code repository
    ws_is_code = False
    if workspace:
        ws_path = Path(workspace).expanduser()
        if ws_path.is_dir() and ws_path.resolve() not in (Path.home().resolve(), Path("/")):
            for marker in ("package.json", "pyproject.toml", "Cargo.toml", "go.mod", ".git"):
                if (ws_path / marker).exists():
                    ws_is_code = True
                    break

    scored: list[tuple[float, Packet, list[str], list[str]]] = []
    for p, doc_stems in zip(packets, pkt_doc_stems):
        matched_verbs = [
            v for v in p.verbs if _term_matches(v, lower_text, raw_tokens, stem_tokens)
        ]
        matched_nouns = [
            n for n in p.nouns if _term_matches(n, lower_text, raw_tokens, stem_tokens)
        ]
        anti_hits = [
            a for a in p.anti_nouns if _term_matches(a, lower_text, raw_tokens, stem_tokens)
        ]

        # Noun weight dominates; verb+noun synergy adds clear separation
        score = 0.0
        for n in matched_nouns:
            score += 4.2 if (" " in n or "-" in n) else 3.2
        score += min(len(matched_verbs), 4) * 1.35
        if matched_verbs and matched_nouns:
            score += 2.6

        # IDF-weighted overlap on title + summary + nouns
        overlap = stem_tokens & doc_stems
        for tok in overlap:
            idf = math.log((n_docs + 1.0) / (doc_freq.get(tok, 1) + 0.5)) + 0.5
            score += 0.65 * idf

        # Soft anti-noun penalty (never hard-blocks, just demotes false positives)
        score -= len(anti_hits) * 2.5

        # Require product/platform grounding for broad installed plugin SKILL.md entries so generic
        # words (e.g., "app" + "hosted", "map", "share", "data" + "connect") never let
        # third-party plugin skills hijack unrelated tasks.
        if p.source == "plugin_skill":
            _generic_ns = {
                "plugin", "plugins", "science", "scientific", "literature", "structural",
                "biology", "chemistry", "genomics", "modern", "web", "guidance", "google",
                "platform", "overview", "cli", "dev", "tools", "basics", "app", "hosting",
                "device", "hub", "data", "connect", "screen", "preview", "local", "remote",
                "config", "rules", "auth", "storage", "database", "client", "server",
                "debug", "debugging", "audit", "viewer", "checker", "search", "fetch", "query",
                "map", "maps", "share", "store", "state", "route", "test", "sync", "log",
            }
            ns_tokens = [
                w for w in re.split(r"[^a-z0-9]+", f"{p.category} {p.id.split('/')[-1]}".lower())
                if len(w) >= 3 and w not in _generic_ns
            ]
            exact_skill_name = p.id.split("/")[-1].replace("-", " ").lower()
            has_exact_name = len(exact_skill_name) >= 5 and exact_skill_name in lower_text
            has_anchor = has_exact_name or any(
                _term_matches(tok, lower_text, raw_tokens, stem_tokens) for tok in ns_tokens[:4]
            )
            if not has_exact_name and (not has_anchor or len(matched_nouns) < 2):
                score *= 0.15

        # Prevent non-software packets (e.g. equity valuation, anatomy, unrelated SDKs) from
        # bleeding into active code-repo bug fixes while preserving full engineering/science
        # packet routing whenever the prompt actually asks an engineering/finance/domain question.
        _non_sw_domain_cue = bool(
            re.search(
                r"\b(mpa|gpa|psi|ksi|kn|n-m|ft-lb|nec\b|awg|ampacity|voltage drop|beam|truss|torsion|"
                r"moment of inertia|reynolds|thermodynamics|enthalpy|heat transfer|wacc|dcf|10-k|10-q|"
                r"edgar|ebitda|yield curve|fred\b|milp|simplex|linear program)\b",
                lower_text,
            )
        )
        if ws_is_code:
            if p.category == "software" and matched_nouns:
                score += 0.8
            elif p.category != "software" and not _non_sw_domain_cue:
                score *= 0.25

        scored.append((round(score, 2), p, matched_verbs[:5], matched_nouns[:6]))

    scored.sort(key=lambda item: item[0], reverse=True)

    top_cards: list[dict[str, Any]] = []
    for sc, p, m_verbs, m_nouns in scored:
        if sc < 2.0:
            break
        # Specialist-Only Router: skip generic routine-coding packets from automatic routing
        # (they stay browsable via `browse_packets`, while true specialist gap-knowledge packets surface cleanly)
        if p.id in GENERAL_SOFTWARE_PACKETS:
            continue
        conf = "high" if sc >= 9.5 else ("medium" if sc >= 5.0 else "low")
        # Never pad medium/high matches with low-confidence noise (e.g., stray plugin skills)
        if conf == "low" and top_cards and top_cards[0]["confidence"] in ("high", "medium"):
            break
        top_cards.append(
            p.card(
                {
                    "score": sc,
                    "confidence": conf,
                    "matched_verbs": m_verbs,
                    "matched_nouns": m_nouns,
                }
            )
        )
        if len(top_cards) >= top_k:
            break

    # Clean fallback: when no specialist archetype matches cleanly (< 2.0), route to
    # deep-web-research-and-fact-verification instead of returning an unrelated 0-score packet.
    used_fallback = False
    if not top_cards or float(top_cards[0].get("score") or 0.0) < 2.0:
        fallback_pkt = get_packet_by_id("research-and-humanities/deep-web-research-and-fact-verification")
        if fallback_pkt and not any(c["id"] == fallback_pkt.id for c in top_cards):
            used_fallback = True
            top_cards.insert(
                0,
                fallback_pkt.card(
                    {
                        "score": 0.0,
                        "confidence": "fallback",
                        "matched_verbs": [],
                        "matched_nouns": [],
                    }
                ),
            )
            top_cards = top_cards[:top_k]

    # Compact hierarchical domain/category index (so Qwen always knows the full map)
    hierarchy: dict[str, dict[str, list[str]]] = {}
    for p in packets:
        hierarchy.setdefault(p.domain, {}).setdefault(p.category, []).append(p.id)

    needs_network = any(
        t in ("web_search", "web_fetch", "stock_lookup", "browser_drive")
        for c in top_cards[:2]
        for t in (c.get("tools") or [])
    )
    needs_workspace = any(
        t == "workspace_files"
        for c in top_cards[:1]
        if c.get("confidence") == "high" and float(c.get("score") or 0.0) >= 12.0
        for t in (c.get("tools") or [])
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "elapsed_ms": elapsed_ms,
        "total_packets": len(packets),
        "top_matches": top_cards,
        "used_fallback": used_fallback,
        "hierarchy": hierarchy,
        "needs_network": needs_network,
        "needs_workspace": needs_workspace,
    }


def browse_packet_tree(prefix: str = "") -> str:
    """Return a clean indented sitemap of the packet hierarchy (optional prefix filter)."""
    packets = load_all_packets()
    norm = prefix.strip().strip("/").lower()
    filtered = [
        p for p in packets if not norm or p.id.lower().startswith(norm) or p.domain.lower() == norm
    ]
    if not filtered:
        return f"No packets found under '{prefix}'. Call `rage-tools packet tree` with no args for the full tree."

    tree: dict[str, dict[str, list[Packet]]] = {}
    for p in filtered:
        tree.setdefault(p.domain, {}).setdefault(p.category, []).append(p)

    lines: list[str] = []
    for domain in sorted(tree):
        lines.append(f"{domain}/")
        for cat in sorted(tree[domain]):
            lines.append(f"  {cat}/")
            for p in sorted(tree[domain][cat], key=lambda x: x.id):
                tools_str = ", ".join(p.tools) if p.tools else "general"
                lines.append(f"    - {p.id} — {p.title} [{tools_str}]")
                lines.append(f"      {p.summary}")
    return "\n".join(lines)


def search_packets(query: str, limit: int = 8) -> list[dict[str, Any]]:
    """Full-text + verb/noun search across all packets."""
    packets = load_all_packets()
    q_lower = query.lower().strip()
    raw_q, stem_q = _tokenize(q_lower)
    hits: list[tuple[float, Packet]] = []
    for p in packets:
        haystack = f"{p.id} {p.title} {p.summary} {' '.join(p.verbs)} {' '.join(p.nouns)} {p.body[:1200]}".lower()
        _, h_stems = _tokenize(haystack)
        score = 0.0
        if q_lower and q_lower in haystack:
            score += 6.0
        score += len(raw_q & set(p.nouns)) * 3.0
        score += len(stem_q & h_stems) * 1.2
        if score > 0:
            hits.append((round(score, 2), p))
    hits.sort(key=lambda x: x[0], reverse=True)
    return [p.card({"score": sc}) for sc, p in hits[:limit]]


def _run_context_puller(name: str, workspace: str | None) -> str | None:
    """Safely run a deterministic workspace context puller (fast + size-bounded)."""
    if not workspace:
        return None
    ws = Path(workspace).expanduser()
    if not ws.is_dir() or ws.resolve() in (Path.home().resolve(), Path("/")):
        return None

    try:
        if name == "workspace_overview":
            lines: list[str] = [f"Workspace: {ws}"]
            entries = sorted(
                e.name + ("/" if e.is_dir() else "")
                for e in ws.iterdir()
                if not e.name.startswith(".") or e.name in (".github",)
            )[:35]
            lines.append("Top entries: " + ", ".join(entries))
            pkg = ws / "package.json"
            if pkg.is_file():
                try:
                    data = json.loads(pkg.read_text(encoding="utf-8"))
                    scripts = data.get("scripts") or {}
                    if scripts:
                        lines.append(
                            "package.json scripts: "
                            + ", ".join(f"{k}={v}" for k, v in list(scripts.items())[:14])
                        )
                except Exception:
                    pass
            pyp = ws / "pyproject.toml"
            if pyp.is_file():
                lines.append("pyproject.toml:\n" + pyp.read_text(encoding="utf-8", errors="replace")[:700])
            if (ws / ".git").exists():
                branch = subprocess.check_output(
                    ["git", "-C", str(ws), "branch", "--show-current"],
                    text=True, stderr=subprocess.DEVNULL, timeout=1.5,
                ).strip()
                st = subprocess.check_output(
                    ["git", "-C", str(ws), "status", "-s"],
                    text=True, stderr=subprocess.DEVNULL, timeout=1.5,
                ).strip()
                lines.append(f"Git branch: {branch}")
                if st:
                    lines.append("Modified files:\n" + "\n".join(st.splitlines()[:20]))
            return "\n".join(lines)[:3200]

        if name == "playwright_setup":
            chunks: list[str] = []
            for rel in ("playwright.config.ts", "playwright.config.js", "tests/local-only.ts", "tests/dispatch-fixture.ts"):
                p = ws / rel
                if p.is_file():
                    chunks.append(f"--- {rel} ---\n" + p.read_text(encoding="utf-8", errors="replace")[:1600])
            return "\n\n".join(chunks)[:3800] if chunks else None

        if name == "db_schema_hint":
            chunks = []
            for rel in ("src/services/db.ts", "prisma/schema.prisma", "supabase/config.toml"):
                p = ws / rel
                if p.is_file():
                    txt = p.read_text(encoding="utf-8", errors="replace")
                    if rel.endswith("db.ts"):
                        tbls = [ln.strip() for ln in txt.splitlines() if "Table<" in ln]
                        chunks.append(f"--- {rel} Dexie tables ---\n" + "\n".join(tbls[:35]))
                    else:
                        chunks.append(f"--- {rel} ---\n" + txt[:1600])
            mig = ws / "supabase" / "migrations"
            if mig.is_dir():
                migs = sorted(f.name for f in mig.iterdir() if f.is_file())[-10:]
                chunks.append("Recent supabase/migrations: " + ", ".join(migs))
            return "\n\n".join(chunks)[:3500] if chunks else None

        if name == "git_recent_diff":
            if not (ws / ".git").exists():
                return None
            stat = subprocess.check_output(
                ["git", "-C", str(ws), "diff", "--stat"],
                text=True, stderr=subprocess.DEVNULL, timeout=1.5,
            ).strip()
            log = subprocess.check_output(
                ["git", "-C", str(ws), "log", "--oneline", "-n", "6"],
                text=True, stderr=subprocess.DEVNULL, timeout=1.5,
            ).strip()
            return f"Recent commits:\n{log}\n\nUncommitted diff --stat:\n{stat or '(clean)'}"[:2500]
    except Exception:
        return None
    return None


def hydrate_packets(packet_ids: list[str], workspace: str | None = None) -> dict[str, Any]:
    """Load full playbook text + deterministic context pullers for 1 or more packets."""
    loaded: list[dict[str, Any]] = []
    missing: list[str] = []
    pulled_context: dict[str, str] = {}
    seen_pullers: set[str] = set()

    for pid in packet_ids:
        pkt = get_packet_by_id(pid)
        if not pkt:
            missing.append(pid)
            continue
        loaded.append(
            {
                **pkt.card(),
                "body": pkt.body,
                "context_pullers": pkt.context_pullers,
            }
        )
        for puller in pkt.context_pullers:
            if puller not in seen_pullers:
                seen_pullers.add(puller)
                ctx = _run_context_puller(puller, workspace)
                if ctx:
                    pulled_context[puller] = ctx

    return {
        "loaded": loaded,
        "missing": missing,
        "pulled_context": pulled_context,
    }


def format_routing_brief(route_result: dict[str, Any], workspace: str | None = None) -> str:
    """Compact prompt header giving Qwen the top deterministic matches + tree escape hatch."""
    matches = route_result.get("top_matches") or []
    hierarchy = route_result.get("hierarchy") or {}

    lines = [
        "[LOCAL QWEN STUDIO — PACKET ROUTER & DETERMINISTIC TOOLBELT]",
        "You have real local & online tools via `rage-tools` (run with `run_command`):",
        "  • `rage-tools packet load <id> [id2 ...]` — load full playbook(s), mental models & workspace context",
        "  • `rage-tools packet tree [domain]` — browse the full hierarchical packet tree if the top matches don't fit",
        "  • `rage-tools packet search \"<query>\"` — search all packets by topic",
        "  • `rage-tools solve` (via stdin heredoc or `-c`) — Python with `pint` (unit-checked!), `sympy`, `scipy`, `numpy`, `pandas`, `duckdb`",
        "  • `rage-tools search \"<query>\"` / `rage-tools fetch \"<url>\"` — live web search & clean page reader",
        "  • `rage-tools stock <TICKER> [--detail full]` — live stock quote, ratios & financial statements (`yfinance`)",
        "  • `rage-tools browser \"<url>\" [--js ... --screenshot ...]` — headless Chromium for JS-rendered sites/calculators",
        "",
        "Top deterministic packet matches for this request (pick the best 1–2, OR browse/search the tree if none fit):",
    ]
    if matches:
        for i, m in enumerate(matches, 1):
            tools_s = ", ".join(m.get("tools") or [])
            lines.append(
                f"  {i}. `{m['id']}` ({m['confidence']} match, score {m['score']}) — {m['title']}"
            )
            lines.append(f"     {m['summary']} [tools: {tools_s}]")
    else:
        lines.append("  (No strong deterministic match — browse `rage-tools packet tree` or use `rage-tools search` / `solve` directly.)")

    domains_line = ", ".join(
        f"{d} ({'/'.join(sorted(cats.keys()))})" for d, cats in sorted(hierarchy.items())
    )
    lines.append(f"Packet domains available: {domains_line}")
    if workspace:
        lines.append(f"When loading a software/workspace packet, pass: `--workspace \"{workspace}\"`")
    lines.append(
        "Workflow: Pick the best 1–2 packets (load with `packet load`), or browse/search the tree if none fit. "
        "NEVER do multi-step math/units in your head (use Python `solve` with `pint`). "
        "For factual, regional, scientific, or historical claims where signs, dates, or specs could be misremembered, "
        "run 1 quick web search (~1s) BEFORE answering."
    )
    return "\n".join(lines)


def record_telemetry(entry: dict[str, Any]) -> None:
    """Append a turn record to `_telemetry.jsonl` for Neon-on-High self-compounding evolution."""
    try:
        LIVE_PACKETS_DIR.mkdir(parents=True, exist_ok=True)
        payload = {"ts": time.time(), **entry}
        with TELEMETRY_LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except OSError:
        pass


def read_recent_telemetry(limit: int = 30) -> list[dict[str, Any]]:
    if not TELEMETRY_LOG_PATH.exists():
        return []
    try:
        lines = TELEMETRY_LOG_PATH.read_text(encoding="utf-8").splitlines()
        out: list[dict[str, Any]] = []
        for ln in lines[-limit:]:
            ln = ln.strip()
            if not ln:
                continue
            try:
                out.append(json.loads(ln))
            except Exception:
                continue
        return out
    except OSError:
        return []


def load_repo_card(workspace: str | None) -> str:
    """Return standard repo guidance (`AGENTS.md` / `CLAUDE.md`) merged with any learned
    Repo Memory Card (`~/.config/rage-code/repos/<slug>.md`), or a fast manifest header."""
    if not workspace:
        return ""
    root = Path(workspace).expanduser().resolve()
    if not root.is_dir():
        return ""

    sections: list[str] = []

    # 1. Standard repo-root AGENTS.md (OpenAI/Anthropic/Google open convention), fallback CLAUDE.md / GEMINI.md
    for std_name in ("AGENTS.md", "CLAUDE.md", "GEMINI.md"):
        std_path = root / std_name
        if std_path.is_file():
            try:
                txt = std_path.read_text(encoding="utf-8", errors="replace").strip()
                if txt:
                    sections.append(f"[{std_name}]\n{txt[:1400]}")
                    break
            except OSError:
                pass

    # 2. Learned per-repo memory card (complements AGENTS.md with local verification commands & gotchas)
    slug = re.sub(r"[^a-z0-9]+", "-", root.name.strip().lower()).strip("-")
    REPO_CARDS_DIR.mkdir(parents=True, exist_ok=True)
    candidates = [REPO_CARDS_DIR / f"{slug}.md"]
    alias_map: dict[str, str] = {}
    if slug in alias_map:
        candidates.insert(0, REPO_CARDS_DIR / f"{alias_map[slug]}.md")

    for card_path in candidates:
        if card_path.is_file():
            try:
                sections.append(card_path.read_text(encoding="utf-8").strip()[:1200])
                break
            except OSError:
                pass

    if sections:
        return "\n\n".join(sections)[:2200]

    # 3. Fast deterministic fallback: extract package.json scripts (<3ms)
    bits: list[str] = []
    pkg = root / "package.json"
    if pkg.is_file():
        try:
            pdata = json.loads(pkg.read_text(encoding="utf-8", errors="replace"))
            scripts = pdata.get("scripts") or {}
            if scripts:
                s_summary = ", ".join(f"{k}=`{v}`" for k, v in list(scripts.items())[:8])
                bits.append(f"package.json scripts: {s_summary}")
        except Exception:
            pass
    return "\n".join(bits)


def resolve_repo_card_from_prompt(prompt: str) -> tuple[str, str] | None:
    """Match a prompt mentioning a known local project by name/alias to its Repo Memory Card path.

    Parses `- Path: "..."` (preserving any trailing space inside quotes) and `- Aliases: a, b, c`
    from `~/.config/rage-code/repos/*.md` in <1 ms. Returns `(path, slug)` if the directory exists.
    """
    if not prompt or not REPO_CARDS_DIR.is_dir():
        return None
    lower = prompt.lower()
    best: tuple[int, str, str] | None = None  # (match_specificity, resolved_path, slug)

    for md in sorted(REPO_CARDS_DIR.glob("*.md")):
        if md.name.startswith("_"):
            continue
        try:
            text = md.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        path_val = ""
        aliases: list[str] = [md.stem.lower(), md.stem.lower().replace("-", " ")]
        for ln in text.splitlines():
            s = ln.strip()
            if s.startswith("# "):
                # Extract title & parenthetical short names, e.g. "# My App (short name)"
                title_part = s[2:].strip()
                for seg in re.split(r"[()/,]+", title_part):
                    seg_clean = seg.strip().lower()
                    if len(seg_clean) >= 3:
                        aliases.append(seg_clean)
            m_path = re.match(r'^-\s*Path\s*:\s*["`]?(.+?)["`]?$', s, re.IGNORECASE)
            if m_path:
                # Preserve exact internal/trailing spaces if quoted in the raw line
                m_quoted = re.search(r'Path\s*:\s*["`]([^"`]+)["`]', ln, re.IGNORECASE)
                path_val = m_quoted.group(1) if m_quoted else m_path.group(1).strip()
            m_alias = re.match(r"^-\s*Aliases\s*:\s*(.+)$", s, re.IGNORECASE)
            if m_alias:
                for a in m_alias.group(1).split(","):
                    ac = a.strip().lower()
                    if len(ac) >= 3:
                        aliases.append(ac)

        if not path_val:
            continue
        expanded = Path(path_val).expanduser()
        if not expanded.is_dir():
            continue

        # Check longest/most-specific alias match with word boundaries
        matched_len = 0
        for alias in dict.fromkeys(aliases):
            pat = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
            if re.search(pat, lower):
                matched_len = max(matched_len, len(alias))

        if matched_len > 0 and (best is None or matched_len > best[0]):
            best = (matched_len, str(expanded), md.stem)

    if best:
        return best[1], best[2]
    return None
