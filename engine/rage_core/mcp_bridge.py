"""Lazy Plug-and-Play MCP Client Bridge for Local Qwen V2 Harness.

Discovers configured stdio MCP servers from `~/.config/rage-code/mcp_config.json`
and `~/.config/rage-code/plugins/*/mcp_config.json` (excluding `rage-code`
to prevent recursion), and mounts a server's tools on demand when Qwen calls
`enable_tools(["mcp:<server>"])` — zero schema bloat until requested!
"""

from __future__ import annotations

import json
import os
import shutil
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any


def _find_npx() -> str | None:
    found = shutil.which("npx")
    if found:
        return found
    nvm_dir = Path.home() / ".nvm" / "versions" / "node"
    if nvm_dir.is_dir():
        cands = sorted(nvm_dir.glob("*/bin/npx"), reverse=True)
        if cands:
            return str(cands[0])
    return None


def discover_mcp_servers() -> dict[str, dict[str, Any]]:
    """Return {server_name: config_dict} for all available stdio MCP servers."""
    configs: list[Path] = [
        Path.home() / ".config" / "rage-code" / "mcp_config.json",
    ]
    plugins_root = Path.home() / ".config" / "rage-code" / "plugins"
    if plugins_root.is_dir():
        configs.extend(sorted(plugins_root.glob("*/mcp_config.json")))

    found: dict[str, dict[str, Any]] = {}
    # Built-in zero-key Context7 live library documentation MCP (lazy-mounted only when requested!)
    npx_bin = _find_npx()
    if npx_bin:
        found["context7"] = {
            "command": npx_bin,
            "args": ["-y", "@upstash/context7-mcp"],
            "env": {},
        }
    for cfg_path in configs:
        if not cfg_path.is_file():
            continue
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        servers = data.get("mcpServers") or {}
        if not isinstance(servers, dict):
            continue
        for name, spec in servers.items():
            if not isinstance(spec, dict):
                continue
            if name in ("rage-code",):
                continue
            cmd = spec.get("command")
            if not cmd:
                continue  # Only stdio servers are spawned locally without OAuth
            found[name] = {
                "command": str(cmd),
                "args": [str(a) for a in (spec.get("args") or [])],
                "env": dict(spec.get("env") or {}),
            }
    return found


class LazyMcpManager:
    """Per-turn async manager for lazily mounted MCP servers."""

    def __init__(self) -> None:
        self._stack = AsyncExitStack()
        self._sessions: dict[str, Any] = {}
        self._tool_map: dict[str, tuple[str, str]] = {}  # openai_name -> (server, raw_tool_name)
        self._catalog = discover_mcp_servers()

    @property
    def available_servers(self) -> list[str]:
        return sorted(self._catalog.keys())

    async def mount_server(self, server_name: str, max_tools: int = 20) -> tuple[bool, list[dict[str, Any]], str]:
        """Connect to stdio MCP server and return OpenAI-formatted tool schemas."""
        if server_name in self._sessions:
            return True, [], f"MCP server '{server_name}' is already mounted."
        spec = self._catalog.get(server_name)
        if not spec:
            return (
                False,
                [],
                f"Unknown stdio MCP server '{server_name}'. Available: {', '.join(self.available_servers) or 'none'}.",
            )

        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        env = dict(os.environ)
        env.update({str(k): str(v) for k, v in (spec.get("env") or {}).items()})
        params = StdioServerParameters(
            command=spec["command"],
            args=spec["args"],
            env=env,
        )
        read_stream, write_stream = await self._stack.enter_async_context(stdio_client(params))
        session = await self._stack.enter_async_context(ClientSession(read_stream, write_stream))
        await session.initialize()
        listed = await session.list_tools()

        openai_tools: list[dict[str, Any]] = []
        safe_srv = "".join(c if c.isalnum() else "_" for c in server_name)
        for tool in (listed.tools or [])[:max_tools]:
            oa_name = f"mcp__{safe_srv}__{tool.name}"
            self._tool_map[oa_name] = (server_name, tool.name)
            raw_schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None)
            schema = raw_schema if isinstance(raw_schema, dict) else {"type": "object", "properties": {}}
            openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": oa_name,
                        "description": f"[MCP {server_name}] {(tool.description or tool.name)[:240]}",
                        "parameters": schema,
                    },
                }
            )
        self._sessions[server_name] = session
        names = [t["function"]["name"] for t in openai_tools]
        return True, openai_tools, f"Mounted MCP '{server_name}' ({len(names)} tools): {', '.join(names[:10])}"

    def owns_tool(self, openai_tool_name: str) -> bool:
        return openai_tool_name in self._tool_map

    async def call_tool(self, openai_tool_name: str, args: dict[str, Any]) -> tuple[bool, str]:
        server_name, raw_name = self._tool_map[openai_tool_name]
        session = self._sessions[server_name]
        result = await session.call_tool(raw_name, arguments=args or {})
        parts: list[str] = []
        for item in getattr(result, "content", None) or []:
            txt = getattr(item, "text", None)
            if txt:
                parts.append(str(txt))
            else:
                parts.append(str(item))
        body = "\n".join(parts).strip() or "(empty MCP tool output)"
        is_err = bool(getattr(result, "isError", False))
        return not is_err, body[:8000]

    async def aclose(self) -> None:
        try:
            await self._stack.aclose()
        except Exception:
            pass
