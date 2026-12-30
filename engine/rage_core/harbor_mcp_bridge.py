"""Self-contained stdlib-only in-container MCP bridge for Harbor BaseAgent adapters.

Supports `sse`, `streamable-http`, and `stdio` MCP transports (per Harbor's MCPServerConfig)
without installing any third-party Python packages inside the target container.
Started lazily ONLY when a task actually configures one or more `mcp_servers`.
"""

from __future__ import annotations

import json
import re
from typing import Any

# Pure Python-3 stdlib daemon executed inside the container when mcp_servers is non-empty.
CONTAINER_MCP_BRIDGE_SCRIPT = r'''#!/usr/bin/env python3
"""Minimal persistent MCP client bridge (stdlib only) exposing GET /tools and POST /call."""

import http.client
import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CONFIG_PATH = sys.argv[1]
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 18765


def _expand_headers(headers):
    out = {}
    for k, v in (headers or {}).items():
        if isinstance(v, str):
            def _rep(m):
                return os.environ.get(m.group(1), "")
            import re
            v = re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", _rep, v)
        out[str(k)] = str(v)
    return out


class StdioMCPClient:
    def __init__(self, cfg):
        self.name = cfg["name"]
        self.cmd = [cfg["command"], *(cfg.get("args") or [])]
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._lock = threading.Lock()
        self._next_id = 1
        self._pending = {}
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        self._initialize()

    def _read_loop(self):
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except Exception:
                continue
            mid = msg.get("id")
            if mid is not None and mid in self._pending:
                self._pending[mid].put(msg)

    def _send(self, payload):
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()

    def request(self, method, params=None, timeout=None):
        with self._lock:
            mid = self._next_id
            self._next_id += 1
            q = queue.Queue(maxsize=1)
            self._pending[mid] = q
            self._send({"jsonrpc": "2.0", "id": mid, "method": method, "params": params or {}})
        t0 = time.monotonic()
        try:
            while True:
                try:
                    resp = q.get(timeout=0.5)
                    break
                except queue.Empty:
                    if timeout is not None and (time.monotonic() - t0) >= timeout:
                        raise TimeoutError(f"stdio MCP '{self.name}' timed out after {timeout}s on {method}")
                    rc = self.proc.poll()
                    if rc is not None:
                        err_txt = ""
                        try:
                            if self.proc.stderr is not None:
                                err_txt = self.proc.stderr.read().strip()
                        except Exception:
                            pass
                        raise RuntimeError(
                            f"stdio MCP server '{self.name}' exited (rc={rc}) during {method}"
                            + (f": {err_txt}" if err_txt else "")
                        )
        finally:
            self._pending.pop(mid, None)
        if "error" in resp:
            raise RuntimeError(json.dumps(resp["error"]))
        return resp.get("result")

    def notify(self, method, params=None):
        with self._lock:
            self._send({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def _initialize(self):
        self.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "rage-code", "version": "3.5.2"},
            },
            timeout=None,
        )
        self.notify("notifications/initialized", {})


class SSEMCPClient:
    def __init__(self, cfg):
        self.name = cfg["name"]
        self.url = cfg["url"]
        self.headers = _expand_headers(cfg.get("headers") or {})
        self._lock = threading.Lock()
        self._next_id = 1
        self._pending = {}
        self._endpoint = None
        self._endpoint_ready = threading.Event()
        self._err = None
        self._thread = threading.Thread(target=self._sse_loop, daemon=True)
        self._thread.start()
        while not self._endpoint_ready.wait(timeout=0.5):
            if not self._thread.is_alive():
                break
        if not self._endpoint:
            raise RuntimeError(f"SSE MCP '{self.name}' failed to connect: {self._err or 'stream closed before endpoint'}")
        self._initialize()

    def _open_conn(self, url, timeout=None):
        p = urllib.parse.urlparse(url)
        cls = http.client.HTTPSConnection if p.scheme == "https" else http.client.HTTPConnection
        port = p.port or (443 if p.scheme == "https" else 80)
        return cls(p.hostname, port, timeout=timeout), p

    def _sse_loop(self):
        try:
            conn, p = self._open_conn(self.url, timeout=None)
            path = p.path + (f"?{p.query}" if p.query else "")
            hdrs = {"Accept": "text/event-stream", "Cache-Control": "no-cache", **self.headers}
            conn.request("GET", path, headers=hdrs)
            resp = conn.getresponse()
            if resp.status >= 400:
                self._err = f"HTTP {resp.status}"
                self._endpoint_ready.set()
                return
            event_type = "message"
            data_lines = []
            while True:
                raw = resp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    if data_lines:
                        data = "\n".join(data_lines)
                        self._handle_event(event_type, data)
                        data_lines = []
                        event_type = "message"
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    event_type = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
        except Exception as exc:
            self._err = str(exc)
            self._endpoint_ready.set()

    def _handle_event(self, event_type, data):
        if event_type == "endpoint":
            self._endpoint = urllib.parse.urljoin(self.url, data.strip())
            self._endpoint_ready.set()
            return
        try:
            msg = json.loads(data)
        except Exception:
            return
        mid = msg.get("id")
        if mid is not None and mid in self._pending:
            self._pending[mid].put(msg)

    def _post(self, payload, timeout=None):
        conn, p = self._open_conn(self._endpoint, timeout=timeout)
        try:
            path = p.path + (f"?{p.query}" if p.query else "")
            body = json.dumps(payload).encode("utf-8")
            hdrs = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", **self.headers}
            conn.request("POST", path, body=body, headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status >= 400:
                raise RuntimeError(f"POST {self._endpoint} HTTP {resp.status}: {raw}")
            return raw
        finally:
            conn.close()

    def request(self, method, params=None, timeout=None):
        with self._lock:
            mid = self._next_id
            self._next_id += 1
            q = queue.Queue(maxsize=1)
            self._pending[mid] = q
        try:
            raw = self._post({"jsonrpc": "2.0", "id": mid, "method": method, "params": params or {}}, timeout=timeout)
            # Some servers also return immediate JSON in the POST body
            if raw.strip().startswith("{"):
                try:
                    direct = json.loads(raw)
                    if direct.get("id") == mid:
                        if "error" in direct:
                            raise RuntimeError(json.dumps(direct["error"]))
                        return direct.get("result")
                except json.JSONDecodeError:
                    pass
            resp = q.get(timeout=timeout) if timeout is not None else q.get()
        finally:
            self._pending.pop(mid, None)
        if "error" in resp:
            raise RuntimeError(json.dumps(resp["error"]))
        return resp.get("result")

    def notify(self, method, params=None):
        self._post({"jsonrpc": "2.0", "method": method, "params": params or {}}, timeout=None)

    def _initialize(self):
        self.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "rage-code", "version": "3.5.2"},
            },
            timeout=None,
        )
        self.notify("notifications/initialized", {})


class StreamableHTTPMCPClient:
    def __init__(self, cfg):
        self.name = cfg["name"]
        self.url = cfg["url"]
        self.headers = _expand_headers(cfg.get("headers") or {})
        self.session_id = None
        self._next_id = 1
        self._lock = threading.Lock()
        self._initialize()

    def _post(self, payload, timeout=None):
        p = urllib.parse.urlparse(self.url)
        cls = http.client.HTTPSConnection if p.scheme == "https" else http.client.HTTPConnection
        port = p.port or (443 if p.scheme == "https" else 80)
        conn = cls(p.hostname, port, timeout=timeout)
        try:
            path = p.path + (f"?{p.query}" if p.query else "")
            hdrs = {
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                **self.headers,
            }
            if self.session_id:
                hdrs["Mcp-Session-Id"] = self.session_id
            conn.request("POST", path, body=json.dumps(payload).encode("utf-8"), headers=hdrs)
            resp = conn.getresponse()
            sid = resp.getheader("Mcp-Session-Id") or resp.getheader("mcp-session-id")
            if sid:
                self.session_id = sid
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status >= 400:
                raise RuntimeError(f"HTTP {resp.status}: {raw}")
            return raw, (resp.getheader("Content-Type") or "")
        finally:
            conn.close()

    def request(self, method, params=None, timeout=None):
        with self._lock:
            mid = self._next_id
            self._next_id += 1
        raw, ctype = self._post({"jsonrpc": "2.0", "id": mid, "method": method, "params": params or {}}, timeout=timeout)
        if "text/event-stream" in ctype or raw.lstrip().startswith("event:") or raw.lstrip().startswith("data:"):
            for line in raw.splitlines():
                if line.startswith("data:"):
                    try:
                        msg = json.loads(line[5:].strip())
                        if msg.get("id") == mid:
                            if "error" in msg:
                                raise RuntimeError(json.dumps(msg["error"]))
                            return msg.get("result")
                    except Exception:
                        continue
            raise RuntimeError(f"No matching JSON-RPC reply in SSE stream: {raw}")
        msg = json.loads(raw)
        if "error" in msg:
            raise RuntimeError(json.dumps(msg["error"]))
        return msg.get("result")

    def notify(self, method, params=None):
        try:
            self._post({"jsonrpc": "2.0", "method": method, "params": params or {}}, timeout=None)
        except Exception:
            pass

    def _initialize(self):
        self.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "rage-code", "version": "3.5.2"},
            },
            timeout=None,
        )
        self.notify("notifications/initialized", {})


CLIENTS = {}
ERRORS = {}


def _is_transient_connect_err(exc):
    if isinstance(exc, (ConnectionRefusedError, ConnectionResetError, BrokenPipeError)):
        return True
    low = str(exc).lower()
    return "connection refused" in low or "temporarily unavailable" in low or "reset by peer" in low


def _connect_all(configs):
    for cfg in configs:
        name = cfg["name"]
        transport = cfg.get("transport", "sse")
        last_err = None
        if transport == "stdio":
            try:
                CLIENTS[name] = StdioMCPClient(cfg)
                last_err = None
            except Exception as exc:
                last_err = str(exc)
        else:
            for attempt in range(20):
                try:
                    if transport == "streamable-http":
                        CLIENTS[name] = StreamableHTTPMCPClient(cfg)
                    else:
                        CLIENTS[name] = SSEMCPClient(cfg)
                    last_err = None
                    break
                except Exception as exc:
                    last_err = str(exc)
                    if not _is_transient_connect_err(exc) or attempt >= 19:
                        break
                    time.sleep(0.75)
        if last_err:
            ERRORS[name] = last_err


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _reply(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._reply(200, {"ok": True, "servers": list(CLIENTS.keys()), "errors": ERRORS})
            return
        if self.path == "/tools":
            tools = []
            for sname, cli in CLIENTS.items():
                try:
                    res = cli.request("tools/list", {}, timeout=None) or {}
                    for t in res.get("tools") or []:
                        tools.append({"server": sname, **t})
                except Exception as exc:
                    ERRORS[sname] = str(exc)
            self._reply(200, {"tools": tools, "errors": ERRORS})
            return
        self._reply(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/call":
            self._reply(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        sname = req.get("server")
        tname = req.get("tool")
        args = req.get("arguments") or {}
        cli = CLIENTS.get(sname)
        if cli is None:
            self._reply(404, {"ok": False, "error": f"MCP server '{sname}' not connected ({ERRORS.get(sname, 'unknown')})"})
            return
        try:
            res = cli.request("tools/call", {"name": tname, "arguments": args}, timeout=None)
            self._reply(200, {"ok": True, "result": res})
        except Exception as exc:
            self._reply(500, {"ok": False, "error": str(exc)})


def main():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        configs = json.load(f)
    _connect_all(configs)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
'''


def sanitize_mcp_tool_name(server: str, tool: str) -> str:
    """Create a valid OpenAI function name `mcp__<server>__<tool>`."""
    raw = f"mcp__{server}__{tool}"
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", raw)
    return cleaned[:64]


def mcp_tools_to_openai_schemas(
    mcp_tools: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, tuple[str, str]]]:
    """Convert raw MCP `tools/list` records into OpenAI tool schemas + dispatch map."""
    schemas: list[dict[str, Any]] = []
    dispatch: dict[str, tuple[str, str]] = {}
    used_names: set[str] = set()
    for item in mcp_tools:
        server = str(item.get("server") or "mcp")
        tool = str(item.get("name") or "")
        if not tool:
            continue
        fn_name = sanitize_mcp_tool_name(server, tool)
        base = fn_name
        idx = 2
        while fn_name in used_names:
            suffix = f"_{idx}"
            fn_name = base[: 64 - len(suffix)] + suffix
            idx += 1
        used_names.add(fn_name)
        params = item.get("inputSchema")
        if not isinstance(params, dict):
            params = {"type": "object", "properties": {}}
        if "type" not in params:
            params = {"type": "object", **params}
        desc = str(item.get("description") or f"MCP tool {server}:{tool}").strip()
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": fn_name,
                    "description": f"[MCP:{server}] {desc}",
                    "parameters": params,
                },
            }
        )
        dispatch[fn_name] = (server, tool)
    return schemas, dispatch


def parse_mcp_call_result(result: dict[str, Any] | None) -> tuple[bool, str, list[str]]:
    """Extract `(ok, text_output, image_data_urls)` from an MCP `tools/call` payload (attaching ALL images)."""
    if not isinstance(result, dict):
        return True, str(result or ""), []
    is_err = bool(result.get("isError"))
    blocks = result.get("content")
    texts: list[str] = []
    img_urls: list[str] = []
    if isinstance(blocks, list):
        for blk in blocks:
            if not isinstance(blk, dict):
                texts.append(str(blk))
                continue
            btype = str(blk.get("type") or "")
            if btype == "text":
                texts.append(str(blk.get("text") or ""))
            elif btype == "image" and blk.get("data"):
                mime = str(blk.get("mimeType") or "image/png")
                img_urls.append(f"data:{mime};base64,{blk['data']}")
                texts.append(f"[Attached MCP image ({mime})]")
            elif btype == "resource":
                res = blk.get("resource") or {}
                if isinstance(res, dict) and res.get("text"):
                    texts.append(str(res["text"]))
                else:
                    texts.append(json.dumps(res))
            else:
                texts.append(json.dumps(blk))
    elif blocks is not None:
        texts.append(str(blocks))
    else:
        texts.append(json.dumps(result))
    return (not is_err), ("\n".join(t for t in texts if t).strip() or "(empty MCP result)"), img_urls


def serialize_mcp_server_configs(mcp_servers: list[Any] | None) -> list[dict[str, Any]]:
    """Serialize Harbor MCPServerConfig objects (or plain dicts) to bridge JSON."""
    out: list[dict[str, Any]] = []
    for srv in mcp_servers or []:
        if isinstance(srv, dict):
            d = dict(srv)
        elif hasattr(srv, "model_dump"):
            d = srv.model_dump()
        else:
            d = {
                "name": getattr(srv, "name", "mcp"),
                "transport": getattr(srv, "transport", "sse"),
                "url": getattr(srv, "url", None),
                "command": getattr(srv, "command", None),
                "args": list(getattr(srv, "args", []) or []),
                "headers": dict(getattr(srv, "headers", {}) or {}),
            }
        if d.get("name"):
            out.append(d)
    return out
