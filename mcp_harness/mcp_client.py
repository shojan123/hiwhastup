"""CORE 4/6: Same-task anyio-safe MCP lifecycles, connect/tool timeouts & 64-char sanitized tool names."""
from __future__ import annotations
import asyncio
import hashlib
import inspect
import json
import os
import re
from contextlib import AsyncExitStack, nullcontext
from typing import Any
from .registry import ToolRegistry, ToolSpec

HTTP_CONNECT_TIMEOUT: float = 30.0
HTTP_READ_TIMEOUT: float = 300.0
DEFAULT_SERVER_CONNECT_TIMEOUT: float = 20.0
DEFAULT_TOOL_TIMEOUT: float = 60.0
MAX_TOOL_NAME_LEN: int = 64


def _timeout_cm(seconds: float) -> Any:
    return asyncio.timeout(seconds) if hasattr(asyncio, "timeout") else nullcontext()


def sanitize_tool_name(server_name: str, raw_tool_name: str) -> str:
    """Sanitizes to [a-zA-Z0-9_-] and enforces <= 64 chars with a collision-free hash suffix."""
    s_clean = re.sub(r"[^a-zA-Z0-9_-]", "_", server_name)
    t_clean = re.sub(r"[^a-zA-Z0-9_-]", "_", raw_tool_name)
    combined = f"{s_clean}__{t_clean}"
    if len(combined) <= MAX_TOOL_NAME_LEN:
        return combined
    h = hashlib.sha256(f"{server_name}:{raw_tool_name}".encode("utf-8")).hexdigest()[:6]
    return f"{combined[: MAX_TOOL_NAME_LEN - 7]}_{h}"


def _get_streamable_http_client():
    from mcp.client import streamable_http as sh
    return getattr(sh, "streamable_http_client", None) or getattr(sh, "streamablehttp_client")


class MultiMCPClient:
    def __init__(self, registry: ToolRegistry) -> None:
        self._server_stacks: dict[str, AsyncExitStack] = {}
        self.registry = registry
        self.sessions: dict[str, Any] = {}

    async def connect_from_config(self, servers_cfg: dict[str, dict[str, Any]]) -> list[str]:
        connected = []
        for name, cfg in servers_cfg.items():
            if not cfg.get("enabled", True):
                continue
            timeout = float(cfg.get("connect_timeout_sec", DEFAULT_SERVER_CONNECT_TIMEOUT))
            try:
                # Use asyncio.timeout (not wait_for) so anyio cancel scopes enter & exit on the same task!
                async with _timeout_cm(timeout):
                    await self.connect_server(name, cfg)
                connected.append(name)
            except Exception as exc:
                await self.disconnect_server(name)
                print(
                    f"[mcp-warn] Could not connect to '{name}' "
                    f"({type(exc).__name__}: {exc}). Continuing without it."
                )
        return connected

    async def connect_server(self, name: str, cfg: dict[str, Any]) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        await self.disconnect_server(name)
        stack = AsyncExitStack()
        self._server_stacks[name] = stack
        tool_timeout = float(cfg.get("tool_timeout_sec", DEFAULT_TOOL_TIMEOUT))
        try:
            transport = cfg.get("transport", "stdio").lower()
            if transport == "stdio":
                env = {**os.environ, **{str(k): str(v) for k, v in cfg.get("env", {}).items()}}
                read, write = await stack.enter_async_context(
                    stdio_client(
                        StdioServerParameters(
                            command=cfg["command"], args=cfg.get("args", []), env=env
                        )
                    )
                )
            elif transport in ("streamable_http", "http"):
                fn, headers = _get_streamable_http_client(), cfg.get("headers") or None
                if "http_client" in inspect.signature(fn).parameters:
                    http_client = None
                    if headers:
                        try:
                            import httpx2 as httpx_mod  # type: ignore
                        except ImportError:
                            import httpx as httpx_mod
                        http_client = await stack.enter_async_context(
                            httpx_mod.AsyncClient(
                                headers=headers,
                                timeout=httpx_mod.Timeout(HTTP_CONNECT_TIMEOUT, read=HTTP_READ_TIMEOUT),
                            )
                        )
                    res = await stack.enter_async_context(fn(url=cfg["url"], http_client=http_client))
                else:
                    res = await stack.enter_async_context(fn(url=cfg["url"], headers=headers))
                read, write = res[0], res[1]
            elif transport == "sse":
                from mcp.client.sse import sse_client
                read, write = await stack.enter_async_context(
                    sse_client(url=cfg["url"], headers=cfg.get("headers") or None)
                )
            else:
                raise ValueError(f"Unsupported transport '{transport}' for '{name}'")

            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            self.sessions[name] = session
            domain = cfg.get("domain", name)
            for tool in (await session.list_tools()).tools:
                schema = (
                    tool.inputSchema
                    if isinstance(tool.inputSchema, dict)
                    else {"type": "object", "properties": {}}
                )
                safe_name = sanitize_tool_name(name, tool.name)

                async def _invoke(
                    arguments: dict[str, Any],
                    _s=session,
                    _r=tool.name,
                    _to=tool_timeout,
                ) -> tuple[str, bool]:
                    return await self._call_mcp(_s, _r, arguments, timeout_sec=_to)

                self.registry.register(
                    ToolSpec(
                        safe_name,
                        f"[{name}] {tool.description or tool.name}",
                        schema,
                        domain,
                        f"mcp:{name}",
                        tool.name,
                        parallel_safe=False,
                    ),
                    _invoke,
                )
        except BaseException:
            await self.disconnect_server(name)
            raise

    @staticmethod
    async def _call_mcp(
        session: Any, raw_name: str, arguments: dict[str, Any], timeout_sec: float = DEFAULT_TOOL_TIMEOUT
    ) -> tuple[str, bool]:
        try:
            async with _timeout_cm(timeout_sec):
                result = await session.call_tool(raw_name, arguments)
        except TimeoutError:
            return json.dumps({"error": f"MCP tool '{raw_name}' timed out after {timeout_sec}s"}), True
        chunks = (
            [json.dumps(result.structuredContent, ensure_ascii=False)]
            if getattr(result, "structuredContent", None) is not None
            else []
        )
        for item in getattr(result, "content", []) or []:
            if hasattr(item, "text") and item.text is not None:
                chunks.append(item.text)
            elif hasattr(item, "data"):
                chunks.append(
                    f"[binary mime={getattr(item, 'mimeType', 'unknown')} len={len(str(item.data))}]"
                )
            else:
                chunks.append(str(item))
        return "\n".join(chunks) or "{}", bool(getattr(result, "isError", False))

    async def disconnect_server(self, name: str) -> None:
        self.sessions.pop(name, None)
        self.registry.unregister_source(f"mcp:{name}")
        stack = self._server_stacks.pop(name, None)
        if stack is not None:
            try:
                await stack.aclose()
            except Exception:
                pass

    async def close(self) -> None:
        for name in list(self._server_stacks):
            await self.disconnect_server(name)
