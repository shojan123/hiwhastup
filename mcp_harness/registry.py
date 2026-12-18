"""CORE 1/6: Unified ToolRegistry, Optional/Literal schema builder, async thread offload & plugin loader."""
from __future__ import annotations
import asyncio
import importlib
import inspect
import json
import types
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal, Union, get_args, get_origin, get_type_hints

ToolHandler = Callable[[dict[str, Any]], Awaitable[tuple[str, bool]] | tuple[str, bool]]


def _py_type_to_schema(ann: Any) -> dict[str, Any]:
    origin = get_origin(ann)
    args = get_args(ann)
    if origin is Literal:
        vals = list(args)
        first = vals[0] if vals else ""
        t = (
            "boolean" if isinstance(first, bool)
            else ("integer" if isinstance(first, int)
                  else ("number" if isinstance(first, float) else "string"))
        )
        return {"type": t, "enum": vals}
    if origin in (Union, types.UnionType):
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _py_type_to_schema(non_none[0])
        if non_none:
            return {"anyOf": [_py_type_to_schema(a) for a in non_none]}
        return {"type": "string"}
    if ann is bool:
        return {"type": "boolean"}
    if ann is int:
        return {"type": "integer"}
    if ann is float:
        return {"type": "number"}
    if ann is list or origin is list:
        item_schema = _py_type_to_schema(args[0]) if args else {"type": "string"}
        return {"type": "array", "items": item_schema}
    if ann is dict or origin is dict:
        return {"type": "object"}
    return {"type": "string"}


def build_schema_from_function(fn: Callable[..., Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}
    props: dict[str, Any] = {}
    required: list[str] = []
    for pname, param in sig.parameters.items():
        if pname in ("self", "cls"):
            continue
        ann = hints.get(pname, str)
        p_schema = _py_type_to_schema(ann)
        if param.default is inspect.Parameter.empty:
            required.append(pname)
        elif param.default is not None:
            p_schema["default"] = param.default
        props[pname] = p_schema
    out: dict[str, Any] = {"type": "object", "properties": props}
    if required:
        out["required"] = required
    return out


@dataclass(slots=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    domain: str = "core"
    source: str = "local"
    raw_name: str = ""
    parallel_safe: bool = True

    def __post_init__(self) -> None:
        if not self.raw_name:
            self.raw_name = self.name


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    thought_sig_b64: str | None = None


@dataclass(slots=True)
class TurnUsage:
    input_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0


@dataclass(slots=True)
class ModelResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: TurnUsage = field(default_factory=TurnUsage)
    model_alias: str = ""
    model_id: str = ""


class ToolRegistry:
    def __init__(self, disabled_tools: list[str] | None = None) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._handlers: dict[str, ToolHandler] = {}
        self.disabled_tools: set[str] = set(disabled_tools or [])

    def register(self, spec: ToolSpec, handler: ToolHandler) -> None:
        self._specs[spec.name] = spec
        self._handlers[spec.name] = handler

    def simple_tool(
        self,
        name: str,
        description: str,
        domain: str = "custom",
        source: str = "plugin:custom",
        parallel_safe: bool = True,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator: turns any Python def/async def into a registered harness tool (sync runs in thread)."""
        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            schema = build_schema_from_function(fn)
            is_coro = inspect.iscoroutinefunction(fn)

            async def _wrapped(arguments: dict[str, Any]) -> tuple[str, bool]:
                res = await fn(**arguments) if is_coro else await asyncio.to_thread(fn, **arguments)
                if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], bool):
                    out, is_err = res
                    return (out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)), is_err
                return (res if isinstance(res, str) else json.dumps(res, ensure_ascii=False)), False

            self.register(
                ToolSpec(name, description, schema, domain, source, parallel_safe=parallel_safe),
                _wrapped,
            )
            return fn
        return _decorator

    def unregister_source(self, source: str) -> None:
        for k in [n for n, sp in self._specs.items() if sp.source == source]:
            self._specs.pop(k, None)
            self._handlers.pop(k, None)

    def get_spec(self, name: str) -> ToolSpec | None:
        return None if name in self.disabled_tools else self._specs.get(name)

    def all_specs(self) -> list[ToolSpec]:
        return [self._specs[k] for k in sorted(self._specs) if k not in self.disabled_tools]

    def list_domains(self) -> list[str]:
        return sorted({sp.domain for sp in self.all_specs()})

    async def execute(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        if name in self.disabled_tools:
            return json.dumps({"error": f"Tool '{name}' is disabled in harness.json."}), True
        handler = self._handlers.get(name)
        if handler is None:
            return json.dumps({"error": f"Unknown tool: {name}"}), True
        if inspect.iscoroutinefunction(handler):
            return await handler(arguments)
        res = await asyncio.to_thread(handler, arguments)
        return await res if inspect.isawaitable(res) else res

    def load_plugins(self, plugin_names: list[str], context: dict[str, Any]) -> list[str]:
        loaded = []
        for raw in plugin_names:
            mod = importlib.import_module(raw if "." in raw else f"mcp_harness.plugins.{raw}")
            reg_fn = getattr(mod, "register", None)
            if not callable(reg_fn):
                raise RuntimeError(f"Plugin '{raw}' needs register(registry, context).")
            reg_fn(self, context)
            loaded.append(raw)
        return loaded
