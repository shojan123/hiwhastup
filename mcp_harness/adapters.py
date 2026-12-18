"""CORE 5/6: Provider adapters ($ref Gemini sanitizer, thought filtering, rstrip prefill, timeouts, no 4xx retries)."""
from __future__ import annotations
import asyncio
import base64
import json
import os
import uuid
from abc import ABC, abstractmethod
from typing import Any
from .registry import ModelResponse, ToolCall, ToolSpec, TurnUsage

ANTHROPIC_MAX_TOKENS: int = 4096
DEFAULT_REQUEST_TIMEOUT: float = 120.0
DEFAULT_RETRIES: int = 3
RETRY_BASE_DELAY: float = 1.5


def _resolve_ref(ref: str, root: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return None
    cur: Any = root
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur if isinstance(cur, dict) else None


def sanitize_schema_for_gemini(
    schema: dict[str, Any], _root: dict[str, Any] | None = None, _seen: set[str] | None = None
) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return {"type": "string"}
    root = _root if _root is not None else schema
    seen = _seen if _seen is not None else set()
    if "$ref" in schema:
        ref_str = str(schema["$ref"])
        if ref_str in seen:
            return {"type": "object"}
        target = _resolve_ref(ref_str, root)
        if target is not None:
            merged = {**target, **{k: v for k, v in schema.items() if k != "$ref"}}
            return sanitize_schema_for_gemini(merged, root, seen | {ref_str})
        return {"type": "object"}
    for uk in ("anyOf", "oneOf"):
        if uk in schema and isinstance(schema[uk], list):
            branches = [b for b in schema[uk] if isinstance(b, dict) and b.get("type") != "null"]
            chosen = dict(branches[0]) if branches else {"type": "string"}
            if "description" in schema and "description" not in chosen:
                chosen["description"] = schema["description"]
            return sanitize_schema_for_gemini(chosen, root, seen)
    blocked = {"$schema", "additionalProperties", "$id", "default", "examples", "title", "$defs", "definitions"}
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k in blocked:
            continue
        if k == "type" and isinstance(v, list):
            out["type"] = next((t for t in v if t != "null"), "string")
        elif k == "properties" and isinstance(v, dict):
            out["properties"] = {pk: sanitize_schema_for_gemini(pv, root, seen) for pk, pv in v.items()}
        elif isinstance(v, dict):
            out[k] = sanitize_schema_for_gemini(v, root, seen)
        elif isinstance(v, list):
            out[k] = [sanitize_schema_for_gemini(x, root, seen) if isinstance(x, dict) else x for x in v]
        else:
            out[k] = v
    if "type" not in out:
        out["type"] = "object" if "properties" in out else "string"
    if out.get("type") == "array" and "items" not in out:
        out["items"] = {"type": "string"}
    return out


def _http_status_code(exc: Exception) -> int | None:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    sc = getattr(resp, "status_code", None)
    return sc if isinstance(sc, int) else None


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, NotImplementedError):
        return False
    code = _http_status_code(exc)
    if code is not None and 400 <= code < 500 and code not in (408, 429):
        return False
    return True


class ModelAdapter(ABC):
    def __init__(
        self,
        alias: str,
        model_id: str,
        thought_prefill: str | None = None,
        prefill_mode: str = "none",
        timeout_sec: float = DEFAULT_REQUEST_TIMEOUT,
    ) -> None:
        self.alias = alias
        self.model_id = model_id
        self.thought_prefill = thought_prefill
        self.prefill_mode = prefill_mode
        self.timeout_sec = timeout_sec

    @abstractmethod
    async def step(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        prefill: str | None = None,
    ) -> ModelResponse: ...


class OpenAICompatibleAdapter(ModelAdapter):
    def __init__(
        self,
        alias: str,
        model_id: str,
        api_key: str,
        base_url: str | None = None,
        params: dict[str, Any] | None = None,
        thought_prefill: str | None = None,
        prefill_mode: str = "auto",
        timeout_sec: float = DEFAULT_REQUEST_TIMEOUT,
    ) -> None:
        if prefill_mode == "auto":
            b = str(base_url or "").lower()
            prefill_mode = (
                "deepseek" if "deepseek" in b
                else ("vllm" if ("127.0.0.1" in b or "localhost" in b) else "none")
            )
        super().__init__(alias, model_id, thought_prefill, prefill_mode, timeout_sec)
        from openai import AsyncOpenAI
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout_sec)
        self.params = dict(params or {})

    def _to_msgs(
        self, system_prompt: str, messages: list[dict[str, Any]], prefill: str | None
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for m in messages:
            r = m["role"]
            if r == "user":
                out.append({"role": "user", "content": m["content"]})
            elif r == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": m.get("content") or None}
                if m.get("tool_calls"):
                    msg["tool_calls"] = [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc["arguments"]),
                            },
                        }
                        for tc in m["tool_calls"]
                    ]
                out.append(msg)
            elif r == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        if prefill:
            if self.prefill_mode == "deepseek":
                out.append({"role": "assistant", "content": prefill, "prefix": True})
            elif self.prefill_mode == "vllm":
                out.append({"role": "assistant", "content": prefill})
        return out

    async def step(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        prefill: str | None = None,
    ) -> ModelResponse:
        active_prefill = prefill or self.thought_prefill
        if active_prefill and self.prefill_mode == "none":
            raise NotImplementedError(f"Model '{self.alias}' has prefill_mode='none'")
        oai_tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description[:1024],
                    "parameters": t.input_schema,
                },
            }
            for t in tools
        ]
        kwargs: dict[str, Any] = {
            **self.params,
            "model": self.model_id,
            "messages": self._to_msgs(system_prompt, messages, active_prefill),
        }
        if active_prefill and self.prefill_mode == "vllm":
            eb = dict(kwargs.get("extra_body") or {})
            eb.setdefault("continue_final_message", True)
            eb.setdefault("add_generation_prompt", False)
            kwargs["extra_body"] = eb
        if oai_tools:
            kwargs["tools"] = oai_tools
            kwargs["tool_choice"] = "auto"
        resp = await self.client.chat.completions.create(**kwargs)
        msg, calls = resp.choices[0].message, []
        for tc in msg.tool_calls or []:
            try:
                pargs = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                pargs = {"_raw_invalid_json": tc.function.arguments}
            calls.append(ToolCall(tc.id, tc.function.name, pargs))
        u = resp.usage
        cached = (
            getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", None)
            or getattr(u, "prompt_cache_hit_tokens", None)
            or (getattr(u, "model_extra", None) or {}).get("prompt_cache_hit_tokens", 0)
            or 0
        )
        return ModelResponse(
            msg.content or "",
            calls,
            TurnUsage(
                getattr(u, "prompt_tokens", 0) or 0,
                int(cached),
                0,
                getattr(u, "completion_tokens", 0) or 0,
            ),
            self.alias,
            self.model_id,
        )


class AnthropicAdapter(ModelAdapter):
    def __init__(
        self,
        alias: str,
        model_id: str,
        api_key: str,
        params: dict[str, Any] | None = None,
        thought_prefill: str | None = None,
        prefill_mode: str = "anthropic",
        timeout_sec: float = DEFAULT_REQUEST_TIMEOUT,
    ) -> None:
        super().__init__(alias, model_id, thought_prefill, prefill_mode, timeout_sec)
        import anthropic
        self.client = anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout_sec)
        self.params = dict(params or {})

    def _to_msgs(self, messages: list[dict[str, Any]], prefill: str | None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        i = 0

        def _append_merged(role: str, blocks: list[dict[str, Any]]) -> None:
            if not blocks:
                return
            if out and out[-1]["role"] == role:
                out[-1]["content"].extend(blocks)
            else:
                out.append({"role": role, "content": list(blocks)})

        while i < len(messages):
            m, r = messages[i], messages[i]["role"]
            if r == "user":
                _append_merged("user", [{"type": "text", "text": (m.get("content") or "").strip() or "(empty)"}])
                i += 1
            elif r == "assistant":
                blocks = [{"type": "text", "text": m["content"]}] if (m.get("content") or "").strip() else []
                blocks += [
                    {"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["arguments"]}
                    for tc in m.get("tool_calls", [])
                ]
                _append_merged("assistant", blocks)
                i += 1
            elif r == "tool":
                results = []
                while i < len(messages) and messages[i]["role"] == "tool":
                    tm = messages[i]
                    results.append({
                        "type": "tool_result",
                        "tool_use_id": tm["tool_call_id"],
                        "content": tm["content"] or "(empty)",
                    })
                    i += 1
                _append_merged("user", results)
            else:
                i += 1

        for idx in range(len(out) - 1, -1, -1):
            if out[idx]["role"] == "user" and out[idx]["content"]:
                out[idx]["content"][-1]["cache_control"] = {"type": "ephemeral"}
                break

        # Anthropic rejects assistant prefills with trailing whitespace!
        if prefill and prefill.rstrip():
            _append_merged("assistant", [{"type": "text", "text": prefill.rstrip()}])
        return out

    async def step(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        prefill: str | None = None,
    ) -> ModelResponse:
        active_prefill = prefill or self.thought_prefill
        if active_prefill and self.prefill_mode == "none":
            raise NotImplementedError(f"Model '{self.alias}' has prefill_mode='none'")
        ctools = [
            {"name": t.name, "description": t.description[:1024], "input_schema": t.input_schema}
            for t in tools
        ]
        if ctools:
            ctools[-1]["cache_control"] = {"type": "ephemeral"}
        kwargs: dict[str, Any] = {
            "max_tokens": ANTHROPIC_MAX_TOKENS,
            **self.params,
            "model": self.model_id,
            "system": [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}],
            "messages": self._to_msgs(messages, active_prefill),
        }
        if ctools:
            kwargs["tools"] = ctools
        resp = await self.client.messages.create(**kwargs)
        texts = [b.text for b in resp.content if b.type == "text"]
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        cr = getattr(resp.usage, "cache_read_input_tokens", 0) or 0
        cw = getattr(resp.usage, "cache_creation_input_tokens", 0) or 0
        return ModelResponse(
            "\n".join(texts),
            calls,
            TurnUsage((resp.usage.input_tokens or 0) + cr + cw, cr, cw, resp.usage.output_tokens or 0),
            self.alias,
            self.model_id,
        )


class GeminiAdapter(ModelAdapter):
    def __init__(
        self,
        alias: str,
        model_id: str,
        api_key: str,
        params: dict[str, Any] | None = None,
        thought_prefill: str | None = None,
        prefill_mode: str = "none",
        timeout_sec: float = DEFAULT_REQUEST_TIMEOUT,
    ) -> None:
        super().__init__(alias, model_id, thought_prefill, prefill_mode, timeout_sec)
        from google import genai
        try:
            from google.genai import types
            self.client = genai.Client(
                api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_sec * 1000))
            )
        except Exception:
            self.client = genai.Client(api_key=api_key)
        self.params = dict(params or {})

    def _to_contents(self, messages: list[dict[str, Any]]) -> list[Any]:
        from google.genai import types
        contents: list[Any] = []
        i = 0

        def _append_merged(role: str, parts: list[Any]) -> None:
            if not parts:
                return
            if contents and contents[-1].role == role:
                contents[-1].parts.extend(parts)
            else:
                contents.append(types.Content(role=role, parts=list(parts)))

        while i < len(messages):
            m, r = messages[i], messages[i]["role"]
            if r == "user":
                _append_merged("user", [types.Part.from_text(text=m["content"] or "(empty)")])
                i += 1
            elif r == "assistant":
                parts = [types.Part.from_text(text=m["content"])] if m.get("content") else []
                for idx, tc in enumerate(m.get("tool_calls", [])):
                    fc = types.FunctionCall(name=tc["name"], args=tc["arguments"])
                    sig = tc.get("thought_sig_b64")
                    if sig:
                        parts.append(types.Part(function_call=fc, thought_signature=base64.b64decode(sig)))
                    elif idx == 0:
                        parts.append(types.Part(function_call=fc, thought_signature=b"skip_thought_signature_validator"))
                    else:
                        parts.append(types.Part(function_call=fc))
                _append_merged("model", parts)
                i += 1
            elif r == "tool":
                parts = []
                while i < len(messages) and messages[i]["role"] == "tool":
                    tm = messages[i]
                    try:
                        p = json.loads(tm["content"])
                        payload = p if isinstance(p, dict) else {"result": p}
                    except ValueError:
                        payload = {"result": tm["content"]}
                    parts.append(types.Part.from_function_response(name=tm["name"], response=payload))
                    i += 1
                _append_merged("user", parts)
            else:
                i += 1
        return contents

    @staticmethod
    def _extract_parts(parts: list[Any]) -> tuple[list[str], list[ToolCall]]:
        texts: list[str] = []
        calls: list[ToolCall] = []
        for part in parts:
            # Skip internal thinking/thought parts so they never leak into answer text or history
            if getattr(part, "text", None) and not getattr(part, "thought", False):
                texts.append(part.text)
            if getattr(part, "function_call", None):
                fc = part.function_call
                sig = getattr(part, "thought_signature", None)
                calls.append(
                    ToolCall(
                        getattr(fc, "id", None) or f"gem_{uuid.uuid4().hex[:10]}",
                        fc.name,
                        dict(fc.args or {}),
                        base64.b64encode(sig).decode("ascii") if sig else None,
                    )
                )
        return texts, calls

    async def step(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        prefill: str | None = None,
    ) -> ModelResponse:
        if prefill:
            raise NotImplementedError("Gemini API does not support assistant thought prefill; use steering fallback.")
        from google.genai import types
        decls = [
            types.FunctionDeclaration(
                name=t.name,
                description=t.description[:1024],
                parameters_json_schema=sanitize_schema_for_gemini(t.input_schema),
            )
            for t in tools
        ]
        cfg = types.GenerateContentConfig(
            **self.params,
            system_instruction=system_prompt,
            tools=[types.Tool(function_declarations=decls)] if decls else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        resp = await self.client.aio.models.generate_content(
            model=self.model_id, contents=self._to_contents(messages), config=cfg
        )
        texts, calls = [], []
        if resp.candidates and resp.candidates[0].content and resp.candidates[0].content.parts:
            texts, calls = self._extract_parts(resp.candidates[0].content.parts)
        um = getattr(resp, "usage_metadata", None)
        return ModelResponse(
            "\n".join(texts),
            calls,
            TurnUsage(
                getattr(um, "prompt_token_count", 0) or 0,
                getattr(um, "cached_content_token_count", 0) or 0,
                0,
                getattr(um, "candidates_token_count", 0) or 0,
            ),
            self.alias,
            self.model_id,
        )


class ModelRouter:
    def __init__(self, models_cfg: dict[str, dict[str, Any]], worker: str, analyst: str) -> None:
        self.models_cfg = models_cfg
        self.worker_alias = worker
        self.analyst_alias = analyst
        self._cache: dict[str, ModelAdapter] = {}

    def get(self, alias: str) -> ModelAdapter:
        if alias in self._cache:
            return self._cache[alias]
        cfg = self.models_cfg[alias]
        api_key = os.environ.get(cfg["api_key_env"], "") or (
            "local-key" if "127.0.0.1" in str(cfg.get("base_url", "")) else ""
        )
        if not api_key:
            raise RuntimeError(f"Missing env var {cfg['api_key_env']} for model '{alias}'")
        prov = cfg["provider"]
        params = cfg.get("params") or {}
        tp = cfg.get("thought_prefill")
        to = float(cfg.get("timeout_sec", DEFAULT_REQUEST_TIMEOUT))
        pm = cfg.get(
            "prefill_mode",
            "auto" if prov == "openai_compat" else ("anthropic" if prov == "anthropic" else "none"),
        )
        if prov == "openai_compat":
            adp: ModelAdapter = OpenAICompatibleAdapter(
                alias, cfg["model"], api_key, cfg.get("base_url"),
                params=params, thought_prefill=tp, prefill_mode=pm, timeout_sec=to,
            )
        elif prov == "anthropic":
            adp = AnthropicAdapter(
                alias, cfg["model"], api_key,
                params=params, thought_prefill=tp, prefill_mode=pm, timeout_sec=to,
            )
        elif prov == "gemini":
            adp = GeminiAdapter(
                alias, cfg["model"], api_key,
                params=params, thought_prefill=tp, prefill_mode=pm, timeout_sec=to,
            )
        else:
            raise ValueError(f"Unknown provider: {prov}")
        self._cache[alias] = adp
        return adp

    async def call_with_retry(
        self,
        alias: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        prefill: str | None = None,
        retries: int = DEFAULT_RETRIES,
    ) -> ModelResponse:
        adapter = self.get(alias)
        for attempt in range(retries):
            try:
                return await adapter.step(system_prompt, messages, tools, prefill=prefill)
            except Exception as exc:
                if not _is_retryable(exc) or attempt == retries - 1:
                    raise
                await asyncio.sleep(RETRY_BASE_DELAY * (2**attempt))
        raise RuntimeError("Unreachable")
