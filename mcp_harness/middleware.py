"""CORE 3/6: Thread-safe, path-contained artifacts, HTTP filter with full spill, 3-pass compaction & core tools."""
from __future__ import annotations
import hashlib
import json
import re
import threading
from pathlib import Path
from typing import Any, Callable
from .registry import ToolRegistry

COMPACT_TARGET_RATIO: float = 0.65
STATIC_EXTENSIONS: tuple[str, ...] = (
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico",
    ".woff", ".woff2", ".ttf", ".eot", ".css", ".map",
)
NOISY_HEADERS: set[str] = {
    "accept-language", "sec-ch-ua", "sec-ch-ua-mobile", "sec-ch-ua-platform",
    "sec-fetch-dest", "sec-fetch-mode", "sec-fetch-site", "upgrade-insecure-requests",
}
_PAGINATION_KEYS = {
    "offset", "next_cursor", "next_page_token", "total", "total_count", "has_more", "meta", "page",
}


class ContextMiddleware:
    def __init__(
        self, session_dir: Path, max_inline_chars: int = 2500, preview_chars: int = 600
    ) -> None:
        self._lock = threading.RLock()
        self.session_dir = session_dir.resolve()
        self.artifact_dir = (self.session_dir / "artifacts").resolve()
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.max_inline_chars = max_inline_chars
        self.preview_chars = preview_chars
        self._counter = 0
        self.manifest: dict[str, dict[str, Any]] = {}
        self.notes: list[dict[str, Any]] = []
        self.escalation_requested: str | None = None
        self.enabled_extra_domains: set[str] = set()
        self.note_hooks: list[Callable[[dict[str, Any]], None]] = []

    def resolve_artifact_path(self, artifact_id: str) -> Path | None:
        """Strict artifact_dir path containment: blocks traversal (.., /, \\, absolute paths)."""
        if not artifact_id or "/" in artifact_id or "\\" in artifact_id or ".." in artifact_id:
            return None
        cand = (self.artifact_dir / f"{artifact_id}.txt").resolve()
        if not cand.is_relative_to(self.artifact_dir) or not cand.is_file():
            return None
        return cand

    def sync_counter_from_manifest(self) -> None:
        with self._lock:
            for key in list(self.manifest) + [p.stem for p in self.artifact_dir.glob("art_*.txt")]:
                if m := re.match(r"art_(\d+)_", key):
                    self._counter = max(self._counter, int(m.group(1)))

    def register_core_tools(self, registry: ToolRegistry) -> None:
        @registry.simple_tool(
            "art__read_slice", "Read a character slice from a saved artifact.", domain="art", source="local"
        )
        def art_read_slice(
            artifact_id: str, start: int = 0, length: int = 2000
        ) -> tuple[dict[str, Any], bool]:
            res = self.read_slice(artifact_id, start, min(length, 8000))
            return res, ("error" in res)

        @registry.simple_tool(
            "art__regex_search", "Regex search inside a saved artifact with offsets.", domain="art", source="local"
        )
        def art_regex_search(
            artifact_id: str, pattern: str, max_matches: int = 12, context_chars: int = 100
        ) -> tuple[dict[str, Any], bool]:
            res = self.regex_search(artifact_id, pattern, min(max_matches, 30), min(context_chars, 300))
            return res, ("error" in res)

        @registry.simple_tool(
            "art__list", "List all stored artifacts with byte sizes and sources.", domain="art", source="local"
        )
        def art_list() -> dict[str, Any]:
            with self._lock:
                return {"artifacts": list(self.manifest.values())}

        @registry.simple_tool(
            "core__note_add",
            "Save a grounded finding referencing artifact IDs, paths, or request IDs.",
            domain="core",
            source="local",
        )
        def note_add(
            title: str, evidence_refs: list[str], detail: str, severity: str = "info"
        ) -> dict[str, Any]:
            with self._lock:
                note = {
                    "id": f"note_{len(self.notes) + 1:03d}",
                    "severity": severity,
                    "title": title,
                    "evidence_refs": evidence_refs,
                    "detail": detail,
                }
                self.notes.append(note)
                hooks = list(self.note_hooks)
            for hook in hooks:
                try:
                    hook(note)
                except Exception:
                    pass
            return {"saved": note}

        @registry.simple_tool(
            "core__request_escalation",
            "Hand the next turn to the stronger analyst model.",
            domain="core",
            source="local",
        )
        def request_escalation(reason: str) -> dict[str, Any]:
            with self._lock:
                self.escalation_requested = reason
            return {"status": "escalation_scheduled", "reason": reason}

        @registry.simple_tool(
            "core__enable_domain",
            "Enable an extra registered tool domain (e.g. web, cmd, util, burp, log, sca, kb).",
            domain="core",
            source="local",
        )
        def enable_domain(domain: str) -> tuple[dict[str, Any], bool]:
            dom, avail = domain.strip(), registry.list_domains()
            if dom not in avail:
                return {"error": f"Unknown domain '{dom}'. Available: {avail}"}, True
            with self._lock:
                self.enabled_extra_domains.add(dom)
                active = sorted(self.enabled_extra_domains)
            return {"enabled_domain": dom, "active_extra_domains": active}, False

    def store_artifact(self, source_tool: str, content: str) -> dict[str, Any]:
        safe = re.sub(r"[^a-zA-Z0-9_-]", "_", source_tool)[:30]
        raw_b = content.encode("utf-8", errors="replace")
        sha = hashlib.sha256(raw_b).hexdigest()[:12]
        with self._lock:
            self._counter += 1
            art_id = f"art_{self._counter:04d}_{safe}"
            (self.artifact_dir / f"{art_id}.txt").write_text(content, encoding="utf-8", errors="replace")
            meta = {
                "artifact_id": art_id,
                "source_tool": source_tool,
                "byte_length": len(raw_b),
                "char_length": len(content),
                "line_count": content.count("\n") + 1,
                "sha256_short": sha,
            }
            self.manifest[art_id] = meta
        half = self.preview_chars // 2
        return {
            **meta,
            "preview_head": content[:half],
            "preview_tail": content[-half:] if len(content) > self.preview_chars else "",
            "hint": "Spilled to artifact. Use art__regex_search or art__read_slice.",
        }

    def read_slice(self, artifact_id: str, start: int = 0, length: int = 2000) -> dict[str, Any]:
        p = self.resolve_artifact_path(artifact_id)
        if not p:
            return {"error": f"Invalid or unknown artifact_id: {artifact_id}"}
        text, start = p.read_text(encoding="utf-8", errors="replace"), max(0, start)
        chunk = text[start : start + length]
        return {
            "artifact_id": artifact_id,
            "start": start,
            "returned_chars": len(chunk),
            "total_chars": len(text),
            "has_more": (start + length) < len(text),
            "content": chunk,
        }

    def regex_search(
        self, artifact_id: str, pattern: str, max_matches: int = 12, context_chars: int = 100
    ) -> dict[str, Any]:
        p = self.resolve_artifact_path(artifact_id)
        if not p:
            return {"error": f"Invalid or unknown artifact_id: {artifact_id}"}
        text = p.read_text(encoding="utf-8", errors="replace")
        try:
            compiled = re.compile(pattern, re.IGNORECASE)
        except re.error as exc:
            return {"error": f"Invalid regex: {exc}"}
        matches, total = [], 0
        for m in compiled.finditer(text):
            total += 1
            if len(matches) < max_matches:
                matches.append({
                    "offset": m.start(),
                    "match": m.group(0),
                    "snippet": text[max(0, m.start() - context_chars) : min(len(text), m.end() + context_chars)],
                })
        return {
            "artifact_id": artifact_id,
            "pattern": pattern,
            "returned_matches": len(matches),
            "total_matches": total,
            "has_more": total > len(matches),
            "matches": matches,
        }

    def _try_filter_http_list(
        self, parsed: Any, source_tool: str, call_args: dict[str, Any]
    ) -> dict[str, Any] | None:
        upstream_paginated = False
        if isinstance(parsed, dict):
            upstream_paginated = bool(_PAGINATION_KEYS & set(parsed.keys()))
            items = parsed.get("items") or parsed.get("requests") or parsed.get("entries")
        elif isinstance(parsed, list):
            items = parsed
        else:
            return None
        if not isinstance(items, list) or not items:
            return None
        dict_items = [it for it in items if isinstance(it, dict)]
        if not dict_items:
            return None
        if not ({"url", "method"} <= set(dict_items[0]) or {"request", "response"} <= set(dict_items[0])):
            return None

        req_offset = max(0, int(call_args.get("offset", 0) or 0))
        req_limit = min(max(1, int(call_args.get("limit", 20) or 20)), 50)
        if "offset" in call_args or "cursor" in call_args or "page" in call_args:
            upstream_paginated = True

        kept, dropped = [], 0
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                dropped += 1
                continue
            if str(item.get("url", "")).lower().split("?")[0].endswith(STATIC_EXTENSIONS):
                dropped += 1
                continue
            cleaned = dict(item)
            if isinstance(cleaned.get("headers"), dict):
                cleaned["headers"] = {
                    k: v for k, v in cleaned["headers"].items() if k.lower() not in NOISY_HEADERS
                }
            for bk in ("body", "response", "request"):
                if isinstance(cleaned.get(bk), str) and len(cleaned[bk]) > self.preview_chars:
                    cleaned[bk] = self.store_artifact(f"{source_tool}_{idx}_{bk}", cleaned[bk])
            kept.append(cleaned)

        if upstream_paginated:
            page = kept[:req_limit]
            up_meta = (
                parsed.get("meta")
                if isinstance(parsed, dict) and isinstance(parsed.get("meta"), dict)
                else {}
            )
            up_has_more = bool(
                up_meta.get("has_more", parsed.get("has_more", False) if isinstance(parsed, dict) else False)
            )
            meta: dict[str, Any] = {
                "returned": len(page),
                "offset": req_offset,
                "total_after_filter": len(kept),
                "filtered_out_static": dropped,
                "has_more": up_has_more or (len(kept) > len(page)),
                "upstream_paginated": True,
            }
        else:
            page = kept[req_offset : req_offset + req_limit]
            has_more = (req_offset + req_limit) < len(kept)
            meta = {
                "returned": len(page),
                "offset": req_offset,
                "total_after_filter": len(kept),
                "filtered_out_static": dropped,
                "has_more": has_more,
                "upstream_paginated": False,
            }
            if has_more:
                full_ref = self.store_artifact(
                    f"{source_tool}_full_list", json.dumps({"items": kept}, ensure_ascii=False)
                )
                meta["full_artifact_id"] = full_ref["artifact_id"]
                meta["hint"] = "Remaining items stored in full_artifact_id (use art__json_query or art__regex_search)."
        return {"items": page, "meta": meta}

    def process_tool_output(self, tool_name: str, raw_text: str, call_args: dict[str, Any]) -> str:
        try:
            filtered = self._try_filter_http_list(json.loads(raw_text), tool_name, call_args)
            if filtered is not None:
                s = json.dumps(filtered, ensure_ascii=False)
                return (
                    s
                    if len(s) <= self.max_inline_chars
                    else json.dumps(self.store_artifact(tool_name, s), ensure_ascii=False)
                )
        except (ValueError, TypeError):
            pass
        return (
            raw_text
            if len(raw_text) <= self.max_inline_chars
            else json.dumps(self.store_artifact(tool_name, raw_text), ensure_ascii=False)
        )

    def compact_history(
        self, messages: list[dict[str, Any]], max_history_chars: int, keep_recent: int = 8
    ) -> int:
        """3-pass hysteresis compaction: bulky tools -> bulky prose -> medium tools & large tool_call args."""
        total = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
        if total <= max_history_chars or len(messages) <= keep_recent:
            return 0
        target = int(max_history_chars * COMPACT_TARGET_RATIO)
        compacted = 0
        cutoff = len(messages) - keep_recent

        # Pass 1: bulky tool outputs (>800 chars)
        for i in range(cutoff):
            if total <= target:
                break
            m = messages[i]
            if m.get("role") == "tool" and len(str(m.get("content", ""))) > 800:
                old_len = len(m["content"])
                ref = self.store_artifact(f"compacted_{m.get('name', 'tool')}", m["content"])
                m["content"] = json.dumps({
                    "compacted": True,
                    "artifact_id": ref["artifact_id"],
                    "byte_length": ref["byte_length"],
                })
                total -= max(0, old_len - len(m["content"]))
                compacted += 1

        # Pass 2: bulky assistant/user prose (>1200 chars), keeping tool_calls arrays intact
        for i in range(cutoff):
            if total <= target:
                break
            m = messages[i]
            role, content = m.get("role"), m.get("content")
            if role in ("assistant", "user") and isinstance(content, str) and len(content) > 1200:
                old_len = len(content)
                ref = self.store_artifact(f"compacted_{role}_{i}", content)
                m["content"] = (
                    f"[Compacted {role} message -> artifact `{ref['artifact_id']}` "
                    f"({ref['byte_length']} bytes). Inspect via art__read_slice if needed.]"
                )
                total -= max(0, old_len - len(m["content"]))
                compacted += 1

        # Pass 3: medium tool outputs (>200 chars) and oversized tool_call argument dicts (>600 chars)
        for i in range(cutoff):
            if total <= target:
                break
            m = messages[i]
            if m.get("role") == "tool" and len(str(m.get("content", ""))) > 200 and '"compacted": true' not in str(m.get("content", "")):
                old_len = len(m["content"])
                ref = self.store_artifact(f"compacted_{m.get('name', 'tool')}", m["content"])
                m["content"] = json.dumps({"compacted": True, "artifact_id": ref["artifact_id"]})
                total -= max(0, old_len - len(m["content"]))
                compacted += 1
            elif m.get("role") == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    raw_args = json.dumps(tc.get("arguments", {}), ensure_ascii=False)
                    if len(raw_args) > 600:
                        ref = self.store_artifact(f"compacted_args_{tc.get('name', 'tool')}", raw_args)
                        tc["arguments"] = {"_compacted_artifact": ref["artifact_id"]}
                        total -= max(0, len(raw_args) - len(json.dumps(tc["arguments"])))
                        compacted += 1
        return compacted
