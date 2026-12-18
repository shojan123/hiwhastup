"""PLUGIN 1/5: Bounded CLI runner (Ctrl+C safe, Windows /cmd), proxy/SSL/no-redirect HTTP probe & util decoders."""
from __future__ import annotations
import asyncio
import base64
import difflib
import hashlib
import json
import math
import os
import shlex
import shutil
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Literal
from ..middleware import ContextMiddleware
from ..registry import ToolRegistry


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = [0] * 256
    for b in data:
        counts[b] += 1
    return -sum((c / len(data)) * math.log2(c / len(data)) for c in counts if c)


def _json_extract(obj: Any, path: str) -> list[Any]:
    cur = [obj]
    for tok in [t for t in path.replace("[", ".[").split(".") if t]:
        nxt = []
        if tok == "[*]":
            for it in cur:
                if isinstance(it, list):
                    nxt.extend(it)
                elif isinstance(it, dict):
                    nxt.extend(it.values())
        elif tok.startswith("[") and tok.endswith("]"):
            idx = int(tok[1:-1])
            for it in cur:
                if isinstance(it, list) and -len(it) <= idx < len(it):
                    nxt.append(it[idx])
        else:
            for it in cur:
                if isinstance(it, dict) and tok in it:
                    nxt.append(it[tok])
        cur = nxt
    return cur


def _headers_to_multi_dict(hdrs: Any) -> dict[str, str | list[str]]:
    out: dict[str, Any] = {}
    for k, v in hdrs.items():
        if k in out:
            out[k] = out[k] + [v] if isinstance(out[k], list) else [out[k], v]
        else:
            out[k] = v
    return out


async def _read_bounded(stream: asyncio.StreamReader | None, max_bytes: int) -> tuple[bytes, bool]:
    if stream is None:
        return b"", False
    buf, total, truncated = bytearray(), 0, False
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            break
        if total < max_bytes:
            take = min(len(chunk), max_bytes - total)
            buf.extend(chunk[:take])
            total += take
            if take < len(chunk):
                truncated = True
        else:
            truncated = True
    return bytes(buf), truncated


def _split_cli_args(arg_str: str) -> list[str]:
    is_win = os.name == "nt"
    parts = shlex.split(arg_str, posix=not is_win)
    if is_win:
        return [
            p[1:-1] if len(p) >= 2 and p[0] == p[-1] and p[0] in ('"', "'") else p
            for p in parts
        ]
    return parts


def register(registry: ToolRegistry, context: dict[str, Any]) -> None:
    mw: ContextMiddleware = context["middleware"]
    ws: Path = context["workspace_root"]
    st = context.get("plugin_settings", {}).get("toolkit", {})
    cmd_to = int(st.get("cmd_timeout_sec", 30))
    http_to = int(st.get("http_timeout_sec", 15))
    max_out_bytes = int(st.get("max_output_bytes", 2_097_152))

    @registry.simple_tool(
        "cmd__run",
        "Run a local CLI binary with bounded output, timeout & Ctrl+C process cleanup.",
        domain="cmd",
        source="plugin:toolkit",
        parallel_safe=False,
    )
    async def cmd_run(
        program: str, args: list[str] = [], cwd: str = "", timeout_sec: int = cmd_to
    ) -> tuple[dict[str, Any], bool]:
        exe = shutil.which(program)
        if not exe:
            return {"error": f"Executable not found on PATH: {program}"}, True
        work = Path(cwd).resolve() if cwd else ws
        if not work.exists():
            return {"error": f"Directory not found: {work}"}, True
        t0 = time.perf_counter()
        proc = await asyncio.create_subprocess_exec(
            exe,
            *[str(a) for a in args],
            cwd=str(work),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            async def _collect():
                (out_b, out_trunc), (err_b, err_trunc) = await asyncio.gather(
                    _read_bounded(proc.stdout, max_out_bytes),
                    _read_bounded(proc.stderr, max_out_bytes // 4),
                )
                await proc.wait()
                return out_b, out_trunc, err_b, err_trunc

            out_b, out_trunc, err_b, err_trunc = await asyncio.wait_for(
                _collect(), timeout=min(timeout_sec, 300)
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return {"error": f"Timed out after {timeout_sec}s", "program": program}, True
        except asyncio.CancelledError:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
            raise

        out = out_b.decode("utf-8", errors="replace")
        err = err_b.decode("utf-8", errors="replace")
        res: dict[str, Any] = {
            "program": program,
            "exit_code": proc.returncode,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "stdout_truncated": out_trunc,
            "stdout": mw.store_artifact(f"cmd_{program}_out", out) if len(out) > mw.preview_chars else out,
        }
        if err:
            res["stderr_truncated"] = err_trunc
            res["stderr"] = mw.store_artifact(f"cmd_{program}_err", err) if len(err) > 500 else err
        return res, (proc.returncode != 0)

    @registry.simple_tool(
        "cmd__http_probe",
        "Send an HTTP request (supports proxy, verify_ssl, follow_redirects & multi-valued headers).",
        domain="cmd",
        source="plugin:toolkit",
        parallel_safe=False,
    )
    async def http_probe(
        url: str,
        method: str = "GET",
        headers: dict[str, Any] = {},
        body: str = "",
        timeout_sec: int = http_to,
        proxy: str = "",
        verify_ssl: bool = True,
        follow_redirects: bool = True,
    ) -> tuple[dict[str, Any], bool]:
        def _send():
            handlers: list[Any] = []
            if proxy:
                handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
            if not follow_redirects:
                handlers.append(_NoRedirectHandler())
            ctx = ssl.create_default_context() if verify_ssl else ssl._create_unverified_context()
            handlers.append(urllib.request.HTTPSHandler(context=ctx))
            opener = urllib.request.build_opener(*handlers)
            req = urllib.request.Request(
                url,
                data=body.encode("utf-8") if body else None,
                headers={str(k): str(v) for k, v in headers.items()},
                method=method.upper(),
            )
            t0 = time.perf_counter()
            try:
                with opener.open(req, timeout=min(timeout_sec, 60)) as r:
                    txt = r.read(max_out_bytes).decode("utf-8", errors="replace")
                    return {
                        "url": r.geturl(),
                        "status": r.status,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                        "headers": _headers_to_multi_dict(r.headers),
                        "body": mw.store_artifact("http_probe", txt) if len(txt) > mw.preview_chars else txt,
                    }, False
            except urllib.error.HTTPError as e:
                txt = e.read(max_out_bytes).decode("utf-8", errors="replace")
                return {
                    "url": e.geturl(),
                    "status": e.code,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "headers": _headers_to_multi_dict(e.headers),
                    "body": mw.store_artifact("http_probe_err", txt) if len(txt) > mw.preview_chars else txt,
                }, False
            except Exception as exc:
                return {"error": f"{type(exc).__name__}: {exc}", "url": url}, True

        return await asyncio.to_thread(_send)

    @registry.simple_tool(
        "art__decode_inspect",
        "Decode/inspect JWT, standard & URL-safe Base64, Hex, URL/form encoding, hashes & entropy.",
        domain="util",
        source="plugin:toolkit",
    )
    def decode_inspect(
        data: str,
        mode: Literal["auto", "jwt", "base64_decode", "base64_encode", "url_decode", "hex_decode", "hashes"] = "auto",
    ) -> dict[str, Any]:
        raw = data.encode("utf-8", errors="replace")
        res: dict[str, Any] = {"length": len(data), "entropy": round(_entropy(raw), 3)}
        if mode in ("auto", "hashes"):
            res["md5"] = hashlib.md5(raw).hexdigest()
            res["sha256"] = hashlib.sha256(raw).hexdigest()
        if mode in ("auto", "jwt") and data.count(".") == 2:
            try:
                p = data.split(".")
                dec = [
                    json.loads(base64.urlsafe_b64decode(x + "=" * (-len(x) % 4)).decode("utf-8"))
                    for x in p[:2]
                ]
                res["jwt"] = {"header": dec[0], "payload": dec[1], "signature_len": len(p[2])}
            except Exception as e:
                if mode == "jwt":
                    res["jwt_error"] = str(e)
        if mode in ("auto", "base64_decode"):
            s = data.strip()
            padded = s + "=" * (-len(s) % 4)
            decoded = None
            if len(s) >= 4 and all(c.isalnum() or c in "+/=-_" for c in s):
                for is_url, fn in (
                    (False, lambda x: base64.b64decode(x, validate=True)),
                    (True, base64.urlsafe_b64decode),
                ):
                    if is_url and "-" not in s and "_" not in s:
                        continue
                    try:
                        b = fn(padded)
                        if b and (mode == "base64_decode" or all(ch >= 9 for ch in b[:64])):
                            decoded = b.decode("utf-8", errors="replace")[:1000]
                            break
                    except Exception:
                        continue
            if decoded is not None:
                res["base64_decoded"] = decoded
            elif mode == "base64_decode":
                res["base64_error"] = "Invalid base64 / urlsafe-base64 input"
        if mode == "base64_encode":
            res["base64_encoded"] = base64.b64encode(raw).decode("ascii")
        if mode in ("auto", "url_decode") and ("%" in data or "+" in data):
            res["url_decoded"] = urllib.parse.unquote_plus(data)
        if mode in ("auto", "hex_decode"):
            cl = data.strip().removeprefix("0x")
            if len(cl) >= 4 and len(cl) % 2 == 0:
                try:
                    res["hex_decoded"] = bytes.fromhex(cl).decode("utf-8", errors="replace")[:1000]
                except ValueError as e:
                    if mode == "hex_decode":
                        res["hex_error"] = str(e)
        return res

    @registry.simple_tool(
        "art__diff", "Unified diff between two stored artifacts.", domain="util", source="plugin:toolkit"
    )
    def art_diff(artifact_a: str, artifact_b: str, context_lines: int = 3) -> tuple[str, bool]:
        pa = mw.resolve_artifact_path(artifact_a)
        pb = mw.resolve_artifact_path(artifact_b)
        if not pa or not pb:
            return json.dumps({"error": "Invalid or missing artifact(s)"}), True
        diff = "".join(
            difflib.unified_diff(
                pa.read_text(errors="replace").splitlines(True),
                pb.read_text(errors="replace").splitlines(True),
                artifact_a,
                artifact_b,
                n=context_lines,
            )
        )
        return (diff or "No differences found."), False

    @registry.simple_tool(
        "art__json_query",
        "Extract values from a JSON artifact using paths like items[*].url.",
        domain="util",
        source="plugin:toolkit",
    )
    def art_json_query(artifact_id: str, path: str, limit: int = 50) -> tuple[dict[str, Any], bool]:
        p = mw.resolve_artifact_path(artifact_id)
        if not p:
            return {"error": f"Invalid or unknown artifact_id: {artifact_id}"}, True
        try:
            hits = _json_extract(json.loads(p.read_text(encoding="utf-8", errors="replace")), path)
            return {
                "artifact_id": artifact_id,
                "path": path,
                "total_matches": len(hits),
                "has_more": len(hits) > limit,
                "matches": hits[:limit],
            }, False
        except Exception as exc:
            return {"error": f"JSON query failed: {exc}"}, True

    async def _slash_cmd(arg_str: str, orch: Any) -> None:
        parts = _split_cli_args(arg_str)
        if not parts:
            print("Usage: /cmd <program> [args...]")
            return
        raw, is_err = await registry.execute("cmd__run", {"program": parts[0], "args": parts[1:]})
        parsed = json.loads(raw)
        stdout_val = parsed.get("stdout")
        if isinstance(stdout_val, dict) and "artifact_id" in stdout_val:
            art_id = stdout_val["artifact_id"]
            orch.messages.append({
                "role": "user",
                "content": f"[User ran `{' '.join(parts)}` (exit={parsed.get('exit_code')}) -> stdout in artifact `{art_id}`]",
            })
            print(f"Stdout saved -> {art_id} (exit={parsed.get('exit_code')})")
        else:
            orch.messages.append({
                "role": "user",
                "content": f"[User ran `{' '.join(parts)}` (err={is_err})]:\n{raw}",
            })
            print(f"Ran `{parts[0]}` (exit={parsed.get('exit_code')}, {len(raw)} chars inline)")

    context.setdefault("commands", {})["/cmd"] = (
        _slash_cmd,
        "Run a local CLI command (Windows-safe) and feed output into context",
    )
