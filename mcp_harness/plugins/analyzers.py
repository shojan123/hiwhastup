"""PLUGIN 3/5: Streaming JSONL/CSV log aggregator, IOC extractor, null-safe SARIF triage & TLS/SameSite audit."""
from __future__ import annotations
import asyncio
import csv
import json
import re
import socket
import ssl
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Literal
from ..middleware import ContextMiddleware
from ..registry import ToolRegistry

SECURITY_HEADERS = (
    "strict-transport-security",
    "content-security-policy",
    "x-content-type-options",
    "x-frame-options",
    "referrer-policy",
    "permissions-policy",
    "cross-origin-opener-policy",
    "cross-origin-resource-policy",
)
IOC_PATTERNS = {
    "ipv4": re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
    "url": re.compile(r"\bhttps?://[^\s'\"<>\)\]]+"),
    "domain": re.compile(
        r"\b(?:[a-zA-Z0-9-]{1,63}\.)+(?:com|net|org|io|dev|app|gov|edu|mil|cl|uk|de|ru|cn|xyz|top|info|biz|co|local)\b"
    ),
    "cve": re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE),
    "sha256": re.compile(r"\b[a-fA-F0-9]{64}\b"),
    "md5": re.compile(r"\b[a-fA-F0-9]{32}\b"),
    "email": re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b"),
}


def _parse_cookie_flags(cookie_hdr: str) -> dict[str, Any]:
    parts = [p.strip() for p in cookie_hdr.split(";") if p.strip()]
    name = parts[0].split("=", 1)[0].strip() if parts else ""
    attrs = {p.lower() for p in parts[1:]}
    samesite = "missing"
    for p in parts[1:]:
        if p.lower().startswith("samesite="):
            samesite = p.split("=", 1)[1].strip()
    return {
        "name": name,
        "secure": "secure" in attrs,
        "httponly": "httponly" in attrs,
        "samesite": samesite,
    }


def register(registry: ToolRegistry, context: dict[str, Any]) -> None:
    mw: ContextMiddleware = context["middleware"]
    ws: Path = context["workspace_root"]

    def _src(ref: str) -> Path | None:
        a = mw.resolve_artifact_path(ref)
        if a:
            return a
        p = Path(ref)
        r = p.resolve() if p.is_absolute() else (ws / p).resolve()
        return r if r.is_file() else None

    @registry.simple_tool(
        "log__aggregate",
        "Stream JSONL/CSV line-by-line to filter rows and count top-N values.",
        domain="log",
        source="plugin:analyzers",
    )
    def log_aggregate(
        file_or_artifact: str,
        group_by: str,
        format: Literal["jsonl", "csv"] = "jsonl",
        filter_field: str = "",
        filter_contains: str = "",
        top_n: int = 20,
    ) -> tuple[dict[str, Any], bool]:
        path = _src(file_or_artifact)
        if not path:
            return {"error": f"Not found: {file_or_artifact}"}, True
        total, matched, counts, fval = 0, 0, Counter(), filter_contains.lower()
        with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            if format == "csv":
                rows: Any = csv.DictReader(fh)
            else:
                def _iter():
                    for ln in fh:
                        try:
                            o = json.loads(ln)
                            if isinstance(o, dict):
                                yield o
                        except ValueError:
                            continue
                rows = _iter()
            for row in rows:
                total += 1
                if filter_field and fval not in str(row.get(filter_field, "")).lower():
                    continue
                matched += 1
                counts[str(row.get(group_by, "<missing>"))] += 1
        return {
            "source": file_or_artifact,
            "rows_total": total,
            "rows_matched": matched,
            "unique": len(counts),
            "top_values": [{"value": k, "count": v} for k, v in counts.most_common(min(top_n, 100))],
        }, False

    @registry.simple_tool(
        "log__extract_iocs",
        "Stream a file/artifact and extract deduplicated IPs, URLs, domains, CVEs, hashes & emails.",
        domain="log",
        source="plugin:analyzers",
    )
    def extract_iocs(file_or_artifact: str, max_per_type: int = 50) -> tuple[dict[str, Any], bool]:
        path = _src(file_or_artifact)
        if not path:
            return {"error": f"Not found: {file_or_artifact}"}, True
        seen_l = {k: [] for k in IOC_PATTERNS}
        seen_s = {k: set() for k in IOC_PATTERNS}
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                for k, pat in IOC_PATTERNS.items():
                    for m in pat.finditer(ln):
                        v = m.group(0).upper() if k == "cve" else m.group(0)
                        if v not in seen_s[k]:
                            seen_s[k].add(v)
                            seen_l[k].append(v)
        cap = min(max_per_type, 200)
        return {
            "source": file_or_artifact,
            "counts": {k: len(v) for k, v in seen_l.items()},
            "iocs": {k: v[:cap] for k, v in seen_l.items()},
        }, False

    @registry.simple_tool(
        "log__sarif_triage",
        "Summarize a SARIF report respecting rule defaultConfiguration.level.",
        domain="log",
        source="plugin:analyzers",
    )
    def sarif_triage(
        file_or_artifact: str,
        min_level: Literal["note", "warning", "error"] = "warning",
        limit: int = 30,
    ) -> tuple[dict[str, Any], bool]:
        path = _src(file_or_artifact)
        if not path:
            return {"error": f"SARIF not found: {file_or_artifact}"}, True
        rank = {"none": 0, "note": 1, "warning": 2, "error": 3}
        mr = rank.get(min_level, 2)
        doc = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        by_rule: Counter[str] = Counter()
        findings: list[dict[str, Any]] = []
        for run in doc.get("runs") or []:
            driver = (run.get("tool") or {}).get("driver") or {}
            tname = driver.get("name", "unknown")
            rule_defaults: dict[str, str] = {}
            for comp in [driver, *((run.get("tool") or {}).get("extensions") or [])]:
                for rule in (comp.get("rules") or []):
                    if isinstance(rule, dict) and rule.get("id"):
                        lvl = (rule.get("defaultConfiguration") or {}).get("level")
                        if lvl:
                            rule_defaults[rule["id"]] = lvl
            for r in run.get("results") or []:
                rid = r.get("ruleId") or "unknown"
                lv = r.get("level") or rule_defaults.get(rid, "warning")
                if rank.get(lv, 2) < mr:
                    continue
                by_rule[rid] += 1
                if len(findings) < min(limit, 100):
                    loc0 = ((r.get("locations") or [{}])[0]) or {}
                    phys = loc0.get("physicalLocation") or {}
                    uri = (phys.get("artifactLocation") or {}).get("uri", "")
                    ln = (phys.get("region") or {}).get("startLine")
                    findings.append({
                        "tool": tname,
                        "rule_id": rid,
                        "level": lv,
                        "location": f"{uri}:{ln}" if ln else uri,
                        "message": ((r.get("message") or {}).get("text") or "")[:240],
                    })
        return {
            "total_matching": sum(by_rule.values()),
            "top_rules": [{"rule_id": k, "count": v} for k, v in by_rule.most_common(20)],
            "findings": findings,
        }, False

    @registry.simple_tool(
        "log__tls_header_audit",
        "Inspect TLS (with self-signed fallback), OWASP headers & Set-Cookie SameSite flags.",
        domain="log",
        source="plugin:analyzers",
        parallel_safe=False,
    )
    async def tls_header_audit(url: str, timeout_sec: int = 10) -> tuple[dict[str, Any], bool]:
        p = urllib.parse.urlparse(url)
        host = p.hostname or ""
        port = p.port or (443 if p.scheme == "https" else 80)

        def _run():
            rep: dict[str, Any] = {"url": url, "tls": None, "headers": {}, "missing_headers": [], "cookies": []}
            http_ctx = ssl.create_default_context()
            if p.scheme == "https" and host:
                try:
                    with socket.create_connection((host, port), timeout=timeout_sec) as s:
                        with http_ctx.wrap_socket(s, server_hostname=host) as ss:
                            c = ss.getpeercert()
                            rep["tls"] = {
                                "verified": True,
                                "protocol": ss.version(),
                                "cipher": ss.cipher(),
                                "not_after": c.get("notAfter"),
                                "issuer": dict(x[0] for x in c.get("issuer", ())),
                            }
                except ssl.SSLError as verify_err:
                    http_ctx = ssl._create_unverified_context()
                    try:
                        with socket.create_connection((host, port), timeout=timeout_sec) as s:
                            with http_ctx.wrap_socket(s, server_hostname=host) as ss:
                                der = ss.getpeercert(binary_form=True)
                                rep["tls"] = {
                                    "verified": False,
                                    "verify_error": str(verify_err),
                                    "protocol": ss.version(),
                                    "cipher": ss.cipher(),
                                    "cert_der_bytes": len(der) if der else 0,
                                }
                    except Exception as exc:
                        rep["tls"] = {"verified": False, "error": f"{type(exc).__name__}: {exc}"}
                except Exception as exc:
                    rep["tls"] = {"verified": False, "error": f"{type(exc).__name__}: {exc}"}
            opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=http_ctx))
            try:
                with opener.open(
                    urllib.request.Request(url, headers={"User-Agent": "mcp-harness/3.1"}), timeout=timeout_sec
                ) as r:
                    rep["status"], hdrs = r.status, r.headers
            except urllib.error.HTTPError as e:
                rep["status"], hdrs = e.code, e.headers
            except Exception as exc:
                rep["http_error"] = f"{type(exc).__name__}: {exc}"
                return rep
            lmap = {k.lower(): v for k, v in hdrs.items()}
            for h in SECURITY_HEADERS:
                if h in lmap:
                    rep["headers"][h] = lmap[h]
                else:
                    rep["missing_headers"].append(h)
            for ck in hdrs.get_all("Set-Cookie") or []:
                rep["cookies"].append(_parse_cookie_flags(ck))
            return rep

        data = await asyncio.to_thread(_run)
        return data, ("http_error" in data)
