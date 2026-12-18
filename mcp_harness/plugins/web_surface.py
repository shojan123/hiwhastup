"""PLUGIN 2/5: HAR sitemap/diff, OpenAPI YAML+base-path drift, CSP/CORS lint & per-sink capped JS scanner."""
from __future__ import annotations
import json
import re
import urllib.parse
from collections import defaultdict
from pathlib import Path
from typing import Any
from ..middleware import ContextMiddleware, STATIC_EXTENSIONS
from ..registry import ToolRegistry

_UUID_RE = re.compile(
    r"^(?:[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}|[0-9a-fA-F]{32})$"
)
_HEX_RE = re.compile(r"^[0-9a-fA-F]{16,}$")
_INT_RE = re.compile(r"^\d+$")
_NORM_PARAM_RE = re.compile(r"\{(?:uuid|hash)\}")
JS_ROUTE_RE = re.compile(
    r"""['"`]((?:/api/|/v[0-9]+/|/graphql|/auth/|/admin/|/internal/)[^'"`\s<>]{1,120})['"`]"""
)
JS_GQL_RE = re.compile(r"\b(query|mutation|subscription)\s+([A-Za-z0-9_]+)\s*(?:\([^)]*\))?\s*\{")
JS_SOURCEMAP_RE = re.compile(r"//[#@]\s*sourceMappingURL=(\S+)")
JS_DOM_SINKS = [
    ("innerHTML/outerHTML", re.compile(r"\.(?:innerHTML|outerHTML)\s*=")),
    ("dangerouslySetInnerHTML", re.compile(r"\bdangerouslySetInnerHTML\b")),
    ("eval/new Function", re.compile(r"\b(?:eval\s*\(|new\s+Function\s*\()")),
    ("document.write", re.compile(r"\bdocument\.write(?:ln)?\s*\(")),
    ("postMessage_listener", re.compile(r"addEventListener\s*\(\s*['\"]message['\"]")),
    ("location_assign", re.compile(r"\b(?:window\.)?location(?:\.href)?\s*=")),
]


def _norm_path(path: str) -> str:
    return "/" + "/".join(
        "{uuid}" if _UUID_RE.fullmatch(s)
        else ("{id}" if _INT_RE.fullmatch(s)
              else ("{hash}" if _HEX_RE.fullmatch(s) else s))
        for s in path.split("/")
        if s
    )


def _body_keys(pd: dict[str, Any] | None) -> list[str]:
    if not isinstance(pd, dict):
        return []
    keys = {str(p["name"]) for p in (pd.get("params") or []) if isinstance(p, dict) and p.get("name")}
    txt, mime = pd.get("text") or "", str(pd.get("mimeType", "")).lower()
    if txt:
        if "json" in mime or txt.lstrip().startswith("{"):
            try:
                obj = json.loads(txt)
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        keys.add(str(k))
                        if isinstance(v, dict):
                            keys.update(f"{k}.{sk}" for sk in list(v)[:20])
            except ValueError:
                pass
        elif "x-www-form-urlencoded" in mime:
            keys.update(urllib.parse.parse_qs(txt).keys())
    return sorted(keys)


def _parse_har(path: Path) -> tuple[dict[str, dict[str, Any]], int]:
    entries = json.loads(path.read_text(encoding="utf-8", errors="replace")).get("log", {}).get("entries", [])
    eps: dict[str, dict[str, Any]] = {}
    dropped = 0
    for e in entries:
        req, resp = e.get("request", {}), e.get("response", {})
        p = urllib.parse.urlparse(req.get("url", ""))
        if p.path.lower().endswith(STATIC_EXTENSIONS):
            dropped += 1
            continue
        method, np = req.get("method", "GET").upper(), _norm_path(p.path or "/")
        key = f"{method} {p.netloc}{np}"
        rh = {h.get("name", "").lower(): h.get("value", "") for h in req.get("headers", []) if isinstance(h, dict)}
        auth = (
            ([rh["authorization"].split()[0] if rh["authorization"] else "Authorization"] if "authorization" in rh else [])
            + (["Cookie"] if "cookie" in rh else [])
            + [k for k in rh if any(x in k for x in ("api-key", "x-auth", "x-token"))]
        )
        rec = eps.setdefault(
            key,
            {
                "method": method,
                "host": p.netloc,
                "path_template": np,
                "count": 0,
                "statuses": set(),
                "auth": set(),
                "query_params": set(),
                "body_keys": set(),
                "sizes": [],
            },
        )
        rec["count"] += 1
        rec["statuses"].add(resp.get("status", 0))
        rec["auth"].update(auth or ["none"])
        rec["query_params"].update(urllib.parse.parse_qs(p.query).keys())
        rec["body_keys"].update(_body_keys(req.get("postData")))
        rec["sizes"].append(resp.get("content", {}).get("size", 0))
    return {
        k: {
            "method": v["method"],
            "host": v["host"],
            "path_template": v["path_template"],
            "count": v["count"],
            "statuses": sorted(v["statuses"]),
            "auth": sorted(v["auth"]),
            "query_params": sorted(v["query_params"]),
            "body_keys": sorted(v["body_keys"]),
            "avg_resp_bytes": round(sum(v["sizes"]) / max(len(v["sizes"]), 1)),
        }
        for k, v in eps.items()
    }, dropped


def _load_openapi_doc(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
            doc = yaml.safe_load(text)
            if isinstance(doc, dict):
                return doc
        except ImportError:
            pass
        doc_fb: dict[str, Any] = {"info": {}, "servers": [], "paths": {}}
        section, cur_path, cur_method = "", "", ""
        for raw in text.splitlines():
            if not raw.strip() or raw.lstrip().startswith("#"):
                continue
            indent = len(raw) - len(raw.lstrip())
            s = raw.strip()
            if indent == 0 and s.endswith(":"):
                section = s[:-1].strip()
                cur_path = cur_method = ""
                continue
            if indent == 0 and ":" in s:
                k, v = s.split(":", 1)
                doc_fb[k.strip()] = v.strip().strip("'\"")
                section = ""
                continue
            if section == "info" and ":" in s:
                k, v = s.split(":", 1)
                doc_fb["info"][k.strip()] = v.strip().strip("'\"")
            elif section == "servers" and "url:" in s:
                doc_fb["servers"].append({"url": s.split("url:", 1)[1].strip().strip("'\"")})
            elif section == "paths":
                if indent == 2 and s.endswith(":"):
                    cur_path = s[:-1].strip().strip("'\"")
                    doc_fb["paths"].setdefault(cur_path, {})
                    cur_method = ""
                elif indent == 4 and cur_path and s.endswith(":"):
                    cur_method = s[:-1].strip().lower()
                    doc_fb["paths"][cur_path][cur_method] = {}
                elif indent >= 6 and cur_path and cur_method and ":" in s:
                    k, v = s.split(":", 1)
                    kv = v.strip()
                    doc_fb["paths"][cur_path][cur_method][k.strip()] = (
                        [] if kv == "[]"
                        else (kv.lower() == "true" if kv.lower() in ("true", "false") else kv.strip("'\""))
                    )
        return doc_fb
    return json.loads(text)


def _extract_base_paths(spec: dict[str, Any]) -> list[str]:
    bases: list[str] = []
    if isinstance(spec.get("basePath"), str) and spec["basePath"].strip("/"):
        bases.append("/" + spec["basePath"].strip("/"))
    for srv in spec.get("servers") or []:
        if isinstance(srv, dict) and isinstance(srv.get("url"), str):
            p = urllib.parse.urlparse(srv["url"]).path.strip("/")
            if p:
                bases.append("/" + p)
    return sorted(set(bases)) or [""]


def register(registry: ToolRegistry, context: dict[str, Any]) -> None:
    mw: ContextMiddleware = context["middleware"]
    ws: Path = context["workspace_root"]

    def _res(s: str) -> Path:
        p = Path(s)
        return p.resolve() if p.is_absolute() else (ws / p).resolve()

    @registry.simple_tool(
        "web__har_sitemap",
        "Parse a .har capture into a normalized API sitemap (routes, auth, statuses, query & body keys).",
        domain="web",
        source="plugin:web_surface",
    )
    def har_sitemap(har_path: str, host_filter: str = "") -> tuple[dict[str, Any], bool]:
        p = _res(har_path)
        if not p.exists():
            return {"error": f"HAR not found: {p}"}, True
        eps, dropped = _parse_har(p)
        if host_filter:
            eps = {k: v for k, v in eps.items() if host_filter.lower() in v["host"].lower()}
        return {
            "unique_endpoints": len(eps),
            "filtered_static": dropped,
            "unauthenticated_count": sum(1 for v in eps.values() if v["auth"] == ["none"]),
            "endpoints": list(eps.values()),
        }, False

    @registry.simple_tool(
        "web__har_diff",
        "Diff two .har captures for unique routes, status deltas, auth & body key changes.",
        domain="web",
        source="plugin:web_surface",
    )
    def har_diff(har_a: str, har_b: str) -> tuple[dict[str, Any], bool]:
        pa, pb = _res(har_a), _res(har_b)
        if not pa.exists() or not pb.exists():
            return {"error": "HAR file(s) not found"}, True
        ma, _ = _parse_har(pa)
        mb, _ = _parse_har(pb)
        ka, kb = set(ma), set(mb)
        deltas = [
            {
                "endpoint": k,
                "a_statuses": ma[k]["statuses"],
                "b_statuses": mb[k]["statuses"],
                "a_auth": ma[k]["auth"],
                "b_auth": mb[k]["auth"],
                "a_body_keys": ma[k]["body_keys"],
                "b_body_keys": mb[k]["body_keys"],
            }
            for k in sorted(ka & kb)
            if (ma[k]["statuses"], ma[k]["auth"], ma[k]["body_keys"])
            != (mb[k]["statuses"], mb[k]["auth"], mb[k]["body_keys"])
        ]
        return {
            "only_in_a": sorted(ka - kb),
            "only_in_b": sorted(kb - ka),
            "shared_total": len(ka & kb),
            "shared_deltas": deltas,
        }, False

    @registry.simple_tool(
        "web__openapi_audit",
        "Audit an OpenAPI/Swagger JSON or YAML spec (including base paths) and optional drift vs .har.",
        domain="web",
        source="plugin:web_surface",
    )
    def openapi_audit(spec_path: str, har_path: str = "") -> tuple[dict[str, Any], bool]:
        sp = _res(spec_path)
        if not sp.exists():
            return {"error": f"Spec not found: {sp}"}, True
        spec = _load_openapi_doc(sp)
        gsec, base_paths = bool(spec.get("security")), _extract_base_paths(spec)
        routes: set[str] = set()
        no_auth: list[str] = []
        depr: list[str] = []
        for pt, methods in (spec.get("paths") or {}).items():
            if not isinstance(methods, dict):
                continue
            norm_rel = "/" + re.sub(r"\{[^}]+\}", "{id}", pt).strip("/")
            for m, op in methods.items():
                if m.lower() not in ("get", "post", "put", "patch", "delete", "options", "head") or not isinstance(op, dict):
                    continue
                for bp in base_paths:
                    full_p = (bp + norm_rel) if norm_rel != "/" else (bp or "/")
                    r = f"{m.upper()} {full_p}"
                    routes.add(r)
                    if op.get("security") == [] or (op.get("security") is None and not gsec):
                        no_auth.append(r)
                    if op.get("deprecated"):
                        depr.append(r)
        rep: dict[str, Any] = {
            "title": (spec.get("info") or {}).get("title"),
            "base_paths": base_paths,
            "total_ops": len(routes),
            "missing_auth": sorted(set(no_auth)),
            "deprecated": sorted(set(depr)),
        }
        if har_path and _res(har_path).exists():
            hm, _ = _parse_har(_res(har_path))
            obs = {f"{v['method']} {_NORM_PARAM_RE.sub('{id}', v['path_template'])}" for v in hm.values()}
            rep["drift_shadow_endpoints"] = sorted(obs - routes)
            rep["drift_unobserved_spec"] = sorted(routes - obs)
        return rep, False

    @registry.simple_tool(
        "web__policy_lint",
        "Lint CSP policy strings and CORS headers for misconfigurations.",
        domain="web",
        source="plugin:web_surface",
    )
    def policy_lint(csp: str = "", cors_headers: dict[str, Any] = {}) -> dict[str, Any]:
        issues = []
        if csp:
            dirs: dict[str, list[str]] = defaultdict(list)
            for part in csp.split(";"):
                toks = part.strip().split()
                if toks:
                    dirs[toks[0].lower()].extend(toks[1:])
            for req in ("default-src", "object-src", "frame-ancestors", "base-uri"):
                if req not in dirs:
                    issues.append({"area": "CSP", "severity": "medium", "detail": f"Missing '{req}'"})
            for d, vals in dirs.items():
                if "'unsafe-inline'" in vals and d in ("script-src", "default-src"):
                    issues.append({"area": "CSP", "severity": "high", "detail": f"'{d}' permits unsafe-inline"})
                if "'unsafe-eval'" in vals:
                    issues.append({"area": "CSP", "severity": "high", "detail": f"'{d}' permits unsafe-eval"})
                if "*" in vals and d in ("script-src", "default-src", "connect-src"):
                    issues.append({"area": "CSP", "severity": "high", "detail": f"'{d}' allows wildcard '*'"})
        if cors_headers:
            ch = {k.lower(): str(v).strip() for k, v in cors_headers.items()}
            acao = ch.get("access-control-allow-origin", "")
            acac = ch.get("access-control-allow-credentials", "").lower() == "true"
            if acao == "*" and acac:
                issues.append({"area": "CORS", "severity": "high", "detail": "ACAO '*' with ACAC true"})
            elif acao == "null" and acac:
                issues.append({"area": "CORS", "severity": "high", "detail": "ACAO 'null' with credentials"})
            if acao and acao != "*" and "origin" not in ch.get("vary", "").lower():
                issues.append({"area": "CORS", "severity": "low", "detail": "Missing Vary: Origin"})
        return {"issue_count": len(issues), "issues": issues}

    @registry.simple_tool(
        "web__js_surface_scan",
        "Scan a JS file/artifact (including minified bundles) with per-sink caps for routes, GraphQL, sourcemaps & DOM sinks.",
        domain="web",
        source="plugin:web_surface",
    )
    def js_surface_scan(
        file_or_artifact: str, max_hits: int = 60, max_per_sink: int = 12
    ) -> tuple[dict[str, Any], bool]:
        art = mw.resolve_artifact_path(file_or_artifact)
        path = art if art else _res(file_or_artifact)
        if not path.exists():
            return {"error": f"JS source not found: {file_or_artifact}"}, True
        text = path.read_text(encoding="utf-8", errors="replace")
        sinks: list[dict[str, Any]] = []
        sink_counts: dict[str, int] = {}
        cap_per = max(1, min(max_per_sink, max_hits))
        for sname, pat in JS_DOM_SINKS:
            found_for_sink = 0
            for m in pat.finditer(text):
                found_for_sink += 1
                if found_for_sink <= cap_per and len(sinks) < max_hits:
                    sinks.append({
                        "sink": sname,
                        "offset": m.start(),
                        "line": text.count("\n", 0, m.start()) + 1,
                        "snippet": text[max(0, m.start() - 60) : min(len(text), m.end() + 60)].replace("\n", " ").strip(),
                    })
            if found_for_sink:
                sink_counts[sname] = found_for_sink
        return {
            "source": file_or_artifact,
            "routes_found": sorted(set(JS_ROUTE_RE.findall(text)))[:max_hits],
            "graphql_ops": sorted(set(f"{k} {n}" for k, n in JS_GQL_RE.findall(text)))[:max_hits],
            "sourcemaps": sorted(set(JS_SOURCEMAP_RE.findall(text)))[:20],
            "sink_totals": sink_counts,
            "dom_sinks": sinks,
        }, False
