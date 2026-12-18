"""PLUGIN 4/5: Full OSV vuln detail fetcher, broad manifest parser & token-accurate SPF/DMARC posture auditor."""
from __future__ import annotations
import asyncio
import json
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from ..registry import ToolRegistry


def _parse_manifest(p: Path) -> list[dict[str, str]] | None:
    fn = p.name.lower()
    text = p.read_text(encoding="utf-8", errors="replace")
    if fn.endswith(".txt"):
        out = []
        for raw in text.splitlines():
            ln = raw.split("#", 1)[0].split(";", 1)[0].strip()
            if m := re.match(r"^([A-Za-z0-9_.-]+)(?:\[[^\]]+\])?\s*(===?|~=|>=)\s*([A-Za-z0-9_.+-]+)", ln):
                out.append({
                    "ecosystem": "PyPI",
                    "name": m.group(1),
                    "version": m.group(3),
                    "pin_type": "exact" if m.group(2) in ("==", "===") else "range",
                })
        return out
    if fn == "pyproject.toml":
        out = []
        for m in re.finditer(
            r'["\']([A-Za-z0-9_.-]+)(?:\[[^\]]+\])?\s*(===?|~=|>=)\s*([A-Za-z0-9_.+-]+)', text
        ):
            out.append({
                "ecosystem": "PyPI",
                "name": m.group(1),
                "version": m.group(3),
                "pin_type": "exact" if m.group(2) in ("==", "===") else "range",
            })
        return out
    if fn == "package-lock.json":
        doc, seen, out = json.loads(text), set(), []
        for k, meta in (doc.get("packages") or {}).items():
            if not k or not isinstance(meta, dict) or not meta.get("version"):
                continue
            pair = (meta.get("name") or k.split("node_modules/")[-1], str(meta["version"]))
            if pair not in seen:
                seen.add(pair)
                out.append({"ecosystem": "npm", "name": pair[0], "version": pair[1], "pin_type": "exact"})

        def _walk_v1(deps: dict[str, Any]) -> None:
            for nm, meta in deps.items():
                if isinstance(meta, dict) and meta.get("version"):
                    pair = (nm, str(meta["version"]))
                    if pair not in seen:
                        seen.add(pair)
                        out.append({"ecosystem": "npm", "name": pair[0], "version": pair[1], "pin_type": "exact"})
                    if isinstance(meta.get("dependencies"), dict):
                        _walk_v1(meta["dependencies"])

        if not out and isinstance(doc.get("dependencies"), dict):
            _walk_v1(doc["dependencies"])
        return out
    if fn == "package.json":
        doc, out = json.loads(text), []
        for sec in ("dependencies", "devDependencies"):
            for nm, ver in (doc.get(sec) or {}).items():
                vstr = str(ver).strip()
                cleaned = re.sub(r"^[\^~>=<\s]+", "", vstr).split()[0]
                if re.match(r"^\d+\.\d+", cleaned):
                    out.append({
                        "ecosystem": "npm",
                        "name": nm,
                        "version": cleaned,
                        "pin_type": "exact" if vstr == cleaned else "range",
                    })
        return out
    if fn == "cargo.lock":
        out = []
        for blk in text.split("[[package]]")[1:]:
            nm = re.search(r'^name\s*=\s*"([^"]+)"', blk, re.M)
            vr = re.search(r'^version\s*=\s*"([^"]+)"', blk, re.M)
            if nm and vr:
                out.append({"ecosystem": "crates.io", "name": nm.group(1), "version": vr.group(1), "pin_type": "exact"})
        return out
    if fn == "go.mod":
        return [
            {"ecosystem": "Go", "name": m.group(1), "version": m.group(2), "pin_type": "exact"}
            for m in re.finditer(
                r"^\s*(?:require\s+)?([a-zA-Z0-9._/-]+\.[a-zA-Z0-9._/-]+)\s+(v\d+\.\d+\.\d+\S*)", text, re.M
            )
        ]
    return None


def _fetch_osv_detail(vuln_id: str) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(
            f"https://api.osv.dev/v1/vulns/{urllib.parse.quote(vuln_id)}", timeout=15
        ) as r:
            d = json.loads(r.read().decode("utf-8"))
            fixed = sorted({
                ev["fixed"]
                for af in (d.get("affected") or [])
                for rg in (af.get("ranges") or [])
                for ev in (rg.get("events") or [])
                if isinstance(ev, dict) and ev.get("fixed")
            })
            return {
                "id": vuln_id,
                "aliases": d.get("aliases") or [],
                "summary": (d.get("summary") or "")[:240],
                "severity": d.get("severity") or [],
                "fixed_versions": fixed[:8],
            }
    except Exception as exc:
        return {"id": vuln_id, "detail_error": str(exc)}


def _count_spf_lookups(rec: str) -> int:
    count = 0
    for tok in rec.split():
        t = tok.lstrip("+-~?").lower()
        if t in ("a", "mx", "ptr") or t.startswith(
            ("include:", "a:", "a/", "mx:", "mx/", "ptr:", "exists:", "redirect=")
        ):
            count += 1
    return count


def analyze_dns_policies(spf: list[str], dmarc: list[str], caa: list[str]) -> list[str]:
    gaps: list[str] = []
    if not spf:
        gaps.append("Missing SPF TXT record")
    else:
        if len(spf) > 1:
            gaps.append(f"Multiple SPF records ({len(spf)}) — RFC 7208 PermError")
        rec = spf[0].lower()
        toks = set(rec.split())
        if "+all" in toks or "all" in toks:
            gaps.append("SPF uses permissive '+all' (allows any sender)")
        elif "?all" in toks:
            gaps.append("SPF uses neutral '?all'")
        elif "~all" not in toks and "-all" not in toks:
            gaps.append("SPF missing terminating all mechanism (~all or -all)")
        lookups = _count_spf_lookups(rec)
        if lookups > 10:
            gaps.append(f"SPF exceeds 10-DNS-lookup limit ({lookups})")
    if not dmarc:
        gaps.append("Missing _dmarc TXT record")
    else:
        dm = dmarc[0].lower()
        if re.search(r"\bp=none\b", dm):
            gaps.append("DMARC policy is monitoring-only (p=none)")
        if "rua=" not in dm:
            gaps.append("DMARC missing rua= aggregate reporting URI")
        if m := re.search(r"\bpct=(\d+)", dm):
            if int(m.group(1)) < 100:
                gaps.append(f"DMARC partial enforcement (pct={m.group(1)})")
        if "sp=" not in dm and re.search(r"\bp=none\b", dm):
            gaps.append("DMARC missing subdomain policy (sp=)")
    if not caa:
        gaps.append("Missing CAA record (any CA can issue certs)")
    return gaps


def register(registry: ToolRegistry, context: dict[str, Any]) -> None:
    ws: Path = context["workspace_root"]

    @registry.simple_tool(
        "sca__osv_audit",
        "Audit requirements.txt, pyproject.toml, package-lock.json, package.json, Cargo.lock or go.mod via OSV.dev with full details.",
        domain="sca",
        source="plugin:supply_chain",
        parallel_safe=False,
    )
    async def osv_audit(manifest_path: str, max_details: int = 25) -> tuple[dict[str, Any], bool]:
        p = Path(manifest_path)
        res = p.resolve() if p.is_absolute() else (ws / p).resolve()
        if not res.exists():
            return {"error": f"Manifest not found: {res}"}, True
        pkgs = _parse_manifest(res)
        if pkgs is None:
            return {
                "error": "Supported: requirements.txt, pyproject.toml, package-lock.json, package.json, Cargo.lock, go.mod"
            }, True

        def _query():
            vulns, uniq_ids = [], []
            for i in range(0, len(pkgs), 500):
                batch = pkgs[i : i + 500]
                req = urllib.request.Request(
                    "https://api.osv.dev/v1/querybatch",
                    data=json.dumps({
                        "queries": [
                            {"version": x["version"], "package": {"name": x["name"], "ecosystem": x["ecosystem"]}}
                            for x in batch
                        ]
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=25) as r:
                    for pkg, item in zip(batch, json.loads(r.read().decode()).get("results", [])):
                        if item.get("vulns"):
                            ids = [v.get("id") for v in item["vulns"] if v.get("id")]
                            vulns.append({**pkg, "vuln_ids": ids})
                            for vid in ids:
                                if vid not in uniq_ids:
                                    uniq_ids.append(vid)
            details: dict[str, Any] = {}
            to_fetch = uniq_ids[: max(0, min(max_details, 50))]
            if to_fetch:
                with ThreadPoolExecutor(max_workers=6) as pool:
                    for det in pool.map(_fetch_osv_detail, to_fetch):
                        details[det["id"]] = det
            for v in vulns:
                v["details"] = [details[vid] for vid in v["vuln_ids"] if vid in details]
            return vulns

        try:
            found = await asyncio.to_thread(_query)
        except Exception as exc:
            return {"error": f"OSV query failed: {exc}"}, True
        return {
            "manifest": str(res),
            "packages_checked": len(pkgs),
            "vulnerable_count": len(found),
            "vulnerable_packages": found,
        }, False

    @registry.simple_tool(
        "sca__dns_posture",
        "Check SPF/DMARC policy strictness, CAA, MX & /.well-known/security.txt via DoH.",
        domain="sca",
        source="plugin:supply_chain",
        parallel_safe=False,
    )
    async def dns_posture(domain: str) -> dict[str, Any]:
        dom = domain.strip().lower().removeprefix("https://").removeprefix("http://").split("/")[0]

        def _doh(name: str, rtype: str) -> list[str]:
            try:
                req = urllib.request.Request(
                    f"https://cloudflare-dns.com/dns-query?name={urllib.parse.quote(name)}&type={rtype}",
                    headers={"Accept": "application/dns-json"},
                )
                with urllib.request.urlopen(req, timeout=10) as r:
                    return [a.get("data", "").strip('"') for a in json.loads(r.read().decode()).get("Answer", [])]
            except Exception:
                return []

        def _run():
            txt = _doh(dom, "TXT")
            dmarc = _doh(f"_dmarc.{dom}", "TXT")
            caa = _doh(dom, "CAA")
            mx = _doh(dom, "MX")
            spf = [r for r in txt if r.lower().startswith("v=spf1")]
            sec_txt = "missing"
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(f"https://{dom}/.well-known/security.txt"), timeout=8
                ) as r:
                    sec_txt = f"present ({r.status})"
            except Exception:
                pass
            return {
                "domain": dom,
                "spf": spf,
                "dmarc": dmarc,
                "caa": caa,
                "mx": mx,
                "security_txt": sec_txt,
                "gaps": analyze_dns_policies(spf, dmarc, caa),
            }

        return await asyncio.to_thread(_run)
