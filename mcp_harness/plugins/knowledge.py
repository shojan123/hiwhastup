"""PLUGIN 5/5: Thread-safe SQLite FTS5 KB (insert/update/delete triggers) & valid SARIF 2.1.0 regions/rules."""
from __future__ import annotations
import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from ..registry import ToolRegistry


def _fts_quote(q: str) -> str:
    return " ".join('"' + t.replace('"', '""') + '"' for t in q.split() if t.strip()) or '""'


def _ref_to_sarif_location(ref: str) -> dict[str, Any]:
    m = re.match(r"^(.+?):(\d+)(?::(\d+))?$", ref)
    if m and not re.match(r"^[a-zA-Z]+://", ref):
        phys: dict[str, Any] = {
            "artifactLocation": {"uri": m.group(1)},
            "region": {"startLine": int(m.group(2))},
        }
        if m.group(3):
            phys["region"]["startColumn"] = int(m.group(3))
        return {"physicalLocation": phys}
    return {"physicalLocation": {"artifactLocation": {"uri": ref}}}


class KnowledgeBase:
    def __init__(self, db_path: Path) -> None:
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.executescript("""
                CREATE TABLE IF NOT EXISTS findings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    created_at TEXT,
                    severity TEXT,
                    title TEXT,
                    evidence_refs TEXT,
                    detail TEXT
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS findings_fts USING fts5(
                    title, detail, evidence_refs, content='findings', content_rowid='id'
                );
                CREATE TRIGGER IF NOT EXISTS findings_ai AFTER INSERT ON findings BEGIN
                    INSERT INTO findings_fts(rowid, title, detail, evidence_refs)
                    VALUES (new.id, new.title, new.detail, new.evidence_refs);
                END;
                CREATE TRIGGER IF NOT EXISTS findings_ad AFTER DELETE ON findings BEGIN
                    INSERT INTO findings_fts(findings_fts, rowid, title, detail, evidence_refs)
                    VALUES ('delete', old.id, old.title, old.detail, old.evidence_refs);
                END;
                CREATE TRIGGER IF NOT EXISTS findings_au AFTER UPDATE ON findings BEGIN
                    INSERT INTO findings_fts(findings_fts, rowid, title, detail, evidence_refs)
                    VALUES ('delete', old.id, old.title, old.detail, old.evidence_refs);
                    INSERT INTO findings_fts(rowid, title, detail, evidence_refs)
                    VALUES (new.id, new.title, new.detail, new.evidence_refs);
                END;
            """)
            self.conn.commit()

    def add_finding(
        self, session_id: str, title: str, evidence_refs: list[str], detail: str, severity: str = "info"
    ) -> int:
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO findings(session_id, created_at, severity, title, evidence_refs, detail) "
                "VALUES (?,?,?,?,?,?)",
                (session_id, datetime.now(timezone.utc).isoformat(), severity, title, json.dumps(evidence_refs), detail),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def update_finding(
        self, finding_id: int, title: str, detail: str, severity: str | None = None
    ) -> bool:
        with self._lock:
            if severity is not None:
                cur = self.conn.execute(
                    "UPDATE findings SET title=?, detail=?, severity=? WHERE id=?",
                    (title, detail, severity, finding_id),
                )
            else:
                cur = self.conn.execute(
                    "UPDATE findings SET title=?, detail=? WHERE id=?", (title, detail, finding_id)
                )
            self.conn.commit()
            return cur.rowcount > 0

    def delete_finding(self, finding_id: int) -> bool:
        with self._lock:
            cur = self.conn.execute("DELETE FROM findings WHERE id=?", (finding_id,))
            self.conn.commit()
            return cur.rowcount > 0

    def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT f.* FROM findings_fts fts JOIN findings f ON f.id = fts.rowid "
                "WHERE findings_fts MATCH ? ORDER BY rank LIMIT ?",
                (_fts_quote(query), limit),
            ).fetchall()
            return [{**dict(r), "evidence_refs": json.loads(r["evidence_refs"])} for r in rows]

    def export_sarif(self, notes: list[dict[str, Any]], out_path: Path) -> Path:
        lvl = {"high": "error", "critical": "error", "medium": "warning", "low": "note", "info": "note"}
        rules_map: dict[str, dict[str, Any]] = {}
        results = []
        for n in notes:
            rid = n.get("id", "HARNESS-NOTE")
            level = lvl.get(n.get("severity", "warning").lower(), "warning")
            rules_map[rid] = {
                "id": rid,
                "shortDescription": {"text": n["title"]},
                "defaultConfiguration": {"level": level},
            }
            results.append({
                "ruleId": rid,
                "level": level,
                "message": {"text": f"{n['title']}\n\n{n['detail']}"},
                "locations": [_ref_to_sarif_location(r) for r in n.get("evidence_refs", [])[:3]],
            })
        sarif = {
            "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "version": "2.1.0",
            "runs": [{
                "tool": {"driver": {"name": "mcp_harness", "version": "3.1.0", "rules": list(rules_map.values())}},
                "results": results,
            }],
        }
        out_path.write_text(json.dumps(sarif, indent=2, ensure_ascii=False), encoding="utf-8")
        return out_path

    def close(self) -> None:
        with self._lock:
            self.conn.close()


def register(registry: ToolRegistry, context: dict[str, Any]) -> None:
    mw, sid = context["middleware"], context["session_id"]
    db_name = context.get("plugin_settings", {}).get("knowledge", {}).get("db_filename", ".harness_kb.db")
    kb = KnowledgeBase(Path(context.get("kb_path") or (context["workspace_root"] / db_name)))
    context["kb"] = kb
    mw.note_hooks.append(
        lambda n: kb.add_finding(sid, n["title"], n["evidence_refs"], n["detail"], n.get("severity", "info"))
    )

    @registry.simple_tool(
        "kb__search",
        "Full-text search across findings saved in past sessions (supports CVEs & headers).",
        domain="kb",
        source="plugin:knowledge",
    )
    def kb_search(query: str, limit: int = 10) -> dict[str, Any]:
        hits = kb.search(query, min(limit, 50))
        return {"query": query, "count": len(hits), "results": hits}

    cmds = context.setdefault("commands", {})
    cmds["/kb"] = (
        lambda arg, _o: print(json.dumps(kb.search(arg), indent=2, ensure_ascii=False) if arg else "Usage: /kb <query>"),
        "Search cross-session findings",
    )
    cmds["/export-sarif"] = (
        lambda arg, _o: print(f"Exported: {kb.export_sarif(mw.notes, Path(arg or 'findings.sarif'))}"),
        "Export findings to SARIF 2.1.0",
    )
    context.setdefault("cleanup_hooks", []).append(kb.close)
