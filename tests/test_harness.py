"""Automated stdlib test suite: python -m unittest discover -s tests -v"""
from __future__ import annotations
import asyncio
import base64
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Literal, Optional

from mcp_harness.adapters import (
    AnthropicAdapter,
    GeminiAdapter,
    ModelRouter,
    OpenAICompatibleAdapter,
    _is_retryable,
    sanitize_schema_for_gemini,
)
from mcp_harness.cli import load_dotenv
from mcp_harness.mcp_client import sanitize_tool_name
from mcp_harness.middleware import ContextMiddleware
from mcp_harness.orchestrator import HarnessOrchestrator, detect_tool_loop
from mcp_harness.policy import ModelPricing, StagePolicy, TelemetryTracker
from mcp_harness.plugins.knowledge import KnowledgeBase
from mcp_harness.plugins.supply_chain import _count_spf_lookups, _parse_manifest, analyze_dns_policies
from mcp_harness.registry import ModelResponse, ToolCall, ToolRegistry, ToolSpec, TurnUsage


class TestCoreAndPlugins(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.ws = Path(self._td.name)
        self.sdir = self.ws / "sess"
        self.sdir.mkdir()
        self.reg = ToolRegistry()
        self.mw = ContextMiddleware(self.sdir, max_inline_chars=1200)
        self.mw.register_core_tools(self.reg)
        self.ctx = {
            "middleware": self.mw,
            "workspace_root": self.ws,
            "session_id": "s1",
            "plugin_settings": {"toolkit": {"cmd_timeout_sec": 10, "max_output_bytes": 1024}},
            "commands": {},
            "cleanup_hooks": [],
        }
        self.reg.load_plugins(["toolkit", "web_surface", "analyzers", "supply_chain", "knowledge"], self.ctx)

    def tearDown(self) -> None:
        for h in self.ctx["cleanup_hooks"]:
            h()
        self._td.cleanup()

    def test_artifact_path_containment_and_http_filter(self) -> None:
        ref = self.mw.store_artifact("ok", "secret_data")
        self.assertIsNotNone(self.mw.resolve_artifact_path(ref["artifact_id"]))
        self.assertIsNone(self.mw.resolve_artifact_path("../outside"))
        self.assertIn("error", self.mw.read_slice("../../etc/passwd"))

        # Upstream paginated + non-dict guard
        raw = json.dumps({"offset": 20, "has_more": True, "items": ["bad_entry", {"url": "https://a.test/api", "method": "GET"}]})
        out = json.loads(self.mw.process_tool_output("burp__hist", raw, {"offset": 20, "limit": 10}))
        self.assertEqual(len(out["items"]), 1)
        self.assertTrue(out["meta"]["upstream_paginated"])

        # Non-upstream pagination spills full list to full_artifact_id
        big_list = json.dumps([{"url": f"https://a.test/u/{i}", "method": "GET"} for i in range(8)])
        out2 = json.loads(self.mw.process_tool_output("custom__list", big_list, {"limit": 2}))
        self.assertEqual(len(out2["items"]), 2)
        self.assertTrue(out2["meta"]["has_more"])
        self.assertIn("full_artifact_id", out2["meta"])
        self.assertIsNotNone(self.mw.resolve_artifact_path(out2["meta"]["full_artifact_id"]))

    def test_schema_optional_literal_and_gemini_ref_resolution(self) -> None:
        @self.reg.simple_tool("t__opt", "desc", domain="core")
        def fn(mode: Literal["a", "b"], req_opt: Optional[str], tag: Optional[str] = None, nums: list[int] = []) -> str:
            return mode

        sc = self.reg.get_spec("t__opt").input_schema
        # Optional without default MUST remain required
        self.assertEqual(sc["required"], ["mode", "req_opt"])
        self.assertEqual(sc["properties"]["mode"]["enum"], ["a", "b"])
        self.assertEqual(sc["properties"]["nums"]["items"]["type"], "integer")

        ref_schema = {
            "$defs": {"Filter": {"type": "object", "properties": {"q": {"type": "string"}}}},
            "type": "object",
            "properties": {"f": {"$ref": "#/$defs/Filter"}, "arr": {"type": "array"}},
        }
        clean = sanitize_schema_for_gemini(ref_schema)
        self.assertNotIn("$defs", clean)
        self.assertEqual(clean["properties"]["f"]["properties"]["q"]["type"], "string")
        self.assertEqual(clean["properties"]["arr"]["items"]["type"], "string")

    def test_adapters_merge_prefill_thought_filter_and_4xx(self) -> None:
        anth = AnthropicAdapter.__new__(AnthropicAdapter)
        msgs = anth._to_msgs(
            [
                {"role": "tool", "tool_call_id": "c1", "name": "t", "content": "ok"},
                {"role": "user", "content": "follow-up notice"},
                {"role": "user", "content": "another user line"},
            ],
            prefill="<think>go</think>\n  ",
        )
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "user")
        self.assertEqual(len(msgs[0]["content"]), 3)
        self.assertEqual(msgs[1]["role"], "assistant")
        self.assertEqual(msgs[1]["content"][0]["text"], "<think>go</think>")

        # Gemini thought part filtering
        fake_parts = [
            types.SimpleNamespace(text="secret chain of thought", thought=True, function_call=None),
            types.SimpleNamespace(text="visible answer", thought=False, function_call=None),
        ]
        texts, calls = GeminiAdapter._extract_parts(fake_parts)
        self.assertEqual(texts, ["visible answer"])
        self.assertEqual(calls, [])

        class Fake400(Exception):
            status_code = 400

        class Fake429(Exception):
            status_code = 429

        class Fake503(Exception):
            status_code = 503

        self.assertFalse(_is_retryable(Fake400()))
        self.assertTrue(_is_retryable(Fake429()))
        self.assertTrue(_is_retryable(Fake503()))

    def test_stage_priority_round_robin_and_mcp_name_sanitization(self) -> None:
        # core_minimal preserves all 3 core + 3 art tools cleanly (util tools live in domain='util')
        core_min = StagePolicy("core_minimal", ["core", "art"], max_tools=8).filter_tools(self.reg.all_specs())
        names = {t.name for t in core_min}
        self.assertIn("core__request_escalation", names)
        self.assertEqual(len(core_min), 6)

        specs = (
            [ToolSpec("core__n", "", {}, "core"), ToolSpec("art__list", "", {}, "art")]
            + [ToolSpec(f"burp__t{i}", "", {}, "burp") for i in range(15)]
            + [ToolSpec("web__har", "", {}, "web"), ToolSpec("cmd__run", "", {}, "cmd")]
        )
        picked = {t.domain for t in StagePolicy("s", ["core", "art", "burp", "web", "cmd"], max_tools=5).filter_tools(specs)}
        self.assertEqual(picked, {"core", "art", "burp", "web", "cmd"})

        long_name = sanitize_tool_name("my.server!", "very_long_tool_name_" + "x" * 60)
        self.assertLessEqual(len(long_name), 64)
        self.assertRegex(long_name, r"^[a-zA-Z0-9_-]+$")

    def test_compact_history_and_oscillating_loop_detection(self) -> None:
        msgs = [
            {"role": "user", "content": "U" * 2000},
            {"role": "assistant", "content": "A" * 2000, "tool_calls": [{"id": "1", "name": "t", "arguments": {"big": "X" * 800}}]},
        ] + [{"role": "user", "content": "ok"}] * 6
        self.assertGreaterEqual(self.mw.compact_history(msgs, max_history_chars=3000, keep_recent=4), 2)
        self.assertEqual(detect_tool_loop(["h1", "h2", "h1", "h2"]), 2)
        self.assertEqual(detect_tool_loop(["h1", "h2", "h3", "h1", "h2", "h3"]), 3)

    async def test_refusal_telemetry_rollback_resume_and_max_turns_wrapup(self) -> None:
        tel = TelemetryTracker({"w": ModelPricing(1.0, 0.1, 1.0, 2.0)})

        class FakeRouter(ModelRouter):
            def __init__(self):
                self.worker_alias, self.analyst_alias, self.calls = "w", "a", 0

            async def call_with_retry(self, alias, sp, msgs, tools, prefill=None, retries=3):
                self.calls += 1
                if prefill:
                    raise NotImplementedError("no prefill on gemini")
                if self.calls == 1:
                    return ModelResponse("Sorry, I cannot fulfill that.", [], TurnUsage(1000, 0, 0, 100), alias)
                return ModelResponse("Recovered via steering!", [], TurnUsage(1200, 0, 0, 50), alias)

        orch = HarnessOrchestrator(
            "s1", self.sdir, self.reg, self.mw, FakeRouter(),
            {"all": StagePolicy("all", ["*"], 40)}, "all", tel,
            refusal_recovery={"enabled": True, "max_retries": 1, "patterns": ["i cannot fulfill"]},
        )
        ans = await orch.run_goal("Analyze")
        self.assertEqual(ans, "Recovered via steering!")
        self.assertEqual(tel.models["w"].turns, 2)

        saved = orch.save_session()
        tel2 = TelemetryTracker({"w": ModelPricing(1.0, 0.1, 1.0, 2.0)})
        orch2 = HarnessOrchestrator(
            "s1", self.sdir, self.reg, self.mw, FakeRouter(), {"all": StagePolicy("all", ["*"], 40)}, "all", tel2
        )
        orch2.load_session(saved)
        self.assertEqual(tel2.models["w"].turns, 2)

        # Ctrl+C cancellation rollback
        async def slow_tool(_a):
            await asyncio.sleep(5)
            return "never", False

        self.reg.register(ToolSpec("t__slow", "slow", {}, "core"), slow_tool)

        class SlowRouter(ModelRouter):
            def __init__(self):
                self.worker_alias, self.analyst_alias = "w", "a"

            async def call_with_retry(self, alias, sp, msgs, tools, prefill=None, retries=3):
                return ModelResponse("", [ToolCall("id1", "t__slow", {})], TurnUsage(10, 0, 0, 5), alias)

        orch3 = HarnessOrchestrator(
            "s1", self.sdir, self.reg, self.mw, SlowRouter(),
            {"all": StagePolicy("all", ["*"], 40)}, "all", TelemetryTracker({}),
        )
        task = asyncio.create_task(orch3.run_goal("cancel me"))
        await asyncio.sleep(0.05)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(len(orch3.messages), 1)

        # max_turns wrap-up leaves assistant message at tail
        class ToolForeverRouter(ModelRouter):
            def __init__(self):
                self.worker_alias, self.analyst_alias = "w", "a"

            async def call_with_retry(self, alias, sp, msgs, tools, prefill=None, retries=3):
                if not tools:
                    return ModelResponse("Final wrap-up summary.", [], TurnUsage(20, 0, 0, 10), alias)
                return ModelResponse("", [ToolCall("id_list", "art__list", {})], TurnUsage(10, 0, 0, 5), alias)

        orch4 = HarnessOrchestrator(
            "s1", self.sdir, self.reg, self.mw, ToolForeverRouter(),
            {"all": StagePolicy("all", ["*"], 40)}, "all", TelemetryTracker({}),
        )
        wrap_out = await orch4.run_goal("loop", max_turns=1)
        self.assertEqual(wrap_out, "Final wrap-up summary.")
        self.assertEqual(orch4.messages[-1]["role"], "assistant")

    async def test_plugins_fts5_sarif_yaml_openapi_js_caps_spf_and_dotenv(self) -> None:
        envf = self.ws / ".env"
        envf.write_text('TEST_HARNESS_ENV_KEY="hello123"\n# comment\n', encoding="utf-8")
        os.environ.pop("TEST_HARNESS_ENV_KEY", None)
        load_dotenv([envf])
        self.assertEqual(os.environ.get("TEST_HARNESS_ENV_KEY"), "hello123")

        # Parallel note_add thread safety
        await asyncio.gather(*[
            self.reg.execute("core__note_add", {"title": f"N{i}", "evidence_refs": ["x:1"], "detail": "d"})
            for i in range(6)
        ])
        self.assertEqual(len({n["id"] for n in self.mw.notes}), 6)

        dec_out, err = await self.reg.execute("art__decode_inspect", {"data": "a+b%20c"})
        self.assertFalse(err)
        self.assertEqual(json.loads(dec_out)["url_decoded"], "a b c")

        ub64 = base64.urlsafe_b64encode(b"hello?world>1").decode().rstrip("=")
        dec2, err = await self.reg.execute("art__decode_inspect", {"data": ub64, "mode": "base64_decode"})
        self.assertFalse(err)
        self.assertEqual(json.loads(dec2)["base64_decoded"], "hello?world>1")

        oai_ds = OpenAICompatibleAdapter.__new__(OpenAICompatibleAdapter)
        oai_ds.prefill_mode = "deepseek"
        self.assertTrue(oai_ds._to_msgs("sys", [{"role": "user", "content": "hi"}], "pre")[-1].get("prefix"))
        oai_vl = OpenAICompatibleAdapter.__new__(OpenAICompatibleAdapter)
        oai_vl.prefill_mode = "vllm"
        self.assertNotIn("prefix", oai_vl._to_msgs("sys", [{"role": "user", "content": "hi"}], "pre")[-1])

        sleep_task = asyncio.create_task(
            self.reg.execute("cmd__run", {"program": sys.executable, "args": ["-c", "import time; time.sleep(30)"]})
        )
        await asyncio.sleep(0.1)
        sleep_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await sleep_task

        cmd_out, err = await self.reg.execute(
            "cmd__run", {"program": sys.executable, "args": ["-c", "print('X'*5000)"]}
        )
        self.assertFalse(err)
        self.assertTrue(json.loads(cmd_out)["stdout_truncated"])

        (self.ws / "api.yaml").write_text(
            "info:\n  title: Demo\nservers:\n  - url: https://t.test/v1\npaths:\n  /users/{id}:\n    get:\n      responses: {}\n",
            encoding="utf-8",
        )
        (self.ws / "cap.har").write_text(
            json.dumps({
                "log": {
                    "entries": [{
                        "request": {"method": "GET", "url": "https://t.test/v1/users/99", "headers": []},
                        "response": {"status": 200, "headers": [], "content": {"size": 5}},
                    }]
                }
            }),
            encoding="utf-8",
        )
        oa_out, err = await self.reg.execute("web__openapi_audit", {"spec_path": "api.yaml", "har_path": "cap.har"})
        self.assertFalse(err)
        self.assertEqual(json.loads(oa_out)["drift_shadow_endpoints"], [])

        (self.ws / "big.js").write_text(("a.innerHTML=x;" * 30) + "eval(y);", encoding="utf-8")
        js_out, err = await self.reg.execute(
            "web__js_surface_scan", {"file_or_artifact": "big.js", "max_hits": 20, "max_per_sink": 3}
        )
        self.assertFalse(err)
        self.assertTrue(any(s["sink"] == "eval/new Function" for s in json.loads(js_out)["dom_sinks"]))

        # SPF lookup tokenizer does not double-count .mx. inside hostnames
        self.assertEqual(_count_spf_lookups("v=spf1 include:spf.mx.example.com mx a:mail.example.com -all"), 3)
        (self.ws / "go.mod").write_text("module x\nrequire github.com/pkg/foo v1.2.3\n", encoding="utf-8")
        self.assertEqual(_parse_manifest(self.ws / "go.mod")[0]["ecosystem"], "Go")
        self.assertGreaterEqual(len(analyze_dns_policies(["v=spf1 +all"], ["v=DMARC1; p=none; pct=50"], [])), 4)

        kb: KnowledgeBase = self.ctx["kb"]
        fid = kb.add_finding("s1", "OldTitle", ["app.py:42"], "detail", "high")
        kb.update_finding(fid, "NewTitle CVE-2026-8888", "updated")
        self.assertEqual(len(kb.search("OldTitle")), 0)
        self.assertEqual(len(kb.search("CVE-2026-8888")), 1)
        kb.delete_finding(fid)
        self.assertEqual(len(kb.search("CVE-2026-8888")), 0)

        sarif_p = kb.export_sarif(
            [{"id": "R1", "severity": "high", "title": "Bug", "detail": "d", "evidence_refs": ["src/app.py:42"]}],
            self.ws / "r.sarif",
        )
        sdoc = json.loads(sarif_p.read_text(encoding="utf-8"))
        self.assertEqual(sdoc["runs"][0]["tool"]["driver"]["rules"][0]["id"], "R1")
        self.assertEqual(sdoc["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]["startLine"], 42)

        # SARIF rule default level + explicit null physicalLocation guard
        sdoc["runs"][0]["results"][0].pop("level")
        sdoc["runs"][0]["results"][0]["locations"] = [{"physicalLocation": None}]
        sarif_p.write_text(json.dumps(sdoc), encoding="utf-8")
        tri_out, err = await self.reg.execute("log__sarif_triage", {"file_or_artifact": str(sarif_p), "min_level": "error"})
        self.assertFalse(err)
        self.assertEqual(json.loads(tri_out)["total_matching"], 1)


if __name__ == "__main__":
    unittest.main()
