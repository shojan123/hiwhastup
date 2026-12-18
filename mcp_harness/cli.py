"""CORE 6B/6: Hardened CLI with .env loading, config validation, resilient REPL, Ctrl+C rollback & finally save."""
from __future__ import annotations
import argparse
import asyncio
import inspect
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from .adapters import ModelRouter
from .mcp_client import MultiMCPClient
from .middleware import ContextMiddleware
from .orchestrator import HarnessOrchestrator
from .playbooks import load_playbooks
from .policy import ModelPricing, StagePolicy, TelemetryTracker
from .registry import ToolRegistry


def load_dotenv(paths: list[Path]) -> list[str]:
    """Loads KEY=VALUE pairs from .env without overriding already-set OS environment variables."""
    loaded = []
    for p in paths:
        if not p.is_file():
            continue
        for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                v = v[1:-1]
            if k and k not in os.environ:
                os.environ[k] = v
                loaded.append(k)
    return loaded


async def run_cli() -> None:
    ap = argparse.ArgumentParser(description="Model-Aware Multi-Server MCP Harness")
    ap.add_argument("-c", "--config", default="harness.json")
    ap.add_argument("--stage", default=None)
    ap.add_argument("--worker", default=None)
    ap.add_argument("--analyst", default=None)
    ap.add_argument("--goal", default=None)
    ap.add_argument("--playbook", default=None)
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--max-cost", type=float, default=None)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    load_dotenv([Path.cwd() / ".env", cfg_path.parent / ".env"])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    playbooks = load_playbooks(cfg)
    raw_sp = cfg.get("system_prompt")
    sys_prompt = "\n".join(raw_sp) if isinstance(raw_sp, list) else (raw_sp if isinstance(raw_sp, str) else None)

    models_cfg = cfg.get("models") or {}
    worker_alias = args.worker or cfg.get("default_worker")
    analyst_alias = args.analyst or cfg.get("default_analyst")
    if worker_alias not in models_cfg:
        raise SystemExit(f"Unknown worker model '{worker_alias}'. Available: {list(models_cfg)}")
    if analyst_alias not in models_cfg:
        raise SystemExit(f"Unknown analyst model '{analyst_alias}'. Available: {list(models_cfg)}")

    stages = {
        n: StagePolicy(n, sc.get("allow_domains", ["core", "art"]), int(sc.get("max_tools", 8)))
        for n, sc in (cfg.get("stages") or {}).items()
    }
    active_stage = args.stage or next(iter(stages), "all")
    if stages and active_stage not in stages:
        raise SystemExit(f"Unknown stage '{active_stage}'. Available: {list(stages)}")

    if args.resume:
        resume_path = Path(args.resume).resolve()
        session_dir, session_id = resume_path.parent, resume_path.parent.name
    else:
        resume_path, session_id = None, datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = Path(".harness_sessions") / session_id
        session_dir.mkdir(parents=True, exist_ok=True)

    pricing = {
        a: ModelPricing(
            m.get("price_in", 0),
            m.get("price_cached", 0),
            m.get("price_cache_write", m.get("price_in", 0)),
            m.get("price_out", 0),
        )
        for a, m in models_cfg.items()
    }
    telemetry = TelemetryTracker(pricing)
    registry = ToolRegistry(disabled_tools=cfg.get("disabled_tools", []))
    mw = ContextMiddleware(session_dir, max_inline_chars=cfg.get("max_inline_chars", 2500))
    mw.register_core_tools(registry)
    router = ModelRouter(models_cfg, worker_alias, analyst_alias)

    plugin_ctx: dict[str, Any] = {
        "middleware": mw,
        "workspace_root": Path.cwd().resolve(),
        "session_id": session_id,
        "plugin_settings": cfg.get("plugin_settings", {}),
        "commands": {},
        "cleanup_hooks": [],
    }
    loaded_plugins = registry.load_plugins(cfg.get("plugins", []), plugin_ctx)

    if not sys.stdin.isatty():
        piped = sys.stdin.read()
        if piped.strip():
            ref = mw.store_artifact("stdin", piped)
            base = args.goal or "Inspect the piped stdin artifact and summarize key findings."
            args.goal = (
                f"{base}\n\n[Piped stdin stored as `{ref['artifact_id']}` "
                f"({ref['byte_length']} bytes). Inspect via art__regex_search or art__read_slice.]"
            )

    mcp = MultiMCPClient(registry)
    orch: HarnessOrchestrator | None = None
    try:
        connected = await mcp.connect_from_config(cfg.get("mcp_servers", {}))
        print(
            f"Session: {session_id} | Stage: {active_stage} | "
            f"Worker: {router.worker_alias} | Analyst: {router.analyst_alias}"
        )
        print(
            f"MCP: {connected or ['none']} | Plugins: {loaded_plugins or ['none']} | "
            f"Tools: {len(registry.all_specs())}"
        )
        orch = HarnessOrchestrator(
            session_id,
            session_dir,
            registry,
            mw,
            router,
            stages,
            active_stage,
            telemetry,
            cfg.get("auto_escalate_after_errors", 2),
            cfg.get("repeat_loop_limit", 2),
            cfg.get("max_history_chars", 90000),
            args.max_cost,
            sys_prompt,
            cfg.get("refusal_recovery"),
        )
        if resume_path and resume_path.exists():
            orch.load_session(resume_path)
            print(
                f"Resumed {resume_path} ({len(orch.messages)} messages, "
                f"{len(mw.manifest)} artifacts, ${telemetry.total_cost_usd():.5f} prior cost)"
            )

        async def _run_pb(name: str) -> None:
            assert orch is not None
            steps = playbooks.get(name)
            if not steps:
                print(f"Available playbooks: {list(playbooks)}")
                return
            for i, st in enumerate(steps, 1):
                if st.stage in stages:
                    orch.active_stage = st.stage
                orch.force_analyst_next = st.escalate
                print(f"\n[playbook:{name} {i}/{len(steps)} | stage={orch.active_stage}]")
                print(await orch.run_goal(st.prompt, max_turns=args.max_turns))

        if args.playbook:
            await _run_pb(args.playbook)
            print("\n" + telemetry.summary_text())
            return
        if args.goal:
            print("\n" + await orch.run_goal(args.goal, max_turns=args.max_turns) + "\n")
            print(telemetry.summary_text())
            return

        pcmds = plugin_ctx["commands"]
        print("Type /help for all commands.")
        while True:
            try:
                line = (await asyncio.to_thread(input, "\nharness> ")).strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                continue
            if line == "/quit":
                break
            parts = line.split(maxsplit=1)
            head, arg_str = parts[0], (parts[1].strip() if len(parts) > 1 else "")
            try:
                if head == "/help":
                    print(
                        "Core: /tools /domains /stage <name> /model <alias> /analyst <alias> /escalate "
                        "/playbook <name> /budget <$> /context /artifacts /notes /export <md> /stats /save /quit"
                    )
                    for cn, (_, desc) in sorted(pcmds.items()):
                        print(f"  {cn:15s} - {desc}")
                    continue
                if head == "/tools":
                    for t in orch.active_tools():
                        print(f"  [{t.domain:5s}|{'PAR' if t.parallel_safe else 'SEQ'}] {t.name} - {t.description[:70]}")
                    continue
                if head == "/domains":
                    print(f"Domains: {registry.list_domains()} | Extra: {sorted(mw.enabled_extra_domains)}")
                    continue
                if head == "/stage":
                    if arg_str in stages:
                        orch.active_stage = arg_str
                        print(f"Stage -> {arg_str} ({len(orch.active_tools())} tools)")
                    else:
                        print(f"Usage: /stage <name>. Available: {list(stages)}")
                    continue
                if head == "/model":
                    if arg_str in models_cfg:
                        router.worker_alias = arg_str
                        print(f"Worker -> {arg_str}")
                    else:
                        print(f"Usage: /model <alias>. Available: {list(models_cfg)}")
                    continue
                if head == "/analyst":
                    if arg_str in models_cfg:
                        router.analyst_alias = arg_str
                        print(f"Analyst -> {arg_str}")
                    else:
                        print(f"Usage: /analyst <alias>. Available: {list(models_cfg)}")
                    continue
                if head == "/escalate":
                    orch.force_analyst_next = True
                    print(f"Next turn -> {router.analyst_alias}")
                    continue
                if head == "/playbook":
                    if arg_str:
                        await _run_pb(arg_str)
                    else:
                        print(f"Usage: /playbook <name>. Available: {list(playbooks)}")
                    continue
                if head == "/export":
                    target = Path(arg_str or f"report_{session_id}.md")
                    print(f"Exported: {orch.export_markdown_report(target)}")
                    continue
                if head == "/budget":
                    val = float(arg_str)
                    if val < 0:
                        raise ValueError("Budget must be non-negative")
                    orch.max_cost_usd = val
                    print(f"Budget -> ${orch.max_cost_usd:.4f}")
                    continue
                if head == "/context":
                    print(orch.context_report())
                    continue
                if head == "/artifacts":
                    print(json.dumps(list(mw.manifest.values()), indent=2))
                    continue
                if head == "/notes":
                    print(json.dumps(mw.notes, indent=2))
                    continue
                if head == "/stats":
                    print(telemetry.summary_text())
                    continue
                if head == "/save":
                    print(f"Saved: {orch.save_session()}")
                    continue
                if head in pcmds:
                    fn, _ = pcmds[head]
                    res = fn(arg_str, orch)
                    if inspect.isawaitable(res):
                        await res
                    continue
                if head.startswith("/"):
                    print(f"Unknown command '{head}'. Type /help.")
                    continue
            except Exception as exc:
                print(f"[cmd-error] {type(exc).__name__}: {exc}")
                continue

            task = asyncio.create_task(orch.run_goal(line, max_turns=args.max_turns))
            try:
                print("\n" + await task)
            except (KeyboardInterrupt, asyncio.CancelledError):
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                print("\n[cancelled] Active turn rolled back & child processes terminated. MCP servers still alive.")
            except Exception as exc:
                print(f"\n[run-error] {type(exc).__name__}: {exc}")
        print("\n" + telemetry.summary_text())
    finally:
        if orch is not None:
            try:
                print(f"Saved: {orch.save_session()}")
            except Exception as exc:
                print(f"[save-warn] {exc}")
        for h in plugin_ctx.get("cleanup_hooks", []):
            try:
                h()
            except Exception:
                pass
        await mcp.close()


def main() -> None:
    asyncio.run(run_cli())
