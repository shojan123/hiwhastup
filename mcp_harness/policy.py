"""CORE 2/6: Fair round-robin StagePolicy (core > art > round-robin) and resumable TelemetryTracker."""
from __future__ import annotations
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any
from .registry import ToolSpec, TurnUsage


@dataclass
class StagePolicy:
    name: str
    allow_domains: list[str] = field(default_factory=lambda: ["core", "art"])
    max_tools: int = 8

    def filter_tools(
        self, specs: list[ToolSpec], extra_domains: set[str] | None = None
    ) -> list[ToolSpec]:
        extra = extra_domains or set()
        base = [sp for sp in specs if ("*" in self.allow_domains or sp.domain in self.allow_domains)]
        added = [sp for sp in specs if sp.domain in extra and sp not in base]
        if self.max_tools > 0 and len(base) > self.max_tools:
            core_pri = [sp for sp in base if sp.domain == "core"]
            art_pri = [sp for sp in base if sp.domain == "art"]
            by_dom: dict[str, list[ToolSpec]] = defaultdict(list)
            for sp in base:
                if sp.domain not in ("core", "art"):
                    by_dom[sp.domain].append(sp)
            dom_order = [d for d in self.allow_domains if d in by_dom] + [
                d for d in sorted(by_dom) if d not in self.allow_domains
            ]
            selected = (core_pri + art_pri)[: self.max_tools]
            idx = 0
            while len(selected) < self.max_tools and by_dom:
                progressed = False
                for d in dom_order:
                    bucket = by_dom.get(d)
                    if bucket and idx < len(bucket):
                        selected.append(bucket[idx])
                        progressed = True
                        if len(selected) >= self.max_tools:
                            break
                if not progressed:
                    break
                idx += 1
            base = selected
        return base + added


@dataclass
class ModelPricing:
    price_in: float = 0.0
    price_cached: float = 0.0
    price_cache_write: float = 0.0
    price_out: float = 0.0


@dataclass
class ModelStats:
    turns: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class ToolStats:
    calls: int = 0
    errors: int = 0
    total_ms: float = 0.0


class TelemetryTracker:
    def __init__(self, pricing_map: dict[str, ModelPricing]) -> None:
        self.pricing = pricing_map
        self.models: dict[str, ModelStats] = {}
        self.tools: dict[str, ToolStats] = {}

    def total_cost_usd(self) -> float:
        return sum(st.cost_usd for st in self.models.values())

    def record_model_turn(self, alias: str, usage: TurnUsage) -> float:
        st = self.models.setdefault(alias, ModelStats())
        st.turns += 1
        st.input_tokens += usage.input_tokens
        st.cached_tokens += usage.cached_tokens
        st.cache_write_tokens += usage.cache_write_tokens
        st.output_tokens += usage.output_tokens
        r = self.pricing.get(alias, ModelPricing())
        uncached = max(0, usage.input_tokens - usage.cached_tokens - usage.cache_write_tokens)
        cost = (
            (uncached / 1e6) * r.price_in
            + (usage.cached_tokens / 1e6) * r.price_cached
            + (usage.cache_write_tokens / 1e6) * (r.price_cache_write or r.price_in)
            + (usage.output_tokens / 1e6) * r.price_out
        )
        st.cost_usd += cost
        return cost

    def record_tool_call(self, name: str, elapsed_ms: float, is_error: bool = False) -> None:
        st = self.tools.setdefault(name, ToolStats())
        st.calls += 1
        st.total_ms += elapsed_ms
        if is_error:
            st.errors += 1

    def summary_text(self) -> str:
        lines = ["=== Session Telemetry ==="]
        for alias, st in self.models.items():
            hit = (st.cached_tokens / st.input_tokens * 100.0) if st.input_tokens else 0.0
            lines.append(
                f"  {alias:15s} | turns={st.turns:2d} | in={st.input_tokens:7d} "
                f"(hit {hit:4.1f}%, wr={st.cache_write_tokens:5d}) | out={st.output_tokens:6d} | ${st.cost_usd:.5f}"
            )
        lines.append(f"  TOTAL ESTIMATED COST: ${self.total_cost_usd():.5f}")
        if self.tools:
            lines.append("--- Tools ---")
            for name, ts in sorted(self.tools.items(), key=lambda kv: -kv[1].calls):
                lines.append(
                    f"  {name:30s} | calls={ts.calls:2d} | err={ts.errors:2d} | "
                    f"avg={ts.total_ms / max(ts.calls, 1):6.1f}ms"
                )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "models": {k: asdict(v) for k, v in self.models.items()},
            "tools": {k: asdict(v) for k, v in self.tools.items()},
        }

    def load_dict(self, data: dict[str, Any] | None) -> None:
        if not isinstance(data, dict):
            return
        self.models = {}
        for k, v in (data.get("models") or {}).items():
            if isinstance(v, dict):
                self.models[k] = ModelStats(
                    turns=int(v.get("turns", 0)),
                    input_tokens=int(v.get("input_tokens", 0)),
                    cached_tokens=int(v.get("cached_tokens", 0)),
                    cache_write_tokens=int(v.get("cache_write_tokens", 0)),
                    output_tokens=int(v.get("output_tokens", 0)),
                    cost_usd=float(v.get("cost_usd", 0.0)),
                )
        self.tools = {}
        for k, v in (data.get("tools") or {}).items():
            if isinstance(v, dict):
                self.tools[k] = ToolStats(
                    calls=int(v.get("calls", 0)),
                    errors=int(v.get("errors", 0)),
                    total_ms=float(v.get("total_ms", 0.0)),
                )
