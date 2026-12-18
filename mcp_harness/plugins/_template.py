"""Copy this file to add ANY new capability in ~15 lines, then add its name to harness.json -> plugins."""
from __future__ import annotations
from typing import Any
from ..registry import ToolRegistry


def register(registry: ToolRegistry, context: dict[str, Any]) -> None:
    @registry.simple_tool(
        "custom__word_count", "Count lines, words & chars in text.", domain="custom", source="plugin:custom"
    )
    def word_count(text: str, ignore_empty: bool = False) -> dict[str, int]:
        lines = [l for l in text.splitlines() if l.strip()] if ignore_empty else text.splitlines()
        return {"lines": len(lines), "words": len(text.split()), "chars": len(text)}

    context.setdefault("commands", {})["/hello"] = (
        lambda arg, _o: print(f"Hello! {arg}"),
        "Example custom command",
    )
