"""Loads multi-step workflows from harness.json -> playbooks."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PlaybookStep:
    stage: str
    prompt: str
    escalate: bool = False


def load_playbooks(cfg: dict[str, Any]) -> dict[str, list[PlaybookStep]]:
    return {
        name: [
            PlaybookStep(str(s.get("stage", "all")), str(s["prompt"]), bool(s.get("escalate", False)))
            for s in steps
            if isinstance(s, dict) and s.get("prompt")
        ]
        for name, steps in (cfg.get("playbooks") or {}).items()
        if isinstance(steps, list)
    }
