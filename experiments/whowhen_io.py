"""Load and parse Who&When failure logs."""

from __future__ import annotations

import json
from pathlib import Path

from deviation import extract_code_blocks, is_tool_step


def load_case(path: Path) -> dict:
    return json.loads(path.read_text())


def agent_steps(history: list) -> list[dict]:
    rows = []
    for idx, entry in enumerate(history):
        name = entry.get("name", "")
        if is_tool_step(name):
            continue
        rows.append(
            {
                "step": idx,
                "agent": name,
                "content": entry.get("content", ""),
                "has_code": bool(extract_code_blocks(entry.get("content", ""))),
                "chars": len(entry.get("content", "")),
            }
        )
    return rows


def prefix_text(history: list, step_idx: int) -> str:
    return "\n\n".join(e.get("content", "") for e in history[:step_idx])


def ground_truth(case: dict) -> dict:
    return {
        "agent": case["mistake_agent"],
        "step": int(case["mistake_step"]),
        "reason": case.get("mistake_reason", ""),
    }
