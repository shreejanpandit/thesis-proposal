"""Load and parse Who&When failure logs."""

from __future__ import annotations

import json
import re
from pathlib import Path

from deviation import extract_code_blocks, is_tool_step, split_segments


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


def history_steps(history: list) -> list[dict]:
    """Every turn in the log (agents + Computer_terminal) — for API regen only."""
    rows = []
    for idx, entry in enumerate(history):
        name = entry.get("name", "")
        rows.append(
            {
                "step": idx,
                "agent": name,
                "content": entry.get("content", ""),
                "is_terminal": is_tool_step(name),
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


def classify_mistake(reason: str) -> str:
    r = reason.lower()
    rules = [
        ("fabricated_data", ["fake", "sample", "simulate", "assumed", "fabricat", "hallucin", "placeholder", "invent"]),
        ("wrong_plan", ["plan", "irrelevant", "wrong direction", "not aligned", "unrelated", "deviat"]),
        ("factual_error", ["factual", "incorrect", "inaccurate", "wrong", "error in"]),
        ("tool_code_bug", ["code", "import", "algorithm", "bug", "failed to handle", "edge case"]),
        ("skipped_search", ["search", "web", "internal knowledge", "instead of"]),
        ("verification_failure", ["verify", "without verifying", "did not verify", "assumed"]),
    ]
    for label, keys in rules:
        if any(k in r for k in keys):
            return label
    return "other"
