"""Persistent API spend tracker with a hard budget cap."""

from __future__ import annotations

import json
from pathlib import Path


class BudgetExceeded(RuntimeError):
    """Raised before a call that would push spend over the cap."""


class CostTracker:
    def __init__(self, path: Path, budget_usd: float, price_per_million: dict):
        self.path = path
        self.budget_usd = budget_usd
        self.price_in = price_per_million["input"]
        self.price_out = price_per_million["output"]
        self._state = self._load()

    def _load(self) -> dict:
        if self.path.exists():
            return json.loads(self.path.read_text())
        return {"spent_usd": 0.0, "calls": 0, "input_tokens": 0, "output_tokens": 0}

    def _save(self) -> None:
        self.path.write_text(json.dumps(self._state, indent=2))

    @property
    def spent_usd(self) -> float:
        return self._state["spent_usd"]

    def cost_of(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens / 1_000_000) * self.price_in + (
            output_tokens / 1_000_000
        ) * self.price_out

    def check_before_call(
        self, estimated_input_tokens: int, estimated_output_tokens: int = 500
    ) -> None:
        projected = self.spent_usd + self.cost_of(
            estimated_input_tokens, estimated_output_tokens
        )
        if projected > self.budget_usd:
            raise BudgetExceeded(
                f"Next call projected ${projected:.4f} > ${self.budget_usd:.2f} cap "
                f"(spent ${self.spent_usd:.4f}, {self._state['calls']} calls)."
            )

    def record_actual(self, input_tokens: int, output_tokens: int) -> float:
        cost = self.cost_of(input_tokens, output_tokens)
        self._state["spent_usd"] += cost
        self._state["calls"] += 1
        self._state["input_tokens"] += input_tokens
        self._state["output_tokens"] += output_tokens
        self._save()
        return cost

    def summary(self) -> str:
        s = self._state
        return (
            f"${s['spent_usd']:.4f} spent, {s['calls']} calls, "
            f"{s['input_tokens']:,} in / {s['output_tokens']:,} out "
            f"(cap ${self.budget_usd:.2f})"
        )
