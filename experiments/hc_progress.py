#!/usr/bin/env python3
"""Print HC regen progress (safe to run anytime)."""

from pathlib import Path

import json
from config import DATA_HC, K, OUT_HC
from whowhen_io import agent_steps


def main():
    total_steps = 0
    done_regens = 0
    cases_started = 0
    cases_complete = 0

    for case_path in sorted(DATA_HC.glob("*.json"), key=lambda p: int(p.stem)):
        case = json.loads(case_path.read_text())
        steps = agent_steps(case["history"])
        n = len(steps)
        total_steps += n
        cid = case_path.stem
        case_dir = OUT_HC / f"case_{cid}"
        if not case_dir.is_dir():
            continue
        cases_started += 1
        case_done = True
        for row in steps:
            sdir = case_dir / f"step{row['step']}"
            for i in range(1, K + 1):
                p = sdir / f"regen_{i}.txt"
                if p.is_file() and p.stat().st_size > 0:
                    done_regens += 1
                else:
                    case_done = False
        if case_done and n > 0:
            cases_complete += 1

    need = total_steps * K
    pct = 100.0 * done_regens / need if need else 0
    print(f"HC regen progress")
    print(f"  cases complete: {cases_complete}/58")
    print(f"  cases started:  {cases_started}/58")
    print(f"  regen files:    {done_regens}/{need} ({pct:.1f}%)")
    print(f"  output dir:     {OUT_HC}")


if __name__ == "__main__":
    main()
