#!/usr/bin/env python3
"""Print thesis metrics table from cached regens (no Ollama)."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from config import ABLATION_METHOD, DATA_DIR, EMBED_MODEL, MAIN_METHOD, OUT_DIR
from eval import baseline_no_regen, score_one_case, summarize

REPORT_PATH = Path(__file__).parent / "proposal_metrics_report.json"


def spearman(rows: list[dict], gt_step: int) -> float:
    xs = [r["deviation"] for r in rows]
    ys = [1.0 if r["step"] == gt_step else 0.0 for r in rows]
    if len(set(ys)) < 2:
        return 0.0
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    rx = [0.0] * len(xs)
    for rank, i in enumerate(order, 1):
        rx[i] = float(rank)
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    ry = [0.0] * len(ys)
    for rank, i in enumerate(order, 1):
        ry[i] = float(rank)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(len(xs)))
    den = math.sqrt(sum((rx[i] - mx) ** 2 for i in range(len(xs)))) * math.sqrt(
        sum((ry[i] - my) ** 2 for i in range(len(ys)))
    )
    return num / den if den else 0.0


def collect_rows(case_path, out_dir, embedder, method):
    from deviation import is_skippable_step, score_step
    from whowhen_io import agent_steps, load_case, prefix_text

    case = load_case(case_path)
    history = case["history"]
    rows = []
    for row in agent_steps(history):
        step_dir = out_dir / f"step{row['step']}"
        if not (step_dir / "real.txt").exists():
            continue
        real = (step_dir / "real.txt").read_text().strip()
        regens = [p.read_text().strip() for p in sorted(step_dir.glob("regen_*.txt"))]
        if not regens or is_skippable_step(real):
            continue
        rows.append(
            {
                "step": row["step"],
                **score_step(embedder, real, regens, prefix_text(history, row["step"]), method=method),
            }
        )
    return rows


def main():
    from sentence_transformers import SentenceTransformer

    cases = sorted(DATA_DIR.glob("*.json"), key=lambda p: int(p.stem))
    embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    baseline = baseline_no_regen(embedder, cases)

    configs = [
        ("baseline (no regen)", None),
        (f"cosine", ABLATION_METHOD),
        (f"spread", MAIN_METHOD),
    ]

    print("=" * 70)
    print(f"WHO&WHEN METRICS — {len(cases)} algorithm-generated logs")
    print("=" * 70)
    print(f"{'Method':<22} {'Step@1':>8} {'Step@3':>8} {'Agent@1':>8} {'±1':>8} {'±2':>8}")
    print("-" * 70)

    report = {"baseline": baseline, "methods": {}}
    print(
        f"{'baseline (no regen)':<22} {baseline['step_top1']:>7.1%} "
        f"{baseline['step_top3']:>7.1%} {baseline.get('agent_top1', 0):>7.1%} {'—':>8} {'—':>8}"
    )

    for label, method in configs[1:]:
        results = []
        rhos = []
        for case_path in cases:
            out_dir = OUT_DIR / f"case_{case_path.stem}"
            results.append(score_one_case(case_path, out_dir, embedder, method))
            from whowhen_io import ground_truth, load_case

            gt = ground_truth(load_case(case_path))
            rows = collect_rows(case_path, out_dir, embedder, method)
            if len(rows) >= 2:
                rhos.append(spearman(rows, gt["step"]))
        s = summarize(results)
        report["methods"][label] = {**s, "mean_spearman": statistics.mean(rhos) if rhos else 0.0}
        print(
            f"{label:<22} {s['step_top1']:>7.1%} {s['step_top3']:>7.1%} {s['agent_top1']:>7.1%} "
            f"{s['step_tol1']:>7.1%} {s['step_tol2']:>7.1%}"
        )

    REPORT_PATH.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {REPORT_PATH}")


if __name__ == "__main__":
    main()
