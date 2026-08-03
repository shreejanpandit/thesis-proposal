#!/usr/bin/env python3
"""LEGACY: early 24-case ablation. Use run_proposal_metrics.py instead.

NLI configs (B/D) removed — NLI did not beat cosine on the pilot.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from deviation import is_skippable_step, pick_predicted_step, score_step
from regen import K, ensure_regens
from whowhen_io import agent_steps, ground_truth, load_case, prefix_text

DATA_DIR = Path(__file__).parent / "data" / "whowhen_alg"
OUT_ROOT = Path(__file__).parent / "ablation_outputs"
REPORT_PATH = Path(__file__).parent / "ablation_report.json"

CONFIGS = [
    {"id": "A_cosine", "method": "cosine", "skip_terminate": False},
    {"id": "C_cosine_skip", "method": "cosine", "skip_terminate": True},
    {"id": "E_spread", "method": "spread", "skip_terminate": False},
]


def load_regens(step_dir: Path) -> list[str]:
    paths = sorted(step_dir.glob("regen_*.txt"))
    return [p.read_text().strip() for p in paths]


def eval_case(
    case_path: Path,
    out_dir: Path,
    embedder,
    cross_encoder,
    cfg: dict,
) -> dict:
    case = load_case(case_path)
    gt = ground_truth(case)
    history = case["history"]
    rows = []

    for row in agent_steps(history):
        step_idx = row["step"]
        step_dir = out_dir / f"step{step_idx}"
        real = (step_dir / "real.txt").read_text().strip()
        regens = load_regens(step_dir)
        if not regens:
            continue

        skipped = cfg["skip_terminate"] and is_skippable_step(real)
        if skipped:
            continue

        scores = score_step(
            embedder,
            real,
            regens,
            prefix_text(history, step_idx),
            method=cfg["method"],
        )
        rows.append({"step": step_idx, "agent": row["agent"], **scores})

    if not rows:
        return {
            "file": case_path.name,
            "gt_step": gt["step"],
            "gt_agent": gt["agent"],
            "scored_steps": 0,
            "step_match": False,
            "gt_rank": None,
            "top3_hit": False,
        }

    pred, _ = pick_predicted_step(rows, min_steps_for_z=4)
    ranked = sorted(rows, key=lambda r: r["deviation"], reverse=True)
    gt_rank = next((i for i, r in enumerate(ranked, 1) if r["step"] == gt["step"]), None)

    return {
        "file": case_path.name,
        "gt_step": gt["step"],
        "gt_agent": gt["agent"],
        "scored_steps": len(rows),
        "pred_step": pred["step"],
        "pred_agent": pred["agent"],
        "step_match": pred["step"] == gt["step"],
        "agent_match": pred["agent"] == gt["agent"],
        "gt_rank": gt_rank,
        "top3_hit": gt_rank is not None and gt_rank <= 3,
    }


def summarize(results: list[dict]) -> dict:
    n = len(results)
    ranks = [r["gt_rank"] for r in results if r["gt_rank"] is not None]
    return {
        "n": n,
        "step_top1": sum(1 for r in results if r["step_match"]) / n,
        "step_top3": sum(1 for r in results if r["top3_hit"]) / n,
        "agent_top1": sum(1 for r in results if r.get("agent_match")) / n,
        "mean_gt_rank": statistics.mean(ranks) if ranks else None,
        "median_gt_rank": statistics.median(ranks) if ranks else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-existing", action="store_true", help="Reuse cached regens")
    parser.add_argument("--scores-only", action="store_true", help="Skip Ollama regen")
    parser.add_argument("--max-cases", type=int, default=0, help="Limit cases (0=all)")
    args = parser.parse_args()

    from sentence_transformers import CrossEncoder, SentenceTransformer

    print("Loading models...", flush=True)
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    cross_encoder = CrossEncoder("cross-encoder/nli-deberta-v3-large")

    case_paths = sorted(DATA_DIR.glob("*.json"), key=lambda p: int(p.stem))
    if args.max_cases:
        case_paths = case_paths[: args.max_cases]

    if not args.scores_only:
        print(f"Regenerating {len(case_paths)} cases (k={K}, conditioned)...", flush=True)
        for case_path in case_paths:
            out_dir = OUT_ROOT / f"case_{case_path.stem}"
            print(f"\n=== Case {case_path.stem} ===", flush=True)
            ensure_regens(case_path, out_dir, args.skip_existing, conditioned=True, k=K)

    report = {"k": K, "conditioned_regen": True, "configs": {}}

    for cfg in CONFIGS:
        print(f"\nScoring config {cfg['id']}...", flush=True)
        results = []
        for case_path in case_paths:
            out_dir = OUT_ROOT / f"case_{case_path.stem}"
            if not out_dir.exists():
                print(f"  skip {case_path.stem}: no outputs", flush=True)
                continue
            results.append(eval_case(case_path, out_dir, embedder, cross_encoder, cfg))
        summary = summarize(results)
        report["configs"][cfg["id"]] = {**cfg, **summary, "per_case": results}
        print(
            f"  {cfg['id']}: top-1={summary['step_top1']:.1%} "
            f"top-3={summary['step_top3']:.1%} "
            f"mean_rank={summary['mean_gt_rank']:.2f}"
            if summary["mean_gt_rank"]
            else f"  {cfg['id']}: no results"
        )

    REPORT_PATH.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {REPORT_PATH}")

    print("\n" + "=" * 60)
    print("ABLATION SUMMARY (24 alg-generated logs)")
    print("=" * 60)
    print(f"{'Config':<20} {'Top-1':>8} {'Top-3':>8} {'Mean rank':>10}")
    print("-" * 50)
    for cid, s in report["configs"].items():
        mr = f"{s['mean_gt_rank']:.2f}" if s.get("mean_gt_rank") else "n/a"
        print(f"{cid:<20} {s['step_top1']:>7.1%} {s['step_top3']:>7.1%} {mr:>10}")


if __name__ == "__main__":
    main()
