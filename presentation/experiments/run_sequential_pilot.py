"""Re-score cached qwen regens with proposal-aligned pick rules (no new LLM calls).

Compares:
  current      — pick_predicted_step() (earliest z>=1 if >=4 steps, else max deviation)
  earliest_z   — earliest z>=1 whenever std>0 (no min-step gate); else earliest in top-dev tier
  prefix_z     — walk steps in log order; flag first step outlier vs *prior* steps only
  prefix_z_lo  — same with z threshold 0.75

Usage:
    python run_sequential_pilot.py
    python run_sequential_pilot.py --json sequential_pilot_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Callable

from config import DATA_ALG, EMBED_MODEL, MAIN_METHOD, OUT_QWEN_ALG
from deviation import is_skippable_step, pick_predicted_step, score_step
from eval import load_regens
from whowhen_io import agent_steps, ground_truth, load_case, prefix_text

Picker = Callable[[list[dict]], tuple[dict, str]]


def _attach_z(rows: list[dict]) -> float:
    deviations = [r["deviation"] for r in rows]
    mean_d = sum(deviations) / len(deviations)
    var = sum((d - mean_d) ** 2 for d in deviations) / len(deviations)
    std_d = math.sqrt(var) if var > 0 else 0.0
    for r in rows:
        r["z"] = (r["deviation"] - mean_d) / std_d if std_d > 0 else 0.0
    return std_d


def pick_current(rows: list[dict]) -> tuple[dict, str]:
    return pick_predicted_step(rows)


def pick_earliest_z(
    rows: list[dict], z_threshold: float = 1.0, tier_frac: float = 0.95
) -> tuple[dict, str]:
    """Global z; always earliest flagged. Fallback: earliest among near-max deviation."""
    rows = [dict(r) for r in rows]
    std_d = _attach_z(rows)
    if std_d > 0:
        flagged = [r for r in rows if r["z"] >= z_threshold]
        if flagged:
            pred = min(flagged, key=lambda x: x["step"])
            return pred, f"earliest z>={z_threshold}"
    max_d = max(r["deviation"] for r in rows)
    tier = [r for r in rows if r["deviation"] >= max_d * tier_frac - 1e-9]
    pred = min(tier, key=lambda x: x["step"])
    return pred, f"earliest in top-{int(tier_frac * 100)}% dev tier (no z>={z_threshold})"


def pick_prefix_z(
    rows: list[dict],
    z_threshold: float = 1.0,
    min_prior: int = 2,
) -> tuple[dict, str]:
    """Proposal-style sequential: first step that spikes vs earlier steps only."""
    ordered = sorted(rows, key=lambda r: r["step"])
    for i in range(min_prior, len(ordered)):
        prior = ordered[:i]
        target = ordered[i]
        deviations = [r["deviation"] for r in prior]
        mean_d = statistics.mean(deviations)
        std_d = statistics.pstdev(deviations)
        if std_d == 0:
            continue
        z_i = (target["deviation"] - mean_d) / std_d
        if z_i >= z_threshold:
            return target, f"prefix z>={z_threshold} (vs {len(prior)} prior steps)"
    return pick_earliest_z(rows, z_threshold=z_threshold)


PICKERS: dict[str, Picker] = {
    "current": pick_current,
    "earliest_z": pick_earliest_z,
    "prefix_z": pick_prefix_z,
    "prefix_z_lo": lambda rows: pick_prefix_z(rows, z_threshold=0.75),
}


def _build_rows(case_path: Path, out_dir: Path, embedder) -> list[dict]:
    case = load_case(case_path)
    history = case["history"]
    rows = []
    for row in agent_steps(history):
        step_idx = row["step"]
        step_dir = out_dir / f"step{step_idx}"
        if not (step_dir / "real.txt").exists():
            continue
        real = (step_dir / "real.txt").read_text().strip()
        regens = load_regens(step_dir)
        if not regens or is_skippable_step(real):
            continue
        scores = score_step(
            embedder, real, regens, prefix_text(history, step_idx), method=MAIN_METHOD
        )
        rows.append({"step": step_idx, "agent": row["agent"], **scores})
    return rows


def _result_from_pick(
    case_path: Path, gt_step: int, rows: list[dict], pred: dict, rule: str
) -> dict:
    ranked = sorted(rows, key=lambda r: r["deviation"], reverse=True)
    gt_rank = next((i for i, r in enumerate(ranked, 1) if r["step"] == gt_step), None)
    return {
        "file": case_path.name,
        "gt_step": gt_step,
        "scored_steps": len(rows),
        "pred_step": pred["step"],
        "step_match": pred["step"] == gt_step,
        "top3_hit": gt_rank is not None and gt_rank <= 3,
        "rule": rule,
    }


def score_case(case_path: Path, out_dir: Path, embedder, picker: Picker) -> dict:
    case = load_case(case_path)
    gt = ground_truth(case)
    rows = _build_rows(case_path, out_dir, embedder)
    if not rows:
        return {
            "file": case_path.name,
            "gt_step": gt["step"],
            "scored_steps": 0,
            "step_match": False,
            "top3_hit": False,
            "rule": "",
        }
    pred, rule = picker(rows)
    return _result_from_pick(case_path, gt["step"], rows, pred, rule)


def run(embedder) -> dict:
    cases = sorted(DATA_ALG.glob("*.json"), key=lambda p: int(p.stem))
    per_rule: dict[str, list[dict]] = {name: [] for name in PICKERS}
    flips: dict[str, dict[str, list[str]]] = {
        name: {"win": [], "lose": []} for name in PICKERS if name != "current"
    }

    for i, cp in enumerate(cases, 1):
        out_dir = OUT_QWEN_ALG / f"case_{cp.stem}"
        case = load_case(cp)
        gt_step = ground_truth(case)["step"]
        rows = _build_rows(cp, out_dir, embedder)
        if not rows:
            empty = {
                "file": cp.name,
                "gt_step": gt_step,
                "scored_steps": 0,
                "step_match": False,
                "top3_hit": False,
                "rule": "",
            }
            for name in PICKERS:
                per_rule[name].append(empty)
            continue

        baseline_pred, baseline_rule = pick_current([dict(r) for r in rows])
        baseline = _result_from_pick(cp, gt_step, rows, baseline_pred, baseline_rule)
        per_rule["current"].append(baseline)
        base_ok = baseline["step_match"]

        for name, picker in PICKERS.items():
            if name == "current":
                continue
            pred, rule = picker([dict(r) for r in rows])
            res = _result_from_pick(cp, gt_step, rows, pred, rule)
            per_rule[name].append(res)
            ok = res["step_match"]
            if ok and not base_ok:
                flips[name]["win"].append(cp.stem)
            elif base_ok and not ok:
                flips[name]["lose"].append(cp.stem)

        if i % 10 == 0:
            print(f"  scored {i}/{len(cases)} cases...", flush=True)

    summary = {}
    for name, results in per_rule.items():
        hits = sum(1 for r in results if r["step_match"])
        top3 = sum(1 for r in results if r["top3_hit"])
        summary[name] = {
            "step_top1": hits / len(results),
            "step_top1_hits": hits,
            "step_top3": top3 / len(results),
            "flips_vs_current": flips.get(name),
        }
    return {
        "n": len(cases),
        "method": MAIN_METHOD,
        "embedder": EMBED_MODEL,
        "summary": summary,
        "per_case": per_rule,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequential / earliest picker pilot (cached regens)")
    parser.add_argument("--json", type=Path, help="Write full report JSON")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    report = run(embedder)

    print(f"=== Sequential picker pilot ({report['n']} alg, {MAIN_METHOD}, cached qwen regens) ===\n")
    base_hits = report["summary"]["current"]["step_top1_hits"]
    for name in PICKERS:
        s = report["summary"][name]
        hits = s["step_top1_hits"]
        delta = hits - base_hits
        print(
            f"  {name:12s}  step@1 {hits}/{report['n']} = {s['step_top1']:.1%}  "
            f"step@3 {s['step_top3']:.1%}  (delta {delta:+d})"
        )
        if name != "current" and s["flips_vs_current"]:
            w = s["flips_vs_current"]["win"]
            l = s["flips_vs_current"]["lose"]
            print(f"               flips vs current: +{len(w)} / -{len(l)}")
            if w:
                print(f"               wins:  {', '.join(w[:12])}{'...' if len(w) > 12 else ''}")
            if l:
                print(f"               loses: {', '.join(l[:12])}{'...' if len(l) > 12 else ''}")

    if args.json:
        slim = {**report, "per_case": {k: v for k, v in report["per_case"].items()}}
        args.json.write_text(json.dumps(slim, indent=2))
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()
