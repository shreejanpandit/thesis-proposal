"""Score cached regenerations and compute accuracy metrics."""

from __future__ import annotations

import statistics
from pathlib import Path

from config import MAIN_PICKER, OUT_DIR
from deviation import is_skippable_step, resolve_picker, score_step
from whowhen_io import agent_steps, ground_truth, load_case, prefix_text


def load_regens(step_dir: Path) -> list[str]:
    return [p.read_text().strip() for p in sorted(step_dir.glob("regen_*.txt"))]


def score_one_case(
    case_path: Path, out_dir: Path, embedder, method: str, picker_name: str = MAIN_PICKER
) -> dict:
    """Return per-case result: did we predict the right step and agent?"""
    case = load_case(case_path)
    gt = ground_truth(case)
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
        pfx = prefix_text(history, step_idx)
        scores = score_step(embedder, real, regens, pfx, method=method)
        entry = {"step": step_idx, "agent": row["agent"], **scores}
        if picker_name == "cosine_tiebreak_5":
            entry["cosine_dev"] = score_step(
                embedder, real, regens, pfx, method="cosine"
            )["deviation"]
        rows.append(entry)

    empty = {
        "file": case_path.name,
        "gt_step": gt["step"],
        "gt_agent": gt["agent"],
        "scored_steps": 0,
        "step_match": False,
        "agent_match": False,
        "gt_rank": None,
        "top3_hit": False,
        "tol1_hit": False,
        "tol2_hit": False,
    }
    if not rows:
        return empty

    picker = resolve_picker(picker_name)
    pred, _ = picker([dict(r) for r in rows])
    ranked = sorted(rows, key=lambda r: r["deviation"], reverse=True)
    gt_rank = next((i for i, r in enumerate(ranked, 1) if r["step"] == gt["step"]), None)
    return {
        **empty,
        "scored_steps": len(rows),
        "pred_step": pred["step"],
        "pred_agent": pred["agent"],
        "step_match": pred["step"] == gt["step"],
        "agent_match": pred["agent"] == gt["agent"],
        "gt_rank": gt_rank,
        "top3_hit": gt_rank is not None and gt_rank <= 3,
        "tol1_hit": abs(pred["step"] - gt["step"]) <= 1,
        "tol2_hit": abs(pred["step"] - gt["step"]) <= 2,
    }


def summarize(results: list[dict]) -> dict:
    n = len(results)
    ranks = [r["gt_rank"] for r in results if r["gt_rank"] is not None]
    return {
        "n": n,
        "step_top1": sum(1 for r in results if r["step_match"]) / n,
        "step_top3": sum(1 for r in results if r["top3_hit"]) / n,
        "agent_top1": sum(1 for r in results if r["agent_match"]) / n,
        "step_tol1": sum(1 for r in results if r.get("tol1_hit")) / n,
        "step_tol2": sum(1 for r in results if r.get("tol2_hit")) / n,
        "mean_gt_rank": statistics.mean(ranks) if ranks else None,
    }


def baseline_no_regen(embedder, case_paths: list[Path]) -> dict:
    """Compare each agent step to other agent steps in the same log (no regen)."""
    from deviation import cosine_sim

    hits = top3 = agent_hits = 0
    for case_path in case_paths:
        case = load_case(case_path)
        gt = ground_truth(case)
        rows_data = [
            r for r in agent_steps(case["history"]) if not is_skippable_step(r["content"])
        ]
        if len(rows_data) < 2:
            continue
        vecs = embedder.encode([r["content"] for r in rows_data], normalize_embeddings=True)
        rows = []
        for row, vec in zip(rows_data, vecs):
            others = [v for r2, v in zip(rows_data, vecs) if r2["step"] != row["step"]]
            mean_sim = statistics.mean(float(cosine_sim(vec, o)) for o in others)
            rows.append({"step": row["step"], "agent": row["agent"], "deviation": 1.0 - mean_sim})
        pred = max(rows, key=lambda r: r["deviation"])
        ranked = sorted(rows, key=lambda r: r["deviation"], reverse=True)
        gt_rank = next((i for i, r in enumerate(ranked, 1) if r["step"] == gt["step"]), 99)
        hits += pred["step"] == gt["step"]
        top3 += gt_rank <= 3
        agent_hits += pred["agent"] == gt["agent"]
    n = len(case_paths)
    return {"n": n, "step_top1": hits / n, "step_top3": top3 / n, "agent_top1": agent_hits / n}
