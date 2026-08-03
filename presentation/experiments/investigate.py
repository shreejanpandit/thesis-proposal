#!/usr/bin/env python3
"""Investigate when regen+embedding can work on Who&When (no Ollama required)."""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from deviation import cosine_sim, extract_code_blocks, is_tool_step, split_segments
from whowhen_io import agent_steps, classify_mistake, ground_truth, load_case, prefix_text

DATA_DIR = Path(__file__).parent / "data" / "whowhen_alg"
OUT_PATH = Path(__file__).parent / "investigation_report.json"


def rank_of_gt(rows: list[dict], gt_step: int, key: str = "deviation") -> int:
    ordered = sorted(rows, key=lambda r: r[key], reverse=True)
    for i, r in enumerate(ordered, start=1):
        if r["step"] == gt_step:
            return i
    return len(rows) + 1


def centroid_outlier_scores(embedder, history: list) -> list[dict]:
    """Baseline: is GT step unusual vs other agent steps in same log? (no regen)"""
    rows = []
    scored = [(i, e) for i, e in enumerate(history) if not is_tool_step(e.get("name", ""))]
    if len(scored) < 2:
        return rows
    texts = [e["content"] for _, e in scored]
    vecs = embedder.encode(texts, normalize_embeddings=True)
    for (idx, entry), vec in zip(scored, vecs):
        others = [v for (j, _), v in zip(scored, vecs) if j != idx]
        sims = [float(cosine_sim(vec, ov)) for ov in others]
        rows.append(
            {
                "step": idx,
                "agent": entry["name"],
                "deviation": 1.0 - statistics.mean(sims),
            }
        )
    return rows


def gt_step_properties(case: dict) -> dict:
    history = case["history"]
    gt = ground_truth(case)
    step_idx = gt["step"]
    entry = history[step_idx]
    content = entry.get("content", "")
    prefix = prefix_text(history, step_idx)
    segs = split_segments(content)
    prefix_segs = split_segments(prefix) if prefix else []
    return {
        "gt_step": step_idx,
        "gt_agent": gt["agent"],
        "mistake_type": classify_mistake(gt["reason"]),
        "reason": gt["reason"],
        "has_code": bool(extract_code_blocks(content)),
        "chars": len(content),
        "num_segments": len(segs),
        "is_step_zero": step_idx == 0,
        "prefix_chars": len(prefix),
    }


def spearman(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    n = len(xs)

    def ranks(vals):
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        for rank, i in enumerate(order, start=1):
            r[i] = float(rank)
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    den_x = math.sqrt(sum((rx[i] - mx) ** 2 for i in range(n)))
    den_y = math.sqrt(sum((ry[i] - my) ** 2 for i in range(n)))
    if den_x == 0 or den_y == 0:
        return 0.0
    return num / (den_x * den_y)


def main():
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    cases = sorted(DATA_DIR.glob("*.json"), key=lambda p: int(p.stem))

    per_case = []
    type_ranks: dict[str, list[int]] = defaultdict(list)
    centroid_top1 = centroid_top3 = 0
    step0_mistakes = 0

    for path in cases:
        case = load_case(path)
        gt = ground_truth(case)
        props = gt_step_properties(case)
        if props["is_step_zero"]:
            step0_mistakes += 1

        centroid_rows = centroid_outlier_scores(embedder, case["history"])
        c_rank = rank_of_gt(centroid_rows, gt["step"]) if centroid_rows else None
        if c_rank == 1:
            centroid_top1 += 1
        if c_rank is not None and c_rank <= 3:
            centroid_top3 += 1

        type_ranks[props["mistake_type"]].append(c_rank or 999)

        per_case.append(
            {
                "file": path.name,
                "question_id": case.get("question_ID", ""),
                **props,
                "centroid_rank": c_rank,
                "num_agent_steps": len(agent_steps(case["history"])),
            }
        )

    n = len(cases)
    type_summary = {
        t: {
            "count": len(ranks),
            "median_centroid_rank": statistics.median(ranks),
            "top1": sum(1 for r in ranks if r == 1),
            "top3": sum(1 for r in ranks if r <= 3),
        }
        for t, ranks in sorted(type_ranks.items())
    }

    report = {
        "n_cases": n,
        "step0_mistake_rate": step0_mistakes / n,
        "centroid_baseline_no_regen": {
            "top1_accuracy": centroid_top1 / n,
            "top3_accuracy": centroid_top3 / n,
            "note": "Ranks GT step by embedding distance to other steps in same log. No regeneration.",
        },
        "mistake_type_summary": type_summary,
        "per_case": per_case,
        "interpretation": {
            "what_regen_should_measure": (
                "P(real_step | prefix) vs P(regen_step | prefix). "
                "High deviation means the logged step is a low-probability continuation "
                "under the regenerator model — not 'different words' alone."
            ),
            "why_embedding_fails": [
                "Logical/factual errors can use identical wording to correct steps",
                "Who&When step 0 is often manager template, not agent action",
                "Regenerator model (e.g. qwen) != original log model (GPT-4 agents) = distribution shift",
                "Short regens vs long real steps dilute whole-text cosine",
                "Many decisive errors are plan-level (step 0) — regens also start plans",
            ],
            "when_method_might_work": [
                "fabricated_data: real invents data/code regens would not",
                "skipped_search: real uses internal knowledge, regens ask to search",
                "format_divergence: real step structurally unlike counterfactuals",
            ],
            "when_method_likely_fails": [
                "wrong_plan at step 0",
                "tool_code_bug where code looks syntactically fine",
                "factual_error with confident wrong answer (same tone as correct)",
                "late-step agreement on wrong intermediate result",
            ],
        },
    }

    OUT_PATH.write_text(json.dumps(report, indent=2))

    print("=" * 72)
    print(f"WHO&WHEN INVESTIGATION — {n} algorithm-generated logs")
    print("=" * 72)
    print(f"GT at step 0: {step0_mistakes}/{n} ({100*step0_mistakes/n:.0f}%)")
    print(f"Centroid outlier (NO regen) top-1: {centroid_top1}/{n} ({100*centroid_top1/n:.0f}%)")
    print(f"Centroid outlier (NO regen) top-3: {centroid_top3}/{n} ({100*centroid_top3/n:.0f}%)")
    print()
    print("By mistake type (centroid rank — lower is better):")
    for t, s in type_summary.items():
        print(
            f"  {t:22} n={s['count']:2}  "
            f"median_rank={s['median_centroid_rank']:.1f}  "
            f"top1={s['top1']}/{s['count']}  top3={s['top3']}/{s['count']}"
        )
    print()
    print(f"Full report: {OUT_PATH}")


if __name__ == "__main__":
    main()
