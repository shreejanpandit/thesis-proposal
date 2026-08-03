#!/usr/bin/env python3
"""Analyze regen-repeat wall: what can cached data still fix?"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from sentence_transformers import SentenceTransformer

from config import DATA_ALG, EMBED_MODEL, OUT_API_ALG, OUT_QWEN_ALG
from deviation import cosine_sim, is_skippable_step, pick_predicted_step_prefix, score_step
from eval import load_regens, score_one_case
from whowhen_io import agent_steps, ground_truth, load_case, prefix_text

ROOT = Path(__file__).parent
SIM_THRESH = 0.65


def gt_regen_stats(embedder, case_path: Path, out_dir: Path) -> dict | None:
    case = load_case(case_path)
    gt = ground_truth(case)
    sdir = out_dir / f"case_{case_path.stem}" / f"step{gt['step']}"
    if not (sdir / "real.txt").exists():
        return None
    real = (sdir / "real.txt").read_text().strip()
    regens = load_regens(sdir)
    if not regens or is_skippable_step(real):
        return None
    rv = embedder.encode(regens, normalize_embeddings=True)
    real_v = embedder.encode(real, normalize_embeddings=True)
    sims = [float(cosine_sim(real_v, r)) for r in rv]
    spread = score_step(
        embedder, real, regens, prefix_text(case["history"], gt["step"]), "spread"
    )
    mx = score_step(
        embedder, real, regens, prefix_text(case["history"], gt["step"]), "max_regen"
    )
    return {
        "mean_sim": statistics.mean(sims),
        "min_sim": min(sims),
        "max_sim": max(sims),
        "spread_dev": spread["deviation"],
        "max_regen_dev": mx["deviation"],
        "any_regen_divergent": min(sims) < SIM_THRESH,
    }


def score_with_method(embedder, method: str, picker="prefix_z_lo") -> int:
    from run_scoring_sweep import pick_cosine_tiebreak

    pickers = {
        "prefix_z_lo": lambda rows: pick_predicted_step_prefix(
            [{"step": r["step"], "agent": r["agent"], "deviation": r["dev"]} for r in rows],
            z_threshold=0.75,
        )[0],
        "cosine_tiebreak_5": lambda rows: pick_cosine_tiebreak(
            [
                {
                    "step": r["step"],
                    "agent": r["agent"],
                    "spread_dev": r.get("spread", r["dev"]),
                    "cosine_dev": r.get("cosine", r["dev"]),
                }
                for r in rows
            ]
        ),
    }
    pick = pickers.get(picker, pickers["prefix_z_lo"])
    hits = 0
    for cp in sorted(DATA_ALG.glob("*.json"), key=lambda p: int(p.stem)):
        case = load_case(cp)
        gt = ground_truth(case)
        rows = []
        for row in agent_steps(case["history"]):
            s = row["step"]
            sd = OUT_QWEN_ALG / f"case_{cp.stem}" / f"step{s}"
            if not (sd / "real.txt").exists():
                continue
            real = (sd / "real.txt").read_text().strip()
            regens = load_regens(sd)
            if not regens or is_skippable_step(real):
                continue
            pfx = prefix_text(case["history"], s)
            dev = score_step(embedder, real, regens, pfx, method=method)["deviation"]
            rows.append({"step": s, "agent": row["agent"], "dev": dev})
        if rows:
            pred = pick(rows)
            if pred["step"] == gt["step"]:
                hits += 1
    return hits


def main() -> None:
    embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    cases = sorted(DATA_ALG.glob("*.json"), key=lambda p: int(p.stem))
    repeat_cases: list[dict] = []
    api_helps: list[int] = []
    max_regen_helps_rank: list[int] = []

    for cp in cases:
        cid = int(cp.stem)
        sp = score_one_case(cp, OUT_QWEN_ALG / f"case_{cp.stem}", embedder, "spread", "prefix_z_lo")
        if sp["step_match"]:
            continue
        qw = gt_regen_stats(embedder, cp, OUT_QWEN_ALG)
        if not qw or qw["mean_sim"] < SIM_THRESH:
            continue
        ap = gt_regen_stats(embedder, cp, OUT_API_ALG)
        rec = {
            "case": cid,
            "gt_step": ground_truth(load_case(cp))["step"],
            "gt_rank": sp["gt_rank"],
            "top3": sp["top3_hit"],
            **qw,
        }
        if ap:
            rec["api_mean_sim"] = ap["mean_sim"]
            rec["api_min_sim"] = ap["min_sim"]
            rec["sim_drop_api"] = qw["mean_sim"] - ap["mean_sim"]
            if ap["mean_sim"] < SIM_THRESH and qw["mean_sim"] >= SIM_THRESH:
                api_helps.append(cid)
        repeat_cases.append(rec)

    # max_regen full eval
    for method in ("spread", "cosine", "max_regen"):
        h = score_with_method(embedder, method)
        print(f"  {method:12s} + prefix_z_lo: {h}/126")

    # pooled regen at GT for repeat cases
    pool_lower_sim = 0
    for rec in repeat_cases:
        cid = rec["case"]
        cp = DATA_ALG / f"{cid}.json"
        case = load_case(cp)
        gt = ground_truth(case)
        s = gt["step"]
        sq = OUT_QWEN_ALG / f"case_{cid}" / f"step{s}"
        sa = OUT_API_ALG / f"case_{cid}" / f"step{s}"
        real = (sq / "real.txt").read_text().strip()
        pool = load_regens(sq) + load_regens(sa)
        if pool:
            rv = embedder.encode(pool, normalize_embeddings=True)
            real_v = embedder.encode(real, normalize_embeddings=True)
            ms = statistics.mean(float(cosine_sim(real_v, r)) for r in rv)
            if ms < SIM_THRESH:
                pool_lower_sim += 1

    print(f"\n=== Regen-repeat pool (wrong + qwen mean_sim>={SIM_THRESH}) ===")
    print(f"  cases: {len(repeat_cases)}")
    print(f"  GT in top-3 (spread rank): {sum(1 for r in repeat_cases if r['top3'])}")
    print(f"  any single regen sim<{SIM_THRESH} at GT: {sum(1 for r in repeat_cases if r['any_regen_divergent'])}")
    print(f"  API mean_sim drops below {SIM_THRESH}: {len(api_helps)} cases {api_helps[:15]}...")
    print(f"  pooled qwen+api mean_sim<{SIM_THRESH} at GT: {pool_lower_sim}/{len(repeat_cases)}")
    print(f"  max_regen_dev > spread_dev at GT: {sum(1 for r in repeat_cases if r['max_regen_dev']>r['spread_dev']*1.05)}")

    # cases where max_regen might change rank
    print("\n  Sample repeat cases (GT rank, mean_sim, min_sim, api_mean):")
    for r in sorted(repeat_cases, key=lambda x: x["gt_rank"] or 99)[:12]:
        print(
            f"    case {r['case']:3d} rank={r['gt_rank']} mean={r['mean_sim']:.2f} "
            f"min={r['min_sim']:.2f} api={r.get('api_mean_sim', 0):.2f}"
        )

    out = {
        "repeat_pool_n": len(repeat_cases),
        "api_breaks_repeat_n": len(api_helps),
        "pool_breaks_repeat_n": pool_lower_sim,
        "any_divergent_regen_n": sum(1 for r in repeat_cases if r["any_regen_divergent"]),
        "repeat_cases": repeat_cases,
    }
    (ROOT / "regen_repeat_analysis.json").write_text(json.dumps(out, indent=2))
    print(f"\nWrote regen_repeat_analysis.json")


if __name__ == "__main__":
    main()
