"""Deep bottleneck diagnosis: regen model vs embedder vs scorer vs k=3."""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from sentence_transformers import SentenceTransformer

from config import DATA_DIR, EMBED_MODEL, OUT_DIR
from deviation import (
    cosine_sim,
    is_skippable_step,
    pick_predicted_step,
    score_step,
    spread_normalized_deviation,
)
from eval import load_regens, score_one_case
from whowhen_io import agent_steps, classify_mistake, ground_truth, load_case, prefix_text


def baseline_one_case(embedder, case_path: Path) -> bool:
    from deviation import cosine_sim as cs

    case = load_case(case_path)
    gt = ground_truth(case)
    rows_data = [
        r for r in agent_steps(case["history"]) if not is_skippable_step(r["content"])
    ]
    if len(rows_data) < 2:
        return False
    vecs = embedder.encode([r["content"] for r in rows_data], normalize_embeddings=True)
    rows = []
    for row, vec in zip(rows_data, vecs):
        others = [v for r2, v in zip(rows_data, vecs) if r2["step"] != row["step"]]
        mean_sim = statistics.mean(float(cs(vec, o)) for o in others)
        rows.append({"step": row["step"], "deviation": 1.0 - mean_sim})
    pred = max(rows, key=lambda r: r["deviation"])
    return pred["step"] == gt["step"]


def main() -> None:
    embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    cases = sorted(DATA_DIR.glob("*.json"), key=lambda p: int(p.stem))
    rows: list[dict] = []

    for cp in cases:
        n = int(cp.stem)
        case = load_case(cp)
        gt = ground_truth(case)
        od = OUT_DIR / f"case_{n}"
        sp = score_one_case(cp, od, embedder, "spread")
        co = score_one_case(cp, od, embedder, "cosine")

        rec = {
            "case": n,
            "mistake_type": classify_mistake(gt["reason"]),
            "gt_step": gt["step"],
            "scored_steps": sp["scored_steps"],
            "spread_hit": sp["step_match"],
            "cosine_hit": co["step_match"],
            "baseline_hit": baseline_one_case(embedder, cp),
            "pred_spread": sp.get("pred_step"),
            "pred_cosine": co.get("pred_step"),
            "gt_rank_spread": sp["gt_rank"],
            "gt_rank_cosine": co["gt_rank"],
            "spread_top3": sp["top3_hit"],
            "cosine_top3": co["top3_hit"],
        }

        history = case["history"]
        step_stats = []
        for row in agent_steps(history):
            s = row["step"]
            sdir = od / f"step{s}"
            if not (sdir / "real.txt").exists():
                continue
            real = (sdir / "real.txt").read_text().strip()
            regens = load_regens(sdir)
            if not regens or is_skippable_step(real):
                continue
            scored = score_step(
                embedder, real, regens, prefix_text(history, s), method="spread"
            )
            regen_vecs = embedder.encode(regens, normalize_embeddings=True)
            real_vec = embedder.encode(real, normalize_embeddings=True)
            whole_sims = [float(cosine_sim(real_vec, rv)) for rv in regen_vecs]
            regen_pair_sims = [
                float(cosine_sim(regen_vecs[i], regen_vecs[j]))
                for i in range(len(regen_vecs))
                for j in range(i + 1, len(regen_vecs))
            ]
            step_stats.append(
                {
                    "step": s,
                    "spread_dev": scored["deviation"],
                    "scorer": scored.get("scorer", ""),
                    "whole_sim": statistics.mean(whole_sims),
                    "regen_agree": statistics.mean(regen_pair_sims) if regen_pair_sims else 1.0,
                    "is_gt": s == gt["step"],
                }
            )

        if step_stats:
            ranked = sorted(step_stats, key=lambda x: -x["spread_dev"])
            gt_stat = next((x for x in step_stats if x["is_gt"]), None)
            if gt_stat:
                max_dev = ranked[0]["spread_dev"]
                rec["gt_whole_sim"] = gt_stat["whole_sim"]
                rec["gt_regen_agree"] = gt_stat["regen_agree"]
                rec["gt_spread_dev"] = gt_stat["spread_dev"]
                rec["gt_dev_frac_max"] = gt_stat["spread_dev"] / max_dev if max_dev else 0
                rec["gt_rank_by_dev"] = next(
                    i for i, x in enumerate(ranked, 1) if x["is_gt"]
                )
                rec["spread_fallback_at_gt"] = gt_stat["scorer"] == "spread_fallback_cosine"
            else:
                rec["gt_unscored"] = True  # e.g. GT on Computer_terminal

        rows.append(rec)

    N = len(rows)
    spread_hits = [r for r in rows if r["spread_hit"]]
    cosine_hits = [r for r in rows if r["cosine_hit"]]
    base_hits = [r for r in rows if r["baseline_hit"]]
    wrong = [r for r in rows if not r["spread_hit"]]

  # --- print report ---
    lines = []
    def p(s=""):
        lines.append(s)
        print(s)

    p("=" * 72)
    p("BOTTLENECK DIAGNOSIS — 126 Who&When alg (qwen2.5:14b k=3, MiniLM, spread)")
    p("=" * 72)

    p("\n## A. Which component lifts step@1?")
    p(f"  Baseline (no regen):     {len(base_hits)}/{N} = {len(base_hits)/N:.1%}")
    p(f"  Cosine (regen ablation): {len(cosine_hits)}/{N} = {len(cosine_hits)/N:.1%}")
    p(f"  Spread (main method):    {len(spread_hits)}/{N} = {len(spread_hits)/N:.1%}")
    p(f"  Lift regen+cosine vs baseline: +{len(cosine_hits)-len(base_hits)} cases")
    p(f"  Lift spread vs cosine:         +{len(spread_hits)-len(cosine_hits)} cases")
    p(f"  Lift spread vs baseline:       +{len(spread_hits)-len(base_hits)} cases")

    spread_only = sorted(
        r["case"] for r in rows if r["spread_hit"] and not r["cosine_hit"]
    )
    cosine_only = sorted(
        r["case"] for r in rows if r["cosine_hit"] and not r["spread_hit"]
    )
    p(f"\n  Spread-only wins vs cosine: {len(spread_only)} {spread_only}")
    p(f"  Cosine-only wins vs spread: {len(cosine_only)} {cosine_only}")

    base_only = sorted(
        r["case"] for r in rows if r["baseline_hit"] and not r["spread_hit"]
    )
    spread_only_vs_base = sorted(
        r["case"] for r in rows if r["spread_hit"] and not r["baseline_hit"]
    )
    p(f"  Spread beats baseline only: {len(spread_only_vs_base)} cases")
    p(f"  Baseline beats spread only: {len(base_only)} cases")

    p("\n## B. Regeneration model — does qwen repeat the mistake at GT?")
    hits_sim = [r["gt_whole_sim"] for r in spread_hits if r.get("gt_whole_sim")]
    fails_sim = [r["gt_whole_sim"] for r in wrong if r.get("gt_whole_sim")]
    p(f"  cosine(real, regen) at GT step:")
    p(f"    HITS  mean={statistics.mean(hits_sim):.3f} n={len(hits_sim)}")
    p(f"    FAILS mean={statistics.mean(fails_sim):.3f} n={len(fails_sim)}")
    p(f"    Delta (fails higher): +{statistics.mean(fails_sim)-statistics.mean(hits_sim):.3f}")

    for thresh in (0.55, 0.65, 0.75, 0.85):
        hi_fail = sum(1 for s in fails_sim if s >= thresh)
        hi_hit = sum(1 for s in hits_sim if s >= thresh)
        p(f"    sim>={thresh}: fails {hi_fail}/{len(fails_sim)} hits {hi_hit}/{len(hits_sim)}")

    # Would perfect regen help? Cases where GT has LOW sim but we still fail
    low_sim_fail = [
        r["case"]
        for r in wrong
        if r.get("gt_whole_sim") and r["gt_whole_sim"] < 0.55
    ]
    p(f"\n  Fail despite low regen-GT sim (<0.55): {len(low_sim_fail)} cases")
    p(f"    -> scorer/picker/embedding issue, not regen repetition")
    high_sim_fail = [
        r["case"]
        for r in wrong
        if r.get("gt_whole_sim") and r["gt_whole_sim"] >= 0.65
    ]
    p(f"  Fail with high regen-GT sim (>=0.65): {len(high_sim_fail)} cases")
    p(f"    -> regen model likely repeating mistake")

    p("\n## C. Comparison technique (spread vs cosine)")
    same = sum(1 for r in rows if r["pred_spread"] == r["pred_cosine"])
    p(f"  Same predicted step: {same}/{N} ({same/N:.0%})")
    spread_top3 = sum(1 for r in rows if r["spread_top3"])
    cosine_top3 = sum(1 for r in rows if r["cosine_top3"])
    p(f"  top-3: spread {spread_top3} vs cosine {cosine_top3}")

    fallback_gt = sum(1 for r in rows if r.get("spread_fallback_at_gt"))
    p(f"  Spread fell back to cosine at GT step: {fallback_gt}/{N}")

    # GT rank when spread wrong but cosine right
    cos_saves = [r for r in rows if r["cosine_hit"] and not r["spread_hit"]]
    sp_saves = [r for r in rows if r["spread_hit"] and not r["cosine_hit"]]
    p(f"  Cosine rescues spread: {len(cos_saves)} | Spread rescues cosine: {len(sp_saves)}")

    p("\n## D. When spread wrong — is GT step actually anomalous?")
    fracs = [r["gt_dev_frac_max"] for r in wrong if r.get("gt_dev_frac_max")]
    ranks = [r["gt_rank_by_dev"] for r in wrong if r.get("gt_rank_by_dev")]
    p(f"  GT rank by raw spread dev (wrong cases): {dict(Counter(ranks))}")
    p(f"  GT dev / max dev: mean={statistics.mean(fracs):.2f} median={statistics.median(fracs):.2f}")
    gt_is_max = sum(1 for r in wrong if r.get("gt_dev_frac_max") and r["gt_dev_frac_max"] >= 0.99)
    p(f"  GT has ~max deviation but picker wrong: {gt_is_max} (z-score early-stop?)")

    # z-score picker analysis
    z_wrong = 0
    for cp in cases:
        n = int(cp.stem)
        r = next(x for x in rows if x["case"] == n)
        if r["spread_hit"]:
            continue
        case = load_case(cp)
        gt = ground_truth(case)
        od = OUT_DIR / f"case_{n}"
        scored_rows = []
        for row in agent_steps(case["history"]):
            s = row["step"]
            sdir = od / f"step{s}"
            if not (sdir / "real.txt").exists():
                continue
            real = (sdir / "real.txt").read_text().strip()
            regens = load_regens(sdir)
            if not regens or is_skippable_step(real):
                continue
            scored = score_step(
                embedder, real, regens, prefix_text(case["history"], s), method="spread"
            )
            scored_rows.append({"step": s, "agent": row["agent"], **scored})
        if len(scored_rows) < 2:
            continue
        pred_z, _ = pick_predicted_step(scored_rows)
        pred_max = max(scored_rows, key=lambda x: (x["deviation"], -x["step"]))
        if pred_z["step"] != pred_max["step"] and pred_max["step"] == gt["step"]:
            z_wrong += 1
    p(f"  Wrong cases where z-picker skips GT (max was GT): {z_wrong}")

    p("\n## E. Mistake type breakdown (spread)")
    by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        by_type[r["mistake_type"]][1] += 1
        if r["spread_hit"]:
            by_type[r["mistake_type"]][0] += 1
    for t, (h, tot) in sorted(by_type.items(), key=lambda x: -x[1][1]):
        p(f"  {t:22} {h:3}/{tot} = {h/tot:.0%}")

    p("\n## F. k=3 diversity at GT step")
    agree_fails = [r["gt_regen_agree"] for r in wrong if r.get("gt_regen_agree")]
    agree_hits = [r["gt_regen_agree"] for r in spread_hits if r.get("gt_regen_agree")]
    p(f"  Pairwise regen sim at GT:")
    p(f"    HITS  mean={statistics.mean(agree_hits):.3f}")
    p(f"    FAILS mean={statistics.mean(agree_fails):.3f}")
    collapsed = sum(1 for a in agree_fails if a >= 0.99)
    p(f"  Near-identical regens (>=0.99) on fails: {collapsed}/{len(agree_fails)}")
    p("  Note: cannot test k>3 without new regen runs.")

    p("\n## G. Embedding model stress test (GT step only)")
    p("  If GT regen sim is HIGH, better embedder cannot fix (regens match surface).")
    p("  If GT regen sim is LOW but fail, embedder/scorer may be wrong.")
    emb_limited = [
        r
        for r in wrong
        if r.get("gt_whole_sim")
        and r["gt_whole_sim"] < 0.55
        and r.get("gt_rank_by_dev")
        and r["gt_rank_by_dev"] > 1
    ]
    p(f"  Low sim but GT not rank-1 by spread: {len(emb_limited)} cases")

    p("\n## H. VERDICT — share of wrong cases attributable")
    n_wrong = len(wrong)
    regen_dom = sum(
        1
        for r in wrong
        if r.get("gt_whole_sim") and r["gt_whole_sim"] >= 0.65
    )
    gt_not_anomalous = sum(
        1
        for r in wrong
        if r.get("gt_rank_by_dev") and r["gt_rank_by_dev"] > 3
    )
    method_ok_regen_bad = sum(
        1
        for r in wrong
        if r.get("gt_whole_sim")
        and r["gt_whole_sim"] >= 0.65
        and r.get("gt_rank_by_dev")
        and r["gt_rank_by_dev"] <= 3
    )
    p(f"  Wrong cases n={n_wrong}")
    p(f"  ~regen repeats mistake (sim>=0.65):     {regen_dom} ({regen_dom/n_wrong:.0%})")
    p(f"  ~GT not in top-3 by deviation:           {gt_not_anomalous} ({gt_not_anomalous/n_wrong:.0%})")
    p(f"  ~regen bad BUT GT still top-3 dev:       {method_ok_regen_bad} (picker/other steps)")

    out = {
        "n": N,
        "hits": {"baseline": len(base_hits), "cosine": len(cosine_hits), "spread": len(spread_hits)},
        "hits_gt_regen_sim": {"hits_mean": statistics.mean(hits_sim), "fails_mean": statistics.mean(fails_sim)},
        "mistake_types": {t: {"hits": h, "total": tot} for t, (h, tot) in by_type.items()},
        "attribution": {
            "regen_repeat_sim_ge_065": regen_dom,
            "gt_rank_gt_3": gt_not_anomalous,
            "n_wrong": n_wrong,
        },
        "cases": rows,
    }
    Path("diagnosis_126.json").write_text(json.dumps(out, indent=2))
    p("\nSaved diagnosis_126.json")


if __name__ == "__main__":
    main()
