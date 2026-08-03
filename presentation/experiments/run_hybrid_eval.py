#!/usr/bin/env python3
"""Full-126 hybrid eval: stage-1 prefix_z_lo + stage-2 top-3 judge.

Reuses cached judges from top3_rerank_pilot/ when present.
New API output: hybrid_eval/ and api_run/hybrid_eval_spend.json

Usage:
  export OPENAI_API_KEY=sk-...
  .venv/bin/python run_hybrid_eval.py preflight
  .venv/bin/python run_hybrid_eval.py run --skip-existing
  .venv/bin/python run_hybrid_eval.py score
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from config import API_KEY_ENV, API_MODEL, DATA_ALG, EMBED_MODEL, MAIN_METHOD, OUT_QWEN_ALG
from eval import score_one_case
from regen import api_chat
from whowhen_io import ground_truth, load_case

from run_top3_rerank_pilot import (
    BUDGET_USD,
    PILOT_DIR,
    SYSTEM_JUDGE,
    TEMPERATURE,
    build_judge_prompt,
    candidate_steps,
    parse_judge_response,
)

ROOT = Path(__file__).parent
HYBRID_DIR = ROOT / "hybrid_eval"
SPEND_FILE = ROOT / "api_run" / "hybrid_eval_spend.json"
REPORT_FILE = ROOT / "hybrid_eval_report.json"
BASELINE_PICKER = "prefix_z_lo"
MARGIN_THRESHOLDS = (0.05, 0.10, 0.15, 0.20)


def all_case_ids() -> list[int]:
    return sorted(int(p.stem) for p in DATA_ALG.glob("*.json"))


def judge_path(directory: Path, cid: int) -> Path:
    return directory / f"case_{cid}.json"


def load_judge_record(cid: int) -> dict | None:
    for directory in (HYBRID_DIR, PILOT_DIR):
        path = judge_path(directory, cid)
        if path.exists():
            return json.loads(path.read_text())
    return None


def cmd_preflight() -> int:
    ids = all_case_ids()
    cached = sum(1 for cid in ids if load_judge_record(cid))
    missing = len(ids) - cached
    est_cost = missing * (0.0113 / 45)  # scale from pilot spend
    report = {
        "n": len(ids),
        "cached_judges": cached,
        "api_calls_needed": missing,
        "cost_usd_est": round(est_cost, 3),
        "budget_usd": BUDGET_USD,
        "model": API_MODEL,
        "ok": est_cost <= BUDGET_USD,
    }
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


def cmd_run(skip_existing: bool) -> None:
    if not os.environ.get(API_KEY_ENV):
        sys.exit(f"Set {API_KEY_ENV}")

    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    HYBRID_DIR.mkdir(parents=True, exist_ok=True)
    SPEND_FILE.parent.mkdir(exist_ok=True)

    for cid in all_case_ids():
        out_path = judge_path(HYBRID_DIR, cid)
        if skip_existing and out_path.exists():
            print(f"skip case {cid} (hybrid cache)", flush=True)
            continue

        pilot_path = judge_path(PILOT_DIR, cid)
        if pilot_path.exists():
            out_path.write_text(pilot_path.read_text())
            print(f"copy case {cid} from pilot cache", flush=True)
            continue

        case_path = DATA_ALG / f"{cid}.json"
        case = load_case(case_path)
        gt_step, candidates = candidate_steps(case_path, embedder)
        if len(candidates) < 2:
            print(f"case {cid}: <2 candidates, skip", flush=True)
            continue

        prompt = build_judge_prompt(case, candidates, gt_step)
        print(f"\n--- case {cid} judge ---", flush=True)
        raw = api_chat(
            prompt,
            seed=cid,
            system=SYSTEM_JUDGE,
            temperature=TEMPERATURE,
            spend_file=SPEND_FILE,
            budget_usd=BUDGET_USD,
        )
        pred = parse_judge_response(raw, candidates)
        record = {
            "case": cid,
            "gt_step": gt_step,
            "gt_agent": ground_truth(case)["agent"],
            "candidates": [
                {"step": c["step"], "agent": c["agent"], "deviation": c["deviation"]}
                for c in candidates
            ],
            "judge_raw": raw,
            "pred": pred,
        }
        out_path.write_text(json.dumps(record, indent=2))

    print(f"\nDone. Spend: {SPEND_FILE}")


def _margin(candidates: list[dict]) -> float | None:
    if len(candidates) < 2:
        return None
    d1, d2 = candidates[0]["deviation"], candidates[1]["deviation"]
    if d1 <= 0:
        return None
    return (d1 - d2) / d1


def cmd_score() -> None:
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    ids = all_case_ids()
    stage1_rows = []
    always_rows = []
    margin_rows: dict[float, list[dict]] = {t: [] for t in MARGIN_THRESHOLDS}

    for cid in ids:
        case_path = DATA_ALG / f"{cid}.json"
        gt = ground_truth(load_case(case_path))
        out_dir = OUT_QWEN_ALG / f"case_{cid}"
        s1 = score_one_case(
            case_path, out_dir, embedder, MAIN_METHOD, picker_name=BASELINE_PICKER
        )
        stage1_rows.append(s1)

        rec = load_judge_record(cid)
        _, candidates = candidate_steps(case_path, embedder)
        margin = _margin(candidates)

        if rec and rec.get("pred"):
            pred = rec["pred"]
            hit = pred["step"] == gt["step"]
            judge_row = {
                **s1,
                "pred_step": pred["step"],
                "step_match": hit,
                "agent_match": pred["agent"] == gt["agent"],
                "judge_used": True,
                "stage1_was_correct": s1["step_match"],
                "regression": s1["step_match"] and not hit,
                "flip": hit and not s1["step_match"],
                "margin": margin,
            }
            always_rows.append(judge_row)
            for thresh in MARGIN_THRESHOLDS:
                if margin is not None and margin < thresh:
                    margin_rows[thresh].append(judge_row)
                else:
                    margin_rows[thresh].append(
                        {**s1, "judge_used": False, "regression": False, "flip": False}
                    )
        else:
            always_rows.append({**s1, "judge_used": False, "judge_missing": True})
            for thresh in MARGIN_THRESHOLDS:
                margin_rows[thresh].append({**s1, "judge_used": False})

    def hits(rows: list[dict]) -> int:
        return sum(1 for r in rows if r.get("step_match"))

    n = len(ids)
    s1_hits = hits(stage1_rows)
    aj_hits = hits(always_rows)
    aj_cached = sum(1 for r in always_rows if r.get("judge_used"))
    regressions = [r["file"].replace(".json", "") for r in always_rows if r.get("regression")]
    flips = [r["file"].replace(".json", "") for r in always_rows if r.get("flip")]

    margin_summary = {}
    for thresh, rows in margin_rows.items():
        margin_summary[str(thresh)] = {
            "step_top1_hits": hits(rows),
            "judge_invocations": sum(1 for r in rows if r.get("judge_used")),
            "regressions": [
                r["file"].replace(".json", "") for r in rows if r.get("regression")
            ],
        }

    report = {
        "n": n,
        "baseline_picker": BASELINE_PICKER,
        "stage1_hits": s1_hits,
        "always_judge_hits": aj_hits,
        "always_judge_cached": aj_cached,
        "always_judge_missing": n - aj_cached,
        "net_vs_stage1": aj_hits - s1_hits,
        "regressions": regressions,
        "flips": flips,
        "margin_triggers": margin_summary,
        "per_case_stage1": stage1_rows,
        "per_case_always_judge": always_rows,
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2))

    print(f"\n=== Hybrid eval (n={n}) ===")
    print(f"  stage-1 ({BASELINE_PICKER}):     {s1_hits}/{n} = {s1_hits/n:.1%}")
    print(f"  always judge top-3:            {aj_hits}/{n} = {aj_hits/n:.1%}  (cached {aj_cached}/{n})")
    print(f"  net vs stage-1:                {aj_hits - s1_hits:+d}")
    if regressions:
        print(f"  regressions (stage-1 ok, judge wrong): {len(regressions)} {regressions}")
    if flips:
        print(f"  flips (stage-1 wrong, judge ok):       {len(flips)} {flips}")
    print("\n  margin trigger (judge if (d1-d2)/d1 < thresh):")
    for thresh in MARGIN_THRESHOLDS:
        ms = margin_summary[str(thresh)]
        h = ms["step_top1_hits"]
        inv = ms["judge_invocations"]
        print(f"    <{thresh:.0%}: {h}/{n} = {h/n:.1%}  (judge on {inv} cases)")
    print(f"\n  Saved {REPORT_FILE}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-126 hybrid eval")
    parser.add_argument("command", choices=["preflight", "run", "score"])
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    if args.command == "preflight":
        sys.exit(cmd_preflight())
    if args.command == "run":
        cmd_run(args.skip_existing)
    else:
        cmd_score()


if __name__ == "__main__":
    main()
