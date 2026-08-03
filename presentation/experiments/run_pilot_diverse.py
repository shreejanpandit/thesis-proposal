#!/usr/bin/env python3
"""24-case pilot: diverse alternative continuation + max_regen scoring (gpt-4o-mini).

Targets the regen-repeat failure bucket (high sim at GT). Compares against the
existing standard-continuation API regens on the same 24 cases.

Usage:
  export OPENAI_API_KEY=sk-...
  python run_pilot_diverse.py preflight
  python run_pilot_diverse.py regen --skip-existing
  python run_pilot_diverse.py score
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

from config import (
    API_KEY_ENV,
    API_MODEL,
    DATA_ALG,
    EMBED_MODEL,
    K,
    MAIN_METHOD,
    OUT_API_ALG,
    OUT_PILOT_DIVERSE,
    OUT_QWEN_ALG,
    PILOT_BUDGET_USD,
    PILOT_CASES_FILE,
    PILOT_K,
    PILOT_SPEND_FILE,
    PILOT_TEMPERATURES,
    PRICE_PER_MILLION,
)
from deviation import cosine_sim, is_skippable_step, score_step
from eval import load_regens, score_one_case, summarize
from regen import PROMPT_DIVERSE_VERSION, ensure_regens
from whowhen_io import agent_steps, ground_truth, load_case, prefix_text

ROOT = Path(__file__).parent


def pilot_ids() -> list[int]:
    meta = json.loads(PILOT_CASES_FILE.read_text())
    return meta["case_ids"]


def pilot_paths() -> list[Path]:
    return [DATA_ALG / f"{n}.json" for n in pilot_ids()]


def gt_regen_sim(case_path: Path, out_dir: Path, embedder) -> float | None:
    case = load_case(case_path)
    gt = ground_truth(case)
    sdir = out_dir / f"case_{case_path.stem}" / f"step{gt['step']}"
    if not (sdir / "real.txt").exists():
        return None
    real = (sdir / "real.txt").read_text().strip()
    regens = load_regens(sdir)
    if not regens or is_skippable_step(real):
        return None
    rv = embedder.encode(real, normalize_embeddings=True)
    rvs = embedder.encode(regens, normalize_embeddings=True)
    sims = [float(cosine_sim(rv, x)) for x in rvs]
    return statistics.mean(sims)


def cmd_preflight() -> int:
    ids = pilot_ids()
    total_calls = 0
    input_chars = 0
    for n in ids:
        case = load_case(DATA_ALG / f"{n}.json")
        steps = len(agent_steps(case["history"]))
        total_calls += steps * PILOT_K
        for row in agent_steps(case["history"]):
            from regen import build_prompt

            input_chars += len(build_prompt(case, row["step"], mode="diverse"))
    in_tok = input_chars // 4 + total_calls * 500
    out_tok = total_calls * 300
    cost = in_tok / 1e6 * PRICE_PER_MILLION["input"] + out_tok / 1e6 * PRICE_PER_MILLION["output"]
    report = {
        "pilot_cases": len(ids),
        "case_ids": ids,
        "model": API_MODEL,
        "prompt_mode": "diverse",
        "prompt_version": PROMPT_DIVERSE_VERSION,
        "k": PILOT_K,
        "temperatures": PILOT_TEMPERATURES,
        "api_calls": total_calls,
        "cost_usd_est": round(cost, 3),
        "budget_usd": PILOT_BUDGET_USD,
        "ok": cost <= PILOT_BUDGET_USD,
        "output_dir": str(OUT_PILOT_DIVERSE),
    }
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


def cmd_regen(skip_existing: bool) -> None:
    if not os.environ.get(API_KEY_ENV):
        sys.exit(f"Set {API_KEY_ENV}")
    OUT_PILOT_DIVERSE.mkdir(parents=True, exist_ok=True)
    PILOT_SPEND_FILE.parent.mkdir(exist_ok=True)
    for cp in pilot_paths():
        print(f"\n--- pilot case {cp.stem} ---", flush=True)
        ensure_regens(
            cp,
            OUT_PILOT_DIVERSE / f"case_{cp.stem}",
            skip_existing,
            backend="api",
            k=PILOT_K,
            prompt_mode="diverse",
            temperatures=PILOT_TEMPERATURES,
            spend_file=PILOT_SPEND_FILE,
            budget_usd=PILOT_BUDGET_USD,
        )
    print(f"\nDone. Spend: {PILOT_SPEND_FILE}")


def cmd_score() -> None:
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    paths = pilot_paths()
    methods = ["spread", "max_regen"]

    results: dict[str, list] = {m: [] for m in methods}
    baselines = {"qwen_spread": [], "api_spread": []}

    sims = {"diverse": [], "api_std": [], "qwen_std": []}

    for cp in paths:
        n = cp.stem
        for m in methods:
            results[m].append(
                score_one_case(cp, OUT_PILOT_DIVERSE / f"case_{n}", embedder, m)
            )
        baselines["qwen_spread"].append(
            score_one_case(cp, OUT_QWEN_ALG / f"case_{n}", embedder, MAIN_METHOD)
        )
        baselines["api_spread"].append(
            score_one_case(cp, OUT_API_ALG / f"case_{n}", embedder, MAIN_METHOD)
        )
        sd = gt_regen_sim(cp, OUT_PILOT_DIVERSE, embedder)
        sa = gt_regen_sim(cp, OUT_API_ALG, embedder)
        sq = gt_regen_sim(cp, OUT_QWEN_ALG, embedder)
        if sd is not None:
            sims["diverse"].append(sd)
        if sa is not None:
            sims["api_std"].append(sa)
        if sq is not None:
            sims["qwen_std"].append(sq)

    n = len(paths)
    report = {
        "n": n,
        "case_ids": pilot_ids(),
        "model": API_MODEL,
        "prompt_mode": "diverse",
        "prompt_version": PROMPT_DIVERSE_VERSION,
        "k": PILOT_K,
        "temperatures": PILOT_TEMPERATURES,
        "gt_regen_sim_mean": {
            "diverse": statistics.mean(sims["diverse"]) if sims["diverse"] else None,
            "api_continuation": statistics.mean(sims["api_std"]) if sims["api_std"] else None,
            "qwen_continuation": statistics.mean(sims["qwen_std"]) if sims["qwen_std"] else None,
        },
        "step_top1": {
            "qwen_spread_continuation": summarize(baselines["qwen_spread"])["step_top1"],
            "api_spread_continuation": summarize(baselines["api_spread"])["step_top1"],
            "diverse_spread": summarize(results["spread"])["step_top1"],
            "diverse_max_regen": summarize(results["max_regen"])["step_top1"],
        },
        "hits": {
            "qwen_spread": sum(r["step_match"] for r in baselines["qwen_spread"]),
            "api_spread": sum(r["step_match"] for r in baselines["api_spread"]),
            "diverse_spread": sum(r["step_match"] for r in results["spread"]),
            "diverse_max_regen": sum(r["step_match"] for r in results["max_regen"]),
        },
        "per_case": {
            "diverse_spread": results["spread"],
            "diverse_max_regen": results["max_regen"],
            "api_spread": baselines["api_spread"],
            "qwen_spread": baselines["qwen_spread"],
        },
    }

    # flips vs api continuation on same 24
    flips = []
    for cp, d, a in zip(paths, results["spread"], baselines["api_spread"]):
        if d["step_match"] and not a["step_match"]:
            flips.append(int(cp.stem))
    report["flips_vs_api_continuation"] = flips

    out = ROOT / "pilot_diverse_report.json"
    out.write_text(json.dumps(report, indent=2))

    print(f"\n=== Pilot diverse (n={n}) ===")
    print(f"GT regen sim (lower=better for flagging):")
    for k, v in report["gt_regen_sim_mean"].items():
        if v is not None:
            print(f"  {k}: {v:.3f}")
    print(f"\nstep@1 hits / {n}:")
    for k, v in report["hits"].items():
        print(f"  {k}: {v}/{n} = {v/n:.1%}")
    print(f"\nFlips vs API continuation: +{len(flips)} {flips}")
    print(f"Saved {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="24-case diverse regen pilot (gpt-4o-mini)")
    p.add_argument("command", choices=["preflight", "regen", "score"])
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()

    if args.command == "preflight":
        sys.exit(cmd_preflight())
    if args.command == "regen":
        cmd_regen(args.skip_existing)
    else:
        cmd_score()


if __name__ == "__main__":
    main()
