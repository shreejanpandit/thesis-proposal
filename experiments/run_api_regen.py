#!/usr/bin/env python3
"""Regenerate with gpt-4o-mini — same prompts as Ollama, separate output directory.

Usage:
  export OPENAI_API_KEY=sk-...
  python run_api_regen.py prepare alg          # free: write prompts (no API)
  python run_api_regen.py preflight alg        # cost estimate
  python run_api_regen.py regen alg --skip-existing
  python run_api_regen.py score alg
  python run_api_regen.py regen hc --skip-existing   # set BUDGET_USD ~25 first
  python run_api_regen.py score all                  # combined 184 report
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from config import (
    API_KEY_ENV,
    API_MODEL,
    API_RUN_DIR,
    BUDGET_USD,
    DATA_ALG,
    DATA_HC,
    EMBED_MODEL,
    K,
    MAIN_METHOD,
    OUT_API_ALG,
    OUT_API_HC,
    OUT_QWEN_ALG,
    PRICE_PER_MILLION,
)
from eval import score_one_case, summarize
from regen import build_prompt, ensure_regens
from whowhen_io import agent_steps, load_case

ROOT = Path(__file__).parent

DATASETS = {
    "alg": (DATA_ALG, OUT_API_ALG, OUT_QWEN_ALG),
    "hc": (DATA_HC, OUT_API_HC, None),
}


def resolve(name: str) -> list[str]:
    return ["alg", "hc"] if name == "all" else [name]


def case_files(data_dir: Path) -> list[Path]:
    return sorted(data_dir.glob("*.json"), key=lambda p: int(p.stem))


def cmd_prepare(dataset: str) -> None:
    for ds in resolve(dataset):
        data_dir, out_dir, _ = DATASETS[ds]
        for cp in case_files(data_dir):
            case = load_case(cp)
            for row in agent_steps(case["history"]):
                step_dir = out_dir / f"case_{cp.stem}" / f"step{row['step']}"
                step_dir.mkdir(parents=True, exist_ok=True)
                (step_dir / "real.txt").write_text(row["content"])
                (step_dir / "prompt.txt").write_text(build_prompt(case, row["step"]))
        print(f"Prepared {len(case_files(data_dir))} cases → {out_dir}")


def cmd_preflight(dataset: str) -> int:
    total_calls = 0
    input_chars = 0
    for ds in resolve(dataset):
        data_dir, out_dir, _ = DATASETS[ds]
        for cp in case_files(data_dir):
            case = load_case(cp)
            n_steps = len(agent_steps(case["history"]))
            total_calls += n_steps * K
            for row in agent_steps(case["history"]):
                p = out_dir / f"case_{cp.stem}" / f"step{row['step']}" / "prompt.txt"
                if p.exists():
                    input_chars += len(p.read_text())
    in_tok = input_chars // 4 + total_calls * 400  # system message
    out_tok = total_calls * 300
    cost = in_tok / 1e6 * PRICE_PER_MILLION["input"] + out_tok / 1e6 * PRICE_PER_MILLION["output"]
    report = {
        "model": API_MODEL,
        "datasets": resolve(dataset),
        "api_calls": total_calls,
        "cost_usd_est": round(cost, 2),
        "budget_usd": BUDGET_USD,
        "ok": cost <= BUDGET_USD,
    }
    API_RUN_DIR.mkdir(exist_ok=True)
    (API_RUN_DIR / "preflight.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


def cmd_regen(dataset: str, skip_existing: bool) -> None:
    if not os.environ.get(API_KEY_ENV):
        sys.exit(f"Set {API_KEY_ENV}")
    for ds in resolve(dataset):
        data_dir, out_dir, _ = DATASETS[ds]
        print(f"\n=== Regen {ds} ({len(case_files(data_dir))} cases) ===")
        for cp in case_files(data_dir):
            print(f"\n--- case {cp.stem} ---", flush=True)
            ensure_regens(cp, out_dir / f"case_{cp.stem}", skip_existing, backend="api")


def cmd_score(dataset: str) -> None:
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    combined_api, combined_qwen = [], []

    for ds in resolve(dataset):
        data_dir, out_dir, qwen_dir = DATASETS[ds]
        api_results, qwen_results = [], []
        for cp in case_files(data_dir):
            api_results.append(
                score_one_case(cp, out_dir / f"case_{cp.stem}", embedder, MAIN_METHOD)
            )
            if qwen_dir:
                qwen_results.append(
                    score_one_case(cp, qwen_dir / f"case_{cp.stem}", embedder, MAIN_METHOD)
                )
        combined_api.extend(api_results)
        combined_qwen.extend(qwen_results)

        if qwen_results:
            qh = sum(1 for r in qwen_results if r["step_match"])
            ah = sum(1 for r in api_results if r["step_match"])
            print(f"{ds}: qwen {qh}/{len(qwen_results)} | api {ah}/{len(api_results)}")
        else:
            ah = sum(1 for r in api_results if r["step_match"])
            print(f"{ds}: api {ah}/{len(api_results)}")

    report = {
        "method": MAIN_METHOD,
        "api_model": API_MODEL,
        "api": summarize(combined_api),
        "per_case_api": combined_api,
    }
    if combined_qwen:
        report["qwen"] = summarize(combined_qwen)
        report["per_case_qwen"] = combined_qwen
        flips = [
            r["file"]
            for r, q in zip(combined_api, combined_qwen)
            if r["step_match"] and not q["step_match"]
        ]
        report["flips_wrong_to_right"] = flips

    out = ROOT / f"eval_api_{dataset}_report.json"
    out.write_text(json.dumps(report, indent=2))
    ah = sum(1 for r in combined_api if r["step_match"])
    print(f"\nAPI total step@1: {ah}/{len(combined_api)} = {ah/len(combined_api):.1%}")
    print(f"Saved {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="gpt-4o-mini regen (identical prompts to Ollama)")
    p.add_argument("command", choices=["prepare", "preflight", "regen", "score"])
    p.add_argument("dataset", choices=["alg", "hc", "all"])
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()

    if args.command == "prepare":
        cmd_prepare(args.dataset)
    elif args.command == "preflight":
        sys.exit(cmd_preflight(args.dataset))
    elif args.command == "regen":
        cmd_regen(args.dataset, args.skip_existing)
    else:
        cmd_score(args.dataset)


if __name__ == "__main__":
    main()
