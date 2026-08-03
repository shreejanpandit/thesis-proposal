#!/usr/bin/env python3
"""Regenerate with Ollama and/or score saved outputs.

Examples:
  python run_eval_alg.py --skip-existing --min-case 25   # finish regen
  python run_eval_alg.py --scores-only                   # score only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from config import DATA_DIR, EMBED_MODEL, K, MAIN_METHOD, MAIN_PICKER, OUT_DIR
from eval import score_one_case, summarize
from regen import ensure_regens


def main():
    parser = argparse.ArgumentParser(description="Who&When regen + eval")
    parser.add_argument("--skip-existing", action="store_true", help="Skip regen files that exist")
    parser.add_argument("--scores-only", action="store_true", help="No Ollama; score cached regens")
    parser.add_argument("--method", default=MAIN_METHOD, choices=["spread", "cosine"])
    parser.add_argument(
        "--picker",
        default=MAIN_PICKER,
        choices=["max_dev", "prefix_z", "prefix_z_lo", "cosine_tiebreak_5"],
        help="How to pick predicted step from per-step deviations",
    )
    parser.add_argument("--min-case", type=int, default=1)
    parser.add_argument("--max-cases", type=int, default=0)
    args = parser.parse_args()

    cases = sorted(DATA_DIR.glob("*.json"), key=lambda p: int(p.stem))
    cases = [p for p in cases if int(p.stem) >= args.min_case]
    if args.max_cases:
        cases = cases[: args.max_cases]

    if not args.scores_only:
        print(f"Regenerating {len(cases)} cases (k={K})...")
        for case_path in cases:
            print(f"\n=== Case {case_path.stem} ===")
            ensure_regens(case_path, OUT_DIR / f"case_{case_path.stem}", args.skip_existing)

    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    results = []
    for case_path in cases:
        out_dir = OUT_DIR / f"case_{case_path.stem}"
        if not out_dir.exists():
            print(f"skip {case_path.stem}: no outputs")
            continue
        results.append(
            score_one_case(case_path, out_dir, embedder, args.method, args.picker)
        )

    summary = summarize(results)
    report_path = Path(__file__).parent / "eval_alg_report.json"
    report_path.write_text(
        json.dumps(
            {**summary, "method": args.method, "picker": args.picker, "per_case": results},
            indent=2,
        )
    )

    print(f"\nResults (n={summary['n']}, method={args.method}, picker={args.picker})")
    print(f"  Step top-1: {summary['step_top1']:.1%}")
    print(f"  Step top-3: {summary['step_top3']:.1%}")
    print(f"  Agent top-1: {summary['agent_top1']:.1%}")
    print(f"  Saved {report_path}")


if __name__ == "__main__":
    main()
