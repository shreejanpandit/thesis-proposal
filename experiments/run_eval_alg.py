#!/usr/bin/env python3
"""Regenerate with Ollama and score cached outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from config import DATA_DIR, EMBED_MODEL, MAIN_METHOD, OUT_DIR
from eval import score_one_case, summarize
from regen import ensure_regens


def main():
    parser = argparse.ArgumentParser(description="Who&When regen + eval")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--scores-only", action="store_true", help="Score cached regens only")
    parser.add_argument("--method", default=MAIN_METHOD, choices=["spread", "cosine"])
    parser.add_argument("--min-case", type=int, default=1)
    parser.add_argument("--max-cases", type=int, default=0)
    args = parser.parse_args()

    cases = sorted(DATA_DIR.glob("*.json"), key=lambda p: int(p.stem))
    cases = [p for p in cases if int(p.stem) >= args.min_case]
    if args.max_cases:
        cases = cases[: args.max_cases]

    if not args.scores_only:
        print(f"Regenerating {len(cases)} cases...")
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
        results.append(score_one_case(case_path, out_dir, embedder, args.method))

    summary = summarize(results)
    report_path = Path(__file__).parent / "eval_alg_report.json"
    report_path.write_text(
        json.dumps({**summary, "method": args.method, "per_case": results}, indent=2)
    )

    print(f"\nResults (n={summary['n']}, method={args.method})")
    print(f"  Step top-1: {summary['step_top1']:.1%}")
    print(f"  Step top-3: {summary['step_top3']:.1%}")
    print(f"  Agent top-1: {summary['agent_top1']:.1%}")
    print(f"  Saved {report_path}")


if __name__ == "__main__":
    main()
