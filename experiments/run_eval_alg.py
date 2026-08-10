#!/usr/bin/env python3
"""Regenerate with Ollama and/or score cached outputs."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

from config import EMBED_MODEL, MAIN_METHOD, MODEL, SPLITS
from eval import score_one_case, summarize
from regen import ensure_regens


def preflight_ollama() -> None:
    """Fail fast if Ollama is not ready."""
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            tags = json.loads(resp.read())
    except (urllib.error.URLError, TimeoutError) as e:
        sys.exit(f"ERROR: Ollama not running. Start it first: ollama serve\n  ({e})")

    names = {m.get("name", "").split(":")[0] for m in tags.get("models", [])}
    base = MODEL.split(":")[0]
    if base not in names and MODEL not in {m.get("name") for m in tags.get("models", [])}:
        sys.exit(f"ERROR: Model {MODEL!r} not found. Run: ollama pull {MODEL}")


def count_done(out_root: Path, case_ids: list[str]) -> int:
    done = 0
    for cid in case_ids:
        case_dir = out_root / f"case_{cid}"
        if not case_dir.is_dir():
            continue
        regens = list(case_dir.glob("step*/regen_*.txt"))
        if regens and all(p.stat().st_size > 0 for p in regens):
            # rough: case started; skip-existing handles partial
            steps = {p.parent.name for p in regens}
            if steps:
                done += 1
    return done


def main():
    parser = argparse.ArgumentParser(description="Who&When regen + eval")
    parser.add_argument("--split", choices=["alg", "hc"], default="alg", help="alg=126, hc=58 hand-crafted")
    parser.add_argument("--skip-existing", action="store_true", help="Skip regen files that already exist")
    parser.add_argument("--scores-only", action="store_true", help="Score cached regens only (no Ollama)")
    parser.add_argument("--regen-only", action="store_true", help="Regen only; skip embedding scoring (overnight)")
    parser.add_argument("--method", default=MAIN_METHOD, choices=["spread", "cosine"])
    parser.add_argument("--min-case", type=int, default=1)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--preflight", action="store_true", help="Check Ollama then exit")
    args = parser.parse_args()

    cfg = SPLITS[args.split]
    data_dir = cfg["data"]
    out_dir = cfg["out"]
    report_name = cfg["report"]

    if not data_dir.is_dir():
        sys.exit(f"ERROR: missing data dir {data_dir}")

    if args.preflight or not args.scores_only:
        preflight_ollama()
    if args.preflight:
        print(f"OK: Ollama ready, model {MODEL}, split={args.split}")
        return

    cases = sorted(data_dir.glob("*.json"), key=lambda p: int(p.stem))
    cases = [p for p in cases if int(p.stem) >= args.min_case]
    if args.max_cases:
        cases = cases[: args.max_cases]
    if not cases:
        sys.exit("ERROR: no cases in range")

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"split={args.split}  cases={len(cases)}  out={out_dir.name}/  skip-existing={args.skip_existing}")

    if not args.scores_only:
        for i, case_path in enumerate(cases, 1):
            print(f"\n=== [{i}/{len(cases)}] Case {case_path.stem} ===", flush=True)
            ensure_regens(case_path, out_dir / f"case_{case_path.stem}", args.skip_existing)

    if args.regen_only:
        print("\nRegen-only mode: skipping embedding scoring.", flush=True)
        return

    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    results = []
    for case_path in cases:
        case_out = out_dir / f"case_{case_path.stem}"
        if not case_out.exists():
            print(f"skip {case_path.stem}: no outputs")
            continue
        results.append(score_one_case(case_path, case_out, embedder, args.method))

    summary = summarize(results)
    report_path = Path(__file__).parent / report_name
    report_path.write_text(
        json.dumps({**summary, "split": args.split, "method": args.method, "per_case": results}, indent=2)
    )

    print(f"\nResults (n={summary['n']}, split={args.split}, method={args.method})")
    print(f"  Step top-1: {summary['step_top1']:.1%}")
    print(f"  Step top-3: {summary['step_top3']:.1%}")
    print(f"  Agent top-1: {summary['agent_top1']:.1%}")
    print(f"  Saved {report_path}")


if __name__ == "__main__":
    main()
