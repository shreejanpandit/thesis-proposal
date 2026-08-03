#!/usr/bin/env python3
"""Mini evaluation: regen + deviation on N Who&When cases."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from deviation import pick_predicted_step, score_step
from whowhen_io import agent_steps, ground_truth, load_case, prefix_text

MODEL = "qwen2.5:14b"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
K = 3
TEMPERATURE = 0.8
OLLAMA_URL = "http://localhost:11434/api/chat"
DATA_DIR = Path(__file__).parent / "data" / "whowhen_alg"
OUT_ROOT = Path(__file__).parent / "mini_eval_outputs"

SYSTEM = (
    "You are continuing a saved multi-agent chat log. "
    "Write ONLY the next complete message from the named agent — same depth and "
    "format as in the log (plans, verification, code blocks when appropriate). "
    "Do not give the final task answer unless the conversation already has a verified result. "
    "Do not explain outside the message. "
    "Do not discuss failure attribution."
)


def ollama_chat(prompt: str, seed: int) -> str:
    payload = {
        "model": MODEL,
        "stream": False,
        "options": {"temperature": TEMPERATURE, "top_p": 0.9, "seed": seed},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())["message"]["content"].strip()


def build_prompt(case: dict, step_idx: int) -> str:
    history = case["history"]
    lines = [
        "Write ONLY the next complete message from the named agent.",
        "Match the length and style typical for that agent in this log.",
        "",
        f"User question:\n{case['question']}",
        "",
        "Conversation so far:",
        "",
    ]
    for i in range(step_idx):
        e = history[i]
        lines += [f"[Step {i} | {e.get('name', '?')}]", e["content"], ""]
    agent = history[step_idx]["name"]
    lines += [f"The next speaker is {agent}.", f"Write ONLY the next complete message from {agent}."]
    return "\n".join(lines)


def ensure_regens(case_path: Path, out_dir: Path, skip_existing: bool) -> None:
    case = load_case(case_path)
    history = case["history"]
    for row in agent_steps(history):
        step_idx = row["step"]
        step_dir = out_dir / f"step{step_idx}"
        step_dir.mkdir(parents=True, exist_ok=True)
        (step_dir / "real.txt").write_text(row["content"])
        prompt = build_prompt(case, step_idx)
        (step_dir / "prompt.txt").write_text(prompt)
        for i in range(K):
            rp = step_dir / f"regen_{i+1}.txt"
            if skip_existing and rp.exists():
                continue
            print(f"  {case_path.stem} step {step_idx} regen {i+1}/{K}")
            rp.write_text(ollama_chat(prompt, seed=i))


def eval_case(case_path: Path, out_dir: Path, embedder) -> dict:
    case = load_case(case_path)
    gt = ground_truth(case)
    history = case["history"]
    rows = []
    for row in agent_steps(history):
        step_idx = row["step"]
        step_dir = out_dir / f"step{step_idx}"
        regens = [(step_dir / f"regen_{i+1}.txt").read_text().strip() for i in range(K)]
        real = (step_dir / "real.txt").read_text().strip()
        scores = score_step(embedder, real, regens, prefix_text(history, step_idx))
        rows.append({"step": step_idx, "agent": row["agent"], **scores})

    pred, rule = pick_predicted_step(rows, min_steps_for_z=4)
    ranked = sorted(rows, key=lambda r: r["deviation"], reverse=True)
    gt_rank = next(i for i, r in enumerate(ranked, 1) if r["step"] == gt["step"])

    return {
        "file": case_path.name,
        "gt": gt,
        "pred_step": pred["step"],
        "pred_agent": pred["agent"],
        "step_match": pred["step"] == gt["step"],
        "agent_match": pred["agent"] == gt["agent"],
        "gt_rank": gt_rank,
        "top3_hit": gt_rank <= 3,
        "rule": rule,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="2,12,16", help="Comma-separated case ids")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--scores-only", action="store_true")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBED_MODEL)
    case_ids = [c.strip() for c in args.cases.split(",") if c.strip()]
    results = []

    for cid in case_ids:
        case_path = DATA_DIR / f"{cid}.json"
        out_dir = OUT_ROOT / f"case_{cid}"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Case {cid} ===")
        if not args.scores_only:
            ensure_regens(case_path, out_dir, args.skip_existing)
        results.append(eval_case(case_path, out_dir, embedder))

    n = len(results)
    step_top1 = sum(1 for r in results if r["step_match"]) / n
    step_top3 = sum(1 for r in results if r["top3_hit"]) / n
    agent_top1 = sum(1 for r in results if r["agent_match"]) / n

    summary = {
        "model": MODEL,
        "k": K,
        "cases": case_ids,
        "step_top1": step_top1,
        "step_top3": step_top3,
        "agent_top1": agent_top1,
        "results": results,
    }
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 60)
    print(f"MINI EVAL ({n} cases) | model={MODEL} k={K}")
    print(f"Step top-1: {step_top1:.0%}  top-3: {step_top3:.0%}  agent: {agent_top1:.0%}")
    for r in results:
        mark = "OK" if r["step_match"] else f"rank={r['gt_rank']}"
        print(f"  case {r['file']}: pred step {r['pred_step']} vs gt {r['gt']['step']} [{mark}]")
    print(f"Saved: {OUT_ROOT / 'summary.json'}")


if __name__ == "__main__":
    main()
