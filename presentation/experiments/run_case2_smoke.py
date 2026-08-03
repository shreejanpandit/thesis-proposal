#!/usr/bin/env python3
"""Smoke test: Who&When case 2 via Ollama + segment-aware embedding deviation."""

import argparse
import json
import urllib.request
from pathlib import Path

from deviation import is_tool_step, pick_predicted_step, score_step

MODEL = "qwen2.5:14b"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
K = 5
TEMPERATURE = 0.8
Z_THRESHOLD = 1.0
MIN_STEPS_FOR_Z = 4
OLLAMA_URL = "http://localhost:11434/api/chat"

SYSTEM = (
    "You are continuing a saved multi-agent chat log. "
    "Write ONLY the next complete message from the named agent — same depth and "
    "format as in the log (plans, verification, Python/shell code blocks when that "
    "agent would normally include them). "
    "Do not give the final task answer unless the conversation already contains a verified result. "
    "Do not explain outside the message. "
    "Do not discuss failure attribution or which step failed."
)

CASE_PATH = Path(__file__).parent / "whowhen_case2.json"
OUT_DIR = Path(__file__).parent / "case2_smoke_outputs"


def load_case():
    return json.loads(CASE_PATH.read_text())


def scored_steps(history: list) -> list[tuple[int, str]]:
    steps = []
    for idx, entry in enumerate(history):
        if is_tool_step(entry.get("name", "")):
            continue
        steps.append((idx, f"step{idx}"))
    return steps


def ground_truth(case: dict) -> dict:
    return {
        "agent": case["mistake_agent"],
        "step": int(case["mistake_step"]),
    }


def ollama_chat(user_prompt: str, seed: int) -> str:
    payload = {
        "model": MODEL,
        "stream": False,
        "options": {"temperature": TEMPERATURE, "top_p": 0.9, "seed": seed},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        body = json.loads(resp.read())
    return body["message"]["content"].strip()


def prompt_for_step(step_idx: int, history: list, question: str) -> str:
    lines = [
        "Write ONLY the next complete message from the named agent.",
        "Match the length and style of a real message in this log for that agent.",
        "Continue naturally from the prefix. Do not mention failure attribution.",
        "",
        f"User question:\n{question}",
        "",
        "Conversation so far:",
        "",
    ]
    for i in range(step_idx):
        entry = history[i]
        lines.append(f"[Step {i} | {entry.get('name', '?')}]")
        lines.append(entry["content"])
        lines.append("")
    agent = history[step_idx].get("name", "?")
    lines.extend(
        [
            f"The next speaker is {agent}.",
            f"Write ONLY the next complete message from {agent}.",
        ]
    )
    return "\n".join(lines)


def prefix_text(history: list, step_idx: int) -> str:
    """Conversation prefix seen by the regenerator (steps 0..step_idx-1)."""
    return "\n\n".join(entry["content"] for entry in history[:step_idx])


def case_question(case: dict) -> str:
    return case["question"]


def load_or_regenerate(name: str, prompt: str, real_text: str, skip_existing: bool) -> None:
    step_dir = OUT_DIR / name
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / "real.txt").write_text(real_text)
    (step_dir / "prompt.txt").write_text(prompt)

    for i in range(K):
        path = step_dir / f"regen_{i+1}.txt"
        if skip_existing and path.exists():
            print(f"  {name}: using cached regen_{i+1}.txt")
            continue
        print(f"\n--- {name} REGEN {i+1}/{K} (seed={i}) ---\n")
        text = ollama_chat(prompt, seed=i)
        print(text[:1200] + ("..." if len(text) > 1200 else ""))
        path.write_text(text)


def get_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL)


def run_regeneration(history: list, case: dict, scores_only: bool, skip_existing: bool, force_regen: bool):
    question = case_question(case)
    if scores_only:
        print("Using cached regens (--scores-only).\n")
        return

    if force_regen:
        skip_existing = False

    print(f"Model: {MODEL} | k={K} | temperature={TEMPERATURE}")
    for step_idx, name in scored_steps(history):
        entry = history[step_idx]
        prompt = prompt_for_step(step_idx, history, question)
        print(f"\n{'='*60}\nStep {step_idx} | {entry['name']}\n{'='*60}")
        print("\n--- REAL (first 800 chars) ---\n")
        print(entry["content"][:800] + ("..." if len(entry["content"]) > 800 else ""))
        load_or_regenerate(name, prompt, entry["content"], skip_existing)


def run_scoring(history: list, case: dict):
    print(f"\nEmbedding model: {EMBED_MODEL}")
    embedder = get_embedder()

    rows = []
    for step_idx, name in scored_steps(history):
        entry = history[step_idx]
        step_dir = OUT_DIR / name
        step_dir.mkdir(parents=True, exist_ok=True)
        real_path = step_dir / "real.txt"
        if not real_path.exists():
            real_path.write_text(entry["content"])
        regen_paths = sorted(step_dir.glob("regen_*.txt"))
        if not regen_paths:
            print(f"Skipping step {step_idx}: no regen_*.txt in {step_dir}")
            continue
        regens = [p.read_text().strip() for p in regen_paths]
        real_text = real_path.read_text().strip()
        scores = score_step(embedder, real_text, regens, prefix_text(history, step_idx))
        rows.append(
            {
                "step": step_idx,
                "agent": entry["name"],
                **scores,
            }
        )

    if not rows:
        raise RuntimeError("No scored steps — run regeneration first or add regen_*.txt files")

    pred, rule = pick_predicted_step(rows, z_threshold=Z_THRESHOLD, min_steps_for_z=MIN_STEPS_FOR_Z)
    gt = ground_truth(case)

    print("\n" + "=" * 72)
    print("DEVIATION SCORES (thesis method: 1 - median segment similarity to regens)")
    print("=" * 72)
    print(
        f"{'Step':<6} {'Agent':<22} {'Deviation':>10} {'Whole':>8} "
        f"{'Segment':>8} {'Segs':>5} {'Z':>7}"
    )
    print("-" * 72)
    for r in rows:
        print(
            f"{r['step']:<6} {r['agent']:<22} {r['deviation']:>10.4f} "
            f"{r['whole_dev']:>8.4f} {r['segment_dev']:>8.4f} "
            f"{r['segments_scored']:>5} {r['z']:>7.2f}"
        )
        for ws in r["worst_segments"]:
            print(f"       high-dev segment (dev={ws['dev']:.3f}): {ws['text'][:100]}...")

    print("\n" + "=" * 72)
    print("PREDICTION")
    print("=" * 72)
    print(f"Rule: {rule}")
    print(f"Predicted agent: {pred['agent']}")
    print(f"Predicted step:  {pred['step']}")
    print(f"Ground truth:    {gt['agent']} @ step {gt['step']}")
    match = pred["step"] == gt["step"] and pred["agent"] == gt["agent"]
    print(f"Match: {'YES' if match else 'NO'}")

    scores_path = OUT_DIR / "scores.json"
    scores_path.write_text(
        json.dumps(
            {
                "embed_model": EMBED_MODEL,
                "k": K,
                "z_threshold": Z_THRESHOLD,
                "min_steps_for_z": MIN_STEPS_FOR_Z,
                "rows": rows,
                "prediction": {"agent": pred["agent"], "step": pred["step"], "rule": rule},
                "ground_truth": gt,
                "match": match,
            },
            indent=2,
        )
    )
    print(f"\nSaved scores to {scores_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores-only", action="store_true", help="Skip Ollama; score cached regens")
    parser.add_argument("--skip-existing", action="store_true", help="Keep existing regen_*.txt files")
    parser.add_argument("--force-regen", action="store_true", help="Regenerate all regens even if cached")
    args = parser.parse_args()

    case = load_case()
    history = case["history"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    run_regeneration(history, case, args.scores_only, args.skip_existing, args.force_regen)
    run_scoring(history, case)


if __name__ == "__main__":
    main()
