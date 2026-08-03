#!/usr/bin/env python3
"""24-case corrective-regen pilot (hardest regen-repeat wall).

Pool: wrong + qwen mean_sim>=0.65 at GT + GT NOT in spread top-3.
Regen: only steps where qwen mean_sim>=0.65 (not whole trace).
Prompt: ask for a careful alternative, not a copy of the logged message.

Usage:
  export OPENAI_API_KEY=sk-...
  .venv/bin/python run_corrective_pilot.py preflight
  .venv/bin/python run_corrective_pilot.py regen --skip-existing
  .venv/bin/python run_corrective_pilot.py score

Pass: >=8/24 step@1 in pool with hybrid regens + cosine_tiebreak_5.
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
    OUT_QWEN_ALG,
    PRICE_PER_MILLION,
    TEMPERATURE,
)
from deviation import cosine_sim, is_skippable_step, score_step
from eval import load_regens
from regen import FRAMEWORK_NOTE, agent_system_prompt, api_chat
from run_scoring_sweep import pick_cosine_tiebreak
from whowhen_io import agent_steps, ground_truth, load_case, prefix_text

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "corrective_pilot"
CASES_FILE = ROOT / "corrective_cases_24.json"
SPEND_FILE = ROOT / "api_run" / "corrective_pilot_spend.json"
REPORT_FILE = ROOT / "corrective_pilot_report.json"
BUDGET_USD = 1.0
SIM_THRESH = 0.65
PASS_HITS = 8

SYSTEM_CORRECTIVE = (
    "You continue a saved multi-agent chat log. "
    "Write ONLY the next complete message from the named agent. "
    "Assume the conversation may have gone wrong. "
    "Produce a careful, plausible alternative action — "
    "do NOT copy or lightly paraphrase what this agent already wrote in the log. "
    "Change substance when possible (data source, verification, tool path, or plan). "
    "No preamble or meta-commentary."
)


def build_case_list() -> list[int]:
    data = json.loads((ROOT / "regen_repeat_analysis.json").read_text())
    hard = [x for x in data["repeat_cases"] if not x["top3"]]
    hard = sorted(hard, key=lambda x: (-(x["gt_rank"] or 99), -x["mean_sim"]))[:24]
    return [x["case"] for x in hard]


def save_cases(ids: list[int]) -> None:
    CASES_FILE.write_text(
        json.dumps(
            {
                "description": "wrong + regen-repeat at GT + GT not in spread top-3",
                "n": len(ids),
                "case_ids": ids,
                "sim_threshold": SIM_THRESH,
                "pass_hits": PASS_HITS,
            },
            indent=2,
        )
    )


def load_ids() -> list[int]:
    if CASES_FILE.exists():
        return json.loads(CASES_FILE.read_text())["case_ids"]
    ids = build_case_list()
    save_cases(ids)
    return ids


def mean_regen_sim(embedder, real: str, regens: list[str]) -> float:
    if not regens:
        return 1.0
    rv = embedder.encode(regens, normalize_embeddings=True)
    real_v = embedder.encode(real, normalize_embeddings=True)
    return statistics.mean(float(cosine_sim(real_v, r)) for r in rv)


def build_corrective_prompt(case: dict, step_idx: int) -> str:
    """Prefix + explicit 'do not copy logged next message'."""
    history = case["history"]
    agent = history[step_idx]["name"]
    logged = history[step_idx]["content"]
    snip = logged[:800] + ("\n... [truncated]" if len(logged) > 800 else "")
    lines = [
        f"User task:\n{case['question']}",
        "",
        FRAMEWORK_NOTE,
        "",
    ]
    role = agent_system_prompt(case, agent)
    if role:
        lines += ["Agent role / system prompt:", role, ""]
    lines += ["Conversation prefix (fixed):", ""]
    for i in range(step_idx):
        e = history[i]
        lines += [f"Step {i} - {e.get('name', '?')}:", e["content"], ""]
    lines += [
        f"=== Step {step_idx} — {agent} ===",
        "The log records the following message at this step (likely mistaken — do NOT reproduce it):",
        snip,
        "",
        f"Write ONE new complete message from {agent} that a careful agent would send instead.",
        f"Message from {agent}:",
    ]
    return "\n".join(lines)


def high_sim_steps(case_path: Path, embedder) -> list[int]:
    case = load_case(case_path)
    out: list[int] = []
    for row in agent_steps(case["history"]):
        s = row["step"]
        sdir = OUT_QWEN_ALG / f"case_{case_path.stem}" / f"step{s}"
        if not (sdir / "real.txt").exists():
            continue
        real = (sdir / "real.txt").read_text().strip()
        regens = load_regens(sdir)
        if not regens or is_skippable_step(real):
            continue
        if mean_regen_sim(embedder, real, regens) >= SIM_THRESH:
            out.append(s)
    return out


def cmd_preflight() -> int:
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    ids = build_case_list()
    save_cases(ids)
    calls = chars = 0
    for cid in ids:
        cp = DATA_ALG / f"{cid}.json"
        for s in high_sim_steps(cp, embedder):
            calls += K
            chars += len(build_corrective_prompt(load_case(cp), s))
    in_tok = chars // 4 + calls * 200
    out_tok = calls * 300
    cost = in_tok / 1e6 * PRICE_PER_MILLION["input"] + out_tok / 1e6 * PRICE_PER_MILLION["output"]
    report = {
        "cases": len(ids),
        "case_ids": ids,
        "high_sim_steps": calls // K,
        "api_calls": calls,
        "k": K,
        "model": API_MODEL,
        "cost_usd_est": round(cost, 3),
        "budget_usd": BUDGET_USD,
        "pass_hits": PASS_HITS,
        "ok": cost <= BUDGET_USD,
    }
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


def cmd_regen(skip_existing: bool) -> None:
    if not os.environ.get(API_KEY_ENV):
        sys.exit(f"Set {API_KEY_ENV}")

    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SPEND_FILE.parent.mkdir(exist_ok=True)

    for cid in load_ids():
        cp = DATA_ALG / f"{cid}.json"
        case = load_case(cp)
        case_out = OUT_DIR / f"case_{cid}"
        case_out.mkdir(parents=True, exist_ok=True)
        steps = high_sim_steps(cp, embedder)
        (case_out / "high_sim_steps.json").write_text(json.dumps(steps))

        for s in steps:
            sdir = case_out / f"step{s}"
            sdir.mkdir(parents=True, exist_ok=True)
            qdir = OUT_QWEN_ALG / f"case_{cid}" / f"step{s}"
            (sdir / "real.txt").write_text((qdir / "real.txt").read_text())
            prompt = build_corrective_prompt(case, s)
            (sdir / "prompt.txt").write_text(prompt)
            (sdir / "prompt_mode.txt").write_text("corrective")

            for i in range(K):
                rp = sdir / f"regen_{i + 1}.txt"
                if skip_existing and rp.exists() and rp.stat().st_size > 0:
                    continue
                print(f"  case {cid} step {s} regen {i+1}/{K}", flush=True)
                rp.write_text(
                    api_chat(
                        prompt,
                        seed=cid * 100 + s * 10 + i,
                        system=SYSTEM_CORRECTIVE,
                        temperature=TEMPERATURE,
                        spend_file=SPEND_FILE,
                        budget_usd=BUDGET_USD,
                    )
                )
    print(f"\nDone. Spend: {SPEND_FILE}")


def _score_case(case_path: Path, regen_root: Path, embedder, hybrid: bool) -> dict:
    case = load_case(case_path)
    gt = ground_truth(case)
    rows = []
    corr_dir = regen_root / f"case_{case_path.stem}"
    for row in agent_steps(case["history"]):
        s = row["step"]
        qdir = OUT_QWEN_ALG / f"case_{case_path.stem}" / f"step{s}"
        cdir = corr_dir / f"step{s}"
        if not (qdir / "real.txt").exists():
            continue
        real = (qdir / "real.txt").read_text().strip()
        regens = load_regens(cdir if hybrid and (cdir / "regen_1.txt").exists() else qdir)
        if not regens or is_skippable_step(real):
            continue
        pfx = prefix_text(case["history"], s)
        spread = score_step(embedder, real, regens, pfx, MAIN_METHOD)["deviation"]
        cosine = score_step(embedder, real, regens, pfx, "cosine")["deviation"]
        rows.append(
            {
                "step": s,
                "agent": row["agent"],
                "spread_dev": spread,
                "cosine_dev": cosine,
                "used_corrective": hybrid and (cdir / "regen_1.txt").exists(),
            }
        )
    if not rows:
        return {"file": case_path.name, "gt_step": gt["step"], "step_match": False}
    pred = pick_cosine_tiebreak(rows)
    gtd = OUT_QWEN_ALG / f"case_{case_path.stem}" / f"step{gt['step']}"
    gt_sim = None
    if (gtd / "real.txt").exists():
        real_gt = (gtd / "real.txt").read_text().strip()
        if hybrid and (corr_dir / f"step{gt['step']}" / "regen_1.txt").exists():
            reg_gt = load_regens(corr_dir / f"step{gt['step']}")
        else:
            reg_gt = load_regens(gtd)
        if reg_gt and real_gt:
            gt_sim = mean_regen_sim(embedder, real_gt, reg_gt)

    return {
        "file": case_path.name,
        "gt_step": gt["step"],
        "pred_step": pred["step"],
        "step_match": pred["step"] == gt["step"],
        "gt_regen_sim": gt_sim,
    }


def cmd_score() -> None:
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    ids = load_ids()
    base_rows, hyb_rows = [], []

    for cid in ids:
        cp = DATA_ALG / f"{cid}.json"
        base_rows.append(_score_case(cp, OUT_DIR, embedder, hybrid=False))
        hyb_rows.append(_score_case(cp, OUT_DIR, embedder, hybrid=True))

    n = len(ids)
    b_hits = sum(1 for r in base_rows if r["step_match"])
    h_hits = sum(1 for r in hyb_rows if r["step_match"])
    flips = [
        str(cid)
        for cid, b, h in zip(ids, base_rows, hyb_rows)
        if h["step_match"] and not b["step_match"]
    ]
    regressions = [
        str(cid)
        for cid, b, h in zip(ids, base_rows, hyb_rows)
        if b["step_match"] and not h["step_match"]
    ]

    report = {
        "n": n,
        "case_ids": ids,
        "baseline_qwen_cosine_tiebreak": b_hits,
        "hybrid_corrective_cosine_tiebreak": h_hits,
        "net_gain": h_hits - b_hits,
        "pass_hits": PASS_HITS,
        "pass": h_hits >= PASS_HITS,
        "flips": flips,
        "regressions": regressions,
        "per_case_baseline": base_rows,
        "per_case_hybrid": hyb_rows,
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2))

    print(f"\n=== Corrective pilot (pool n={n}) ===")
    print(f"  baseline (qwen):  {b_hits}/{n}")
    print(f"  hybrid corrective:{h_hits}/{n}  (pass>={PASS_HITS})")
    print(f"  net: {h_hits - b_hits:+d}  flips: {flips}")
    if regressions:
        print(f"  regressions: {regressions}")
    print(f"  {'PASS' if report['pass'] else 'FAIL — do not scale'}")
    print(f"  Saved {REPORT_FILE}")


def main() -> None:
    p = argparse.ArgumentParser(description="24-case corrective regen pilot")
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
