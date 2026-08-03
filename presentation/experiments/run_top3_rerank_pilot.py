#!/usr/bin/env python3
"""48-case pilot: top-3 spread candidates + light LLM disambiguation (FAC-TD stage 2).

Fully separate from the locked thesis pipeline. Safe to delete:
  - this file
  - top3_rerank_pilot/
  - top3_rerank_cases_48.json
  - api_run/top3_rerank_spend.json
  - top3_rerank_pilot_report.json

Does NOT modify ablation_outputs/, eval reports, or main api_spend.json.

Usage:
  export OPENAI_API_KEY=sk-...
  .venv/bin/python run_top3_rerank_pilot.py preflight
  .venv/bin/python run_top3_rerank_pilot.py run --skip-existing
  .venv/bin/python run_top3_rerank_pilot.py score
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from config import (
    API_KEY_ENV,
    API_MODEL,
    DATA_ALG,
    EMBED_MODEL,
    MAIN_METHOD,
    OUT_API_ALG,
    OUT_QWEN_ALG,
    PRICE_PER_MILLION,
)
from deviation import is_skippable_step, score_step
from eval import load_regens, score_one_case
from regen import api_chat
from whowhen_io import agent_steps, ground_truth, load_case, prefix_text

ROOT = Path(__file__).parent

# --- pilot-only paths (not in config.py — delete to revert) ---
PILOT_DIR = ROOT / "top3_rerank_pilot"
CASES_FILE = ROOT / "top3_rerank_cases_48.json"
SPEND_FILE = ROOT / "api_run" / "top3_rerank_spend.json"
REPORT_FILE = ROOT / "top3_rerank_pilot_report.json"
BUDGET_USD = 2.0
TOP_K = 3
PREFIX_SNIP_CHARS = 4000
STEP_SNIP_CHARS = 2000
TEMPERATURE = 0.0

SYSTEM_JUDGE = (
    "You analyze failed multi-agent task logs. The task did not reach a correct answer. "
    "You are given the user task, a short conversation prefix, and exactly three candidate "
    "agent steps that look anomalous. Pick the ONE step that is the FIRST decisive mistake "
    "that led to failure. "
    "Reply with ONLY valid JSON: {\"step\": <integer>, \"agent\": \"<agent name>\"}. "
    "The step number and agent must match one of the candidates exactly. "
    "Do not explain."
)

EVAL_ALG_REPORT = ROOT / "eval_alg_report.json"
BASELINE_PICKER = "prefix_z_lo"  # current main picker (spread + sequential)


def build_case_list() -> list[int]:
    """Cases where spread top-3 hit but step@1 miss (ranking bottleneck pool)."""
    report = json.loads(EVAL_ALG_REPORT.read_text())
    ids = []
    for row in report["per_case"]:
        if row.get("top3_hit") and not row.get("step_match"):
            ids.append(int(row["file"].replace(".json", "")))
    return sorted(ids)


def save_case_list(ids: list[int]) -> None:
    CASES_FILE.write_text(
        json.dumps(
            {
                "description": "spread top-3 hit but step@1 miss on 126 alg (ranking pool)",
                "source": str(EVAL_ALG_REPORT.name),
                "n": len(ids),
                "case_ids": ids,
                "scorer_for_candidates": MAIN_METHOD,
                "top_k": TOP_K,
            },
            indent=2,
        )
    )


def load_case_ids() -> list[int]:
    if CASES_FILE.exists():
        return json.loads(CASES_FILE.read_text())["case_ids"]
    ids = build_case_list()
    save_case_list(ids)
    return ids


def _step_deviation(
    embedder, case: dict, step_idx: int, agent: str, content: str, out_dir: Path, method: str
) -> float:
    sdir = out_dir / f"step{step_idx}"
    regens = load_regens(sdir)
    if not regens:
        return 0.0
    real = (sdir / "real.txt").read_text().strip() if (sdir / "real.txt").exists() else content
    pfx = prefix_text(case["history"], step_idx)
    return score_step(embedder, real, regens, pfx, method=method)["deviation"]


def candidate_steps(
    case_path: Path, embedder, *, max_dev: bool = False
) -> tuple[int, list[dict]]:
    """Top-K agent steps by spread deviation (qwen only, or max-dev qwen+api)."""
    case = load_case(case_path)
    gt = ground_truth(case)
    scored: list[dict] = []

    for row in agent_steps(case["history"]):
        step_idx = row["step"]
        qdir = OUT_QWEN_ALG / f"case_{case_path.stem}" / f"step{step_idx}"
        if not (qdir / "real.txt").exists():
            continue
        real = (qdir / "real.txt").read_text().strip()
        if is_skippable_step(real):
            continue
        dev = _step_deviation(embedder, case, step_idx, row["agent"], real, OUT_QWEN_ALG / f"case_{case_path.stem}", MAIN_METHOD)
        if max_dev:
            adev = _step_deviation(
                embedder, case, step_idx, row["agent"], real, OUT_API_ALG / f"case_{case_path.stem}", MAIN_METHOD
            )
            dev = max(dev, adev)
        scored.append(
            {
                "step": step_idx,
                "agent": row["agent"],
                "deviation": dev,
                "content": real,
            }
        )

    ranked = sorted(scored, key=lambda r: (-r["deviation"], r["step"]))[:TOP_K]
    return gt["step"], ranked


def build_judge_prompt(case: dict, candidates: list[dict], gt_step: int) -> str:
    del gt_step  # label-free
    prefix = prefix_text(case["history"], candidates[0]["step"] if candidates else 0)
    if len(prefix) > PREFIX_SNIP_CHARS:
        prefix = prefix[:PREFIX_SNIP_CHARS] + "\n... [prefix truncated]"

    lines = [
        f"User task:\n{case['question']}",
        "",
        "Conversation prefix (for context):",
        prefix,
        "",
        f"Candidate steps (pick the FIRST decisive mistake among these {len(candidates)}):",
        "",
    ]
    for i, c in enumerate(candidates, 1):
        body = c["content"]
        if len(body) > STEP_SNIP_CHARS:
            body = body[:STEP_SNIP_CHARS] + "\n... [truncated]"
        lines += [
            f"--- Candidate {i} ---",
            f"step: {c['step']}",
            f"agent: {c['agent']}",
            f"message:\n{body}",
            "",
        ]
    lines.append('Reply JSON only: {"step": <int>, "agent": "<name>"}')
    return "\n".join(lines)


def parse_judge_response(text: str, candidates: list[dict]) -> dict | None:
    text = text.strip()
    try:
        obj = json.loads(text)
        step = int(obj["step"])
        agent = str(obj.get("agent", "")).strip()
    except (json.JSONDecodeError, TypeError, ValueError):
        m = re.search(r"\bstep[\"']?\s*[:=]\s*(\d+)", text, re.I)
        if not m:
            m = re.search(r"\b(\d+)\b", text)
        if not m:
            return None
        step = int(m.group(1))
        agent = ""

    valid = {c["step"]: c["agent"] for c in candidates}
    if step not in valid:
        return None
    if agent and agent != valid[step]:
        # accept step if unique among candidates
        agents = [c["agent"] for c in candidates if c["step"] == step]
        if agent not in agents:
            agent = valid[step]
    else:
        agent = valid[step]
    return {"step": step, "agent": agent}


def cmd_preflight() -> int:
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    ids = build_case_list()
    save_case_list(ids)
    est_in = 0
    est_out = 0
    for cid in ids:
        case = load_case(DATA_ALG / f"{cid}.json")
        _, cands = candidate_steps(DATA_ALG / f"{cid}.json", embedder)
        prompt = build_judge_prompt(case, cands, 0)
        est_in += len(SYSTEM_JUDGE) + len(prompt)
        est_out += 80
    in_tok = est_in // 4
    out_tok = est_out // 4
    cost = in_tok / 1e6 * PRICE_PER_MILLION["input"] + out_tok / 1e6 * PRICE_PER_MILLION["output"]
    report = {
        "pilot": "top3_rerank",
        "cases": len(ids),
        "case_ids": ids,
        "model": API_MODEL,
        "api_calls": len(ids),
        "cost_usd_est": round(cost, 3),
        "budget_usd": BUDGET_USD,
        "ok": cost <= BUDGET_USD,
        "output_dir": str(PILOT_DIR),
        "spend_file": str(SPEND_FILE),
        "revert": "Delete run_top3_rerank_pilot.py, top3_rerank_pilot/, top3_rerank_cases_48.json, api_run/top3_rerank_spend.json, top3_rerank_pilot_report.json",
    }
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


def cmd_run(skip_existing: bool, dry_run: bool) -> None:
    if not dry_run and not os.environ.get(API_KEY_ENV):
        sys.exit(f"Set {API_KEY_ENV}")

    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    ids = load_case_ids()
    PILOT_DIR.mkdir(parents=True, exist_ok=True)
    SPEND_FILE.parent.mkdir(exist_ok=True)

    for cid in ids:
        case_path = DATA_ALG / f"{cid}.json"
        out_path = PILOT_DIR / f"case_{cid}.json"
        if skip_existing and out_path.exists():
            print(f"skip case {cid}", flush=True)
            continue

        case = load_case(case_path)
        gt_step, candidates = candidate_steps(case_path, embedder)
        if len(candidates) < 2:
            print(f"case {cid}: fewer than 2 candidates, skip", flush=True)
            continue

        prompt = build_judge_prompt(case, candidates, gt_step)
        record = {
            "case": cid,
            "gt_step": gt_step,
            "gt_agent": ground_truth(case)["agent"],
            "candidates": [
                {"step": c["step"], "agent": c["agent"], "deviation": c["deviation"]}
                for c in candidates
            ],
        }

        if dry_run:
            print(f"\n--- case {cid} (dry-run) ---\n{prompt[:800]}...\n", flush=True)
            continue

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
        record["judge_raw"] = raw
        record["pred"] = pred
        out_path.write_text(json.dumps(record, indent=2))

    if not dry_run:
        print(f"\nDone. Spend: {SPEND_FILE}")


def cmd_score() -> None:
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    ids = load_case_ids()
    rerank_rows = []
    spread_rows = []

    for cid in ids:
        case_path = DATA_ALG / f"{cid}.json"
        spread_rows.append(
            score_one_case(
                case_path,
                OUT_QWEN_ALG / f"case_{cid}",
                embedder,
                MAIN_METHOD,
                picker_name=BASELINE_PICKER,
            )
        )
        out_path = PILOT_DIR / f"case_{cid}.json"
        gt = ground_truth(load_case(case_path))
        base = spread_rows[-1]
        if not out_path.exists():
            rerank_rows.append({**base, "rerank_hit": False, "rerank_missing": True})
            continue
        rec = json.loads(out_path.read_text())
        pred = rec.get("pred")
        if not pred:
            rerank_rows.append({**base, "rerank_hit": False, "rerank_parse_fail": True})
            continue
        hit = pred["step"] == gt["step"]
        rerank_rows.append(
            {
                **base,
                "pred_step": pred["step"],
                "pred_agent": pred["agent"],
                "step_match": hit,
                "agent_match": pred["agent"] == gt["agent"],
                "rerank_hit": hit,
                "flipped_from_spread": hit and not base["step_match"],
            }
        )

    n = len(ids)
    rerank_hits = sum(1 for r in rerank_rows if r.get("rerank_hit"))
    spread_hits = sum(1 for r in spread_rows if r["step_match"])
    flips = []
    regressions = []
    for sp, rr in zip(spread_rows, rerank_rows):
        cid = sp["file"].replace(".json", "")
        if rr.get("flipped_from_spread"):
            flips.append(cid)
        if sp["step_match"] and not rr.get("rerank_hit"):
            regressions.append(cid)

    report = {
        "pilot": "top3_rerank",
        "n": n,
        "case_ids": ids,
        "baseline_picker": BASELINE_PICKER,
        "baseline_step1_in_pool": spread_hits,
        "rerank_step1_in_pool": rerank_hits,
        "baseline_rate_in_pool": spread_hits / n if n else 0,
        "rerank_rate_in_pool": rerank_hits / n if n else 0,
        "flips_vs_spread": flips,
        "regressions_vs_spread": regressions,
        "net_gain_in_pool": rerank_hits - spread_hits,
        "per_case": rerank_rows,
        "pass_criterion": "net_gain >= 5 in pool (~+4% on full 126 if similar)",
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2))

    print(f"\n=== Top-3 rerank pilot (pool n={n}, baseline picker={BASELINE_PICKER}) ===")
    print(f"  baseline step@1 in pool: {spread_hits}/{n} = {spread_hits/n:.1%}")
    print(f"  rerank step@1 in pool: {rerank_hits}/{n} = {rerank_hits/n:.1%}")
    print(f"  net in pool: {rerank_hits - spread_hits:+d}")
    print(f"  flips: +{len(flips)} {flips}")
    if regressions:
        print(f"  regressions: -{len(regressions)} {regressions}")
    # full-126 projection (informational only)
    full_spread = sum(
        1
        for cp in sorted(DATA_ALG.glob("*.json"), key=lambda p: int(p.stem))
        if score_one_case(
            cp, OUT_QWEN_ALG / f"case_{cp.stem}", embedder, MAIN_METHOD, BASELINE_PICKER
        )["step_match"]
    )
    projected = full_spread + (rerank_hits - spread_hits)
    print(f"\n  full 126 spread today: {full_spread}/126")
    print(f"  projected if same net gain on pool: {projected}/126 ({projected/126:.1%})")
    print(f"  Saved {REPORT_FILE}")


def main() -> None:
    p = argparse.ArgumentParser(description="48-case top-3 rerank pilot (isolated)")
    p.add_argument("command", choices=["preflight", "run", "score"])
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print prompts only, no API")
    args = p.parse_args()

    if args.command == "preflight":
        sys.exit(cmd_preflight())
    if args.command == "run":
        cmd_run(args.skip_existing, args.dry_run)
    else:
        cmd_score()


if __name__ == "__main__":
    main()
