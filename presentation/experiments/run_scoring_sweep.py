#!/usr/bin/env python3
"""Free scoring sweep on cached 126 qwen regens (no API).

Baseline: prefix_z_lo @ 22/126.

Rules tested:
  - prefix_z_lo          (baseline)
  - cosine_tiebreak_5    tight spread margin → max cosine dev among close steps
  - earliest_top3        earliest step among top-3 spread
  - static_top3          static heuristics on top-3 spread candidates
  - static_if_tight_5    prefix_z_lo unless top-2 spread margin <5%, then static_top3
  - repeat_bonus         spread + 2*(1-min_sim) when mean regen sim >= 0.65
  - prefix_z_lo_l12      prefix_z_lo with all-MiniLM-L12-v2 embeddings

Usage:
  .venv/bin/python run_scoring_sweep.py
  .venv/bin/python run_scoring_sweep.py --json scoring_sweep_report.json
  .venv/bin/python run_scoring_sweep.py --skip-l12   # faster
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Callable

from config import DATA_ALG, EMBED_MODEL, MAIN_METHOD, OUT_QWEN_ALG
from deviation import cosine_sim, is_skippable_step, pick_predicted_step_prefix, score_step
from eval import load_regens
from whowhen_io import agent_steps, ground_truth, load_case, prefix_text

ROOT = Path(__file__).parent
REPORT_FILE = ROOT / "scoring_sweep_report.json"
L12_MODEL = "sentence-transformers/all-MiniLM-L12-v2"
BASELINE_HITS = 22
PASS_DELTA = 2  # need >= 24/126 to continue tuning

TOOL_FAIL_RE = re.compile(
    r"exitcode:\s*1|execution failed|traceback \(most recent|error:|exception:",
    re.I,
)
TERMINATE_RE = re.compile(r"\bterminate\b", re.I)


def static_suspicion(content: str, agent: str) -> float:
    """Higher = more suspicious (deterministic, no GT)."""
    score = 0.0
    text = content.strip()
    lower = text.lower()
    agent_l = agent.lower()

    if TOOL_FAIL_RE.search(text):
        score += 4.0
    if TERMINATE_RE.search(lower):
        score += 2.0
    if len(text) < 40:
        score += 1.5
    if re.search(r"\b(cannot|can't|unable to|failed to|invalid|not found)\b", lower):
        score += 1.0
    if "computer_terminal" in agent_l or "terminal" in agent_l:
        if "exitcode: 0" in lower and len(text) < 120:
            score += 0.5
    if re.search(r"```(?:python|sh)", lower) and "exitcode: 1" in lower:
        score += 2.0
    return score


def build_rows(case_path: Path, out_dir: Path, embedder) -> list[dict]:
    case = load_case(case_path)
    history = case["history"]
    rows: list[dict] = []
    for row in agent_steps(history):
        step_idx = row["step"]
        step_dir = out_dir / f"step{step_idx}"
        if not (step_dir / "real.txt").exists():
            continue
        real = (step_dir / "real.txt").read_text().strip()
        regens = load_regens(step_dir)
        if not regens or is_skippable_step(real):
            continue
        pfx = prefix_text(history, step_idx)
        spread = score_step(embedder, real, regens, pfx, method=MAIN_METHOD)
        cosine = score_step(embedder, real, regens, pfx, method="cosine")
        regen_vecs = embedder.encode(regens, normalize_embeddings=True)
        real_vec = embedder.encode(real, normalize_embeddings=True)
        whole_sims = [float(cosine_sim(real_vec, rv)) for rv in regen_vecs]
        mean_sim = statistics.mean(whole_sims) if whole_sims else 1.0
        spread_dev = spread["deviation"]
        repeat_bonus = spread_dev + (2.0 * (1.0 - mean_sim) if mean_sim >= 0.65 else 0.0)
        rows.append(
            {
                "step": step_idx,
                "agent": row["agent"],
                "content": real,
                "spread_dev": spread_dev,
                "cosine_dev": cosine["deviation"],
                "repeat_bonus": repeat_bonus,
                "mean_regen_sim": mean_sim,
            }
        )
    return rows


def _dev_rows(rows: list[dict], key: str = "spread_dev") -> list[dict]:
    return [{"step": r["step"], "agent": r["agent"], "deviation": r[key]} for r in rows]


def _top3(rows: list[dict], key: str = "spread_dev") -> list[dict]:
    return sorted(rows, key=lambda r: (-r[key], r["step"]))[:3]


def _spread_margin(rows: list[dict], key: str = "spread_dev") -> float | None:
    ranked = sorted(rows, key=lambda r: -r[key])
    if len(ranked) < 2:
        return None
    d1, d2 = ranked[0][key], ranked[1][key]
    if d1 <= 0:
        return None
    return (d1 - d2) / d1


def pick_prefix_z_lo(rows: list[dict], key: str = "spread_dev") -> dict:
    pred, _ = pick_predicted_step_prefix(_dev_rows(rows, key), z_threshold=0.75)
    return pred


def pick_cosine_tiebreak(rows: list[dict], margin: float = 0.05) -> dict:
    ranked = sorted(rows, key=lambda r: (-r["spread_dev"], r["step"]))
    if len(ranked) < 2:
        return ranked[0]
    d1 = ranked[0]["spread_dev"]
    m = _spread_margin(rows)
    if m is None or m >= margin:
        return pick_prefix_z_lo(rows)
    close = [r for r in ranked if r["spread_dev"] >= d1 * (1.0 - margin) - 1e-9]
    return max(close, key=lambda r: (r["cosine_dev"], r["spread_dev"], -r["step"]))


def pick_earliest_top3(rows: list[dict], key: str = "spread_dev") -> dict:
    top = _top3(rows, key)
    return min(top, key=lambda r: r["step"])


def pick_static_top3(rows: list[dict], key: str = "spread_dev") -> dict:
    top = _top3(rows, key)
    return max(
        top,
        key=lambda r: (static_suspicion(r["content"], r["agent"]), r[key], -r["step"]),
    )


def pick_static_if_tight(rows: list[dict], margin: float = 0.05) -> dict:
    m = _spread_margin(rows)
    if m is not None and m < margin:
        return pick_static_top3(rows)
    return pick_prefix_z_lo(rows)


def pick_repeat_bonus(rows: list[dict]) -> dict:
    return pick_prefix_z_lo(rows, key="repeat_bonus")


Rule = Callable[[list[dict]], dict]

RULES: dict[str, Rule] = {
    "prefix_z_lo": pick_prefix_z_lo,
    "cosine_tiebreak_5": pick_cosine_tiebreak,
    "earliest_top3": pick_earliest_top3,
    "static_top3": pick_static_top3,
    "static_if_tight_5": pick_static_if_tight,
    "repeat_bonus": pick_repeat_bonus,
}


def evaluate(embedder, rules: dict[str, Rule]) -> dict:
    cases = sorted(DATA_ALG.glob("*.json"), key=lambda p: int(p.stem))
    per_rule: dict[str, list[dict]] = {name: [] for name in rules}
    flips: dict[str, dict[str, list[str]]] = {
        name: {"win": [], "lose": []} for name in rules if name != "prefix_z_lo"
    }

    for i, cp in enumerate(cases, 1):
        gt = ground_truth(load_case(cp))
        rows = build_rows(cp, OUT_QWEN_ALG / f"case_{cp.stem}", embedder)
        if not rows:
            empty = {"file": cp.name, "gt_step": gt["step"], "step_match": False}
            for name in rules:
                per_rule[name].append(empty)
            continue

        base_pred = rules["prefix_z_lo"](rows)
        base_ok = base_pred["step"] == gt["step"]

        for name, rule in rules.items():
            pred = rule(rows)
            ok = pred["step"] == gt["step"]
            per_rule[name].append(
                {
                    "file": cp.name,
                    "gt_step": gt["step"],
                    "pred_step": pred["step"],
                    "step_match": ok,
                }
            )
            if name != "prefix_z_lo":
                if ok and not base_ok:
                    flips[name]["win"].append(cp.stem)
                elif base_ok and not ok:
                    flips[name]["lose"].append(cp.stem)

        if i % 20 == 0:
            print(f"  scored {i}/{len(cases)}...", flush=True)

    summary = {}
    base_hits = sum(1 for r in per_rule["prefix_z_lo"] if r["step_match"])
    for name, results in per_rule.items():
        hits = sum(1 for r in results if r["step_match"])
        summary[name] = {
            "step_top1_hits": hits,
            "step_top1": hits / len(results),
            "delta_vs_baseline": hits - base_hits,
            "flips_vs_baseline": flips.get(name),
        }

    return {
        "n": len(cases),
        "baseline": "prefix_z_lo",
        "baseline_hits": base_hits,
        "pass_threshold_hits": BASELINE_HITS + PASS_DELTA,
        "summary": summary,
        "per_case": per_rule,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Free scoring sweep (cached regens)")
    parser.add_argument("--json", type=Path, default=REPORT_FILE)
    parser.add_argument("--skip-l12", action="store_true")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    print(f"=== Scoring sweep (n=126, {EMBED_MODEL}) ===\n", flush=True)
    report = evaluate(embedder, RULES)
    args.json.write_text(json.dumps(report, indent=2))

    if not args.skip_l12:
        print(f"\n=== L12 embedder ({L12_MODEL}) ===\n", flush=True)
        try:
            l12 = SentenceTransformer(L12_MODEL, local_files_only=True)
        except OSError as e:
            print(f"  skip L12 (not cached): {e}", flush=True)
            l12 = None
        if l12 is not None:
            cases = sorted(DATA_ALG.glob("*.json"), key=lambda p: int(p.stem))
            l12_hits = 0
            l12_wins: list[str] = []
            l12_losses: list[str] = []
            base_map = {r["file"]: r for r in report["per_case"]["prefix_z_lo"]}
            for cp in cases:
                gt = ground_truth(load_case(cp))
                rows = build_rows(cp, OUT_QWEN_ALG / f"case_{cp.stem}", l12)
                if not rows:
                    continue
                pred = pick_prefix_z_lo(rows)
                ok = pred["step"] == gt["step"]
                if ok:
                    l12_hits += 1
                base_ok = base_map[cp.name]["step_match"]
                if ok and not base_ok:
                    l12_wins.append(cp.stem)
                elif base_ok and not ok:
                    l12_losses.append(cp.stem)
            report["summary"]["prefix_z_lo_l12"] = {
                "step_top1_hits": l12_hits,
                "step_top1": l12_hits / 126,
                "delta_vs_baseline": l12_hits - report["baseline_hits"],
                "flips_vs_baseline": {"win": l12_wins, "lose": l12_losses},
            }
            args.json.write_text(json.dumps(report, indent=2))

    base_hits = report["baseline_hits"]
    print(f"\nBaseline prefix_z_lo: {base_hits}/126 = {base_hits/126:.1%}")
    print(f"Pass bar (continue tuning): >= {report['pass_threshold_hits']}/126\n")

    ranked = sorted(
        report["summary"].items(),
        key=lambda x: (-x[1]["step_top1_hits"], x[0]),
    )
    for name, s in ranked:
        hits = s["step_top1_hits"]
        delta = s["delta_vs_baseline"]
        mark = " ***" if hits >= report["pass_threshold_hits"] else ""
        print(f"  {name:22s}  {hits}/126 = {s['step_top1']:.1%}  (delta {delta:+d}){mark}")
        fl = s.get("flips_vs_baseline")
        if fl and (fl["win"] or fl["lose"]):
            print(f"    wins: {fl['win'][:8]}{'...' if len(fl['win'])>8 else ''}")
            if fl["lose"]:
                print(f"    loses: {fl['lose'][:8]}{'...' if len(fl['lose'])>8 else ''}")

    best_name, best = ranked[0]
    if best["step_top1_hits"] < report["pass_threshold_hits"]:
        print(
            f"\n>>> LOCK PIPELINE: no rule reached {report['pass_threshold_hits']}/126. "
            f"Best: {best_name} at {best['step_top1_hits']}/126."
        )
    else:
        print(f"\n>>> Candidate to adopt: {best_name} at {best['step_top1_hits']}/126")

    args.json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {args.json}")


if __name__ == "__main__":
    main()
