"""Label-free ensemble scoring: combine qwen + API deviations (re-score only).

All rules use the same pick_predicted_step() as eval.py. No ground-truth labels
are used to choose a backend or weight — only fixed per-step combination of
deviation scores already computed from cached regens.

Report oracle union (either backend correct) as analysis only — not a method.

Usage:
    python run_ensemble_eval.py
    python run_ensemble_eval.py --json ensemble_report.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from math import comb
from pathlib import Path

from config import DATA_ALG, EMBED_MODEL, MAIN_METHOD, OUT_API_ALG, OUT_QWEN_ALG
from deviation import is_skippable_step, pick_predicted_step, score_step
from eval import load_regens
from whowhen_io import agent_steps, ground_truth, load_case, prefix_text

RULES = ("qwen", "api", "max_dev", "z_avg", "raw_avg", "pool_regens")


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar on discordant pairs (b=api-only, c=qwen-only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p_one = sum(comb(n, i) * (0.5**n) for i in range(k + 1))
    return min(1.0, 2 * p_one)


def mcnemar_from_reports(qwen_report: Path, api_report: Path) -> dict:
    q = {c["file"]: c for c in json.loads(qwen_report.read_text())["per_case"]}
    a = {c["file"]: c for c in json.loads(api_report.read_text())["per_case_api"]}
    out = {}
    for metric in ("step_match", "top3_hit"):
        b = c = 0
        for fn in q:
            qw, ap = q[fn][metric], a[fn][metric]
            if ap and not qw:
                b += 1
            if qw and not ap:
                c += 1
        qh = sum(q[fn][metric] for fn in q)
        ah = sum(a[fn][metric] for fn in a)
        out[metric] = {
            "qwen_hits": qh,
            "api_hits": ah,
            "n": len(q),
            "discordant_api_only": b,
            "discordant_qwen_only": c,
            "mcnemar_p": mcnemar_exact(b, c),
        }
    out["oracle_step_match"] = sum(
        1 for fn in q if q[fn]["step_match"] or a[fn]["step_match"]
    )
    return out


def _zscore(values: list[float]) -> list[float]:
    if len(values) < 2:
        return [0.0] * len(values)
    mean = statistics.mean(values)
    std = statistics.pstdev(values)
    if std == 0:
        return [0.0] * len(values)
    return [(v - mean) / std for v in values]


def _per_model_deviations(
    case_path: Path, out_dir: Path, embedder
) -> tuple[dict[int, float], dict[int, str]]:
    case = load_case(case_path)
    dev: dict[int, float] = {}
    agents: dict[int, str] = {}
    for row in agent_steps(case["history"]):
        s = row["step"]
        sdir = out_dir / f"step{s}"
        if not (sdir / "real.txt").exists():
            continue
        real = (sdir / "real.txt").read_text().strip()
        regens = load_regens(sdir)
        if not regens or is_skippable_step(real):
            continue
        scored = score_step(
            embedder, real, regens, prefix_text(case["history"], s), MAIN_METHOD
        )
        dev[s] = scored["deviation"]
        agents[s] = row["agent"]
    return dev, agents


def _predict_step(dev: dict[int, float], agents: dict[int, str]) -> int | None:
    rows = [{"step": s, "agent": agents[s], "deviation": dev[s]} for s in sorted(dev)]
    if not rows:
        return None
    pred, _ = pick_predicted_step(rows)
    return pred["step"]


def _combine(
    rule: str,
    case_path: Path,
    qwen_dev: dict[int, float],
    api_dev: dict[int, float],
    agents: dict[int, str],
    embedder,
) -> int | None:
    if rule == "qwen":
        return _predict_step(qwen_dev, agents)
    if rule == "api":
        return _predict_step(api_dev, agents)

    common = sorted(set(qwen_dev) & set(api_dev))
    if len(common) < 2:
        return None

    if rule == "max_dev":
        combined = {s: max(qwen_dev[s], api_dev[s]) for s in common}
    elif rule == "z_avg":
        qz = dict(zip(common, _zscore([qwen_dev[s] for s in common])))
        az = dict(zip(common, _zscore([api_dev[s] for s in common])))
        combined = {s: (qz[s] + az[s]) / 2 for s in common}
    elif rule == "raw_avg":
        combined = {s: (qwen_dev[s] + api_dev[s]) / 2 for s in common}
    elif rule == "pool_regens":
        case = load_case(case_path)
        combined = {}
        for row in agent_steps(case["history"]):
            s = row["step"]
            sq = OUT_QWEN_ALG / f"case_{case_path.stem}" / f"step{s}"
            sa = OUT_API_ALG / f"case_{case_path.stem}" / f"step{s}"
            if not (sq / "real.txt").exists():
                continue
            real = (sq / "real.txt").read_text().strip()
            regens = load_regens(sq) + load_regens(sa)
            if not regens or is_skippable_step(real):
                continue
            combined[s] = score_step(
                embedder, real, regens, prefix_text(case["history"], s), MAIN_METHOD
            )["deviation"]
    else:
        raise ValueError(rule)
    return _predict_step(combined, agents)


def run_ensemble(embedder) -> dict:
    cases = sorted(DATA_ALG.glob("*.json"), key=lambda p: int(p.stem))
    hits = {r: 0 for r in RULES}
    flips_vs_qwen: dict[str, list[str]] = {r: [] for r in RULES if r != "qwen"}
    n = len(cases)

    for cp in cases:
        gt = ground_truth(load_case(cp))["step"]
        qd, agents = _per_model_deviations(cp, OUT_QWEN_ALG / f"case_{cp.stem}", embedder)
        ad, _ = _per_model_deviations(cp, OUT_API_ALG / f"case_{cp.stem}", embedder)

        q_pred = _combine("qwen", cp, qd, ad, agents, embedder)
        q_ok = q_pred == gt

        for rule in RULES:
            pred = _combine(rule, cp, qd, ad, agents, embedder)
            ok = pred == gt
            if ok:
                hits[rule] += 1
            if rule != "qwen" and ok and not q_ok:
                flips_vs_qwen[rule].append(cp.stem)

    return {
        "n": n,
        "method": MAIN_METHOD,
        "embedder": EMBED_MODEL,
        "hits": hits,
        "step_top1": {r: hits[r] / n for r in RULES},
        "flips_vs_qwen": flips_vs_qwen,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ensemble re-score (qwen + API regens)")
    parser.add_argument("--json", type=Path, help="Write full report JSON")
    parser.add_argument(
        "--mcnemar-only",
        action="store_true",
        help="Print McNemar from cached eval reports (no embedder)",
    )
    args = parser.parse_args()

    root = Path(__file__).parent
    mcnemar = mcnemar_from_reports(root / "eval_alg_report.json", root / "eval_api_alg_report.json")
    print("=== McNemar (cached eval reports, 126 alg) ===")
    s1 = mcnemar["step_match"]
    t3 = mcnemar["top3_hit"]
    print(
        f"step@1: qwen {s1['qwen_hits']}/{s1['n']}, api {s1['api_hits']}/{s1['n']} | "
        f"discordant {s1['discordant_api_only']}/{s1['discordant_qwen_only']} p={s1['mcnemar_p']:.4f}"
    )
    print(
        f"step@3: qwen {t3['qwen_hits']}/{t3['n']}, api {t3['api_hits']}/{t3['n']} | "
        f"discordant {t3['discordant_api_only']}/{t3['discordant_qwen_only']} p={t3['mcnemar_p']:.4f}"
    )
    print(f"oracle step@1 (analysis only): {mcnemar['oracle_step_match']}/126")

    if args.mcnemar_only:
        return

    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    ensemble = run_ensemble(embedder)

    print("\n=== Ensemble rules (pick_predicted_step, re-score only) ===")
    for rule in RULES:
        h = ensemble["hits"][rule]
        delta = h - ensemble["hits"]["qwen"]
        print(f"  {rule:12s} {h}/126 = {h/126:.1%}  (delta vs qwen {delta:+d})")
    print(f"  max_dev flips vs qwen: {ensemble['flips_vs_qwen']['max_dev']}")

    report = {"mcnemar": mcnemar, "ensemble": ensemble}
    if args.json:
        args.json.write_text(json.dumps(report, indent=2))
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()
